"""Generate simulation inputs online; never expose this generator to inference."""
from dataclasses import dataclass
from math import exp, isfinite
from random import Random
from typing import Literal

from pydantic import JsonValue, model_validator

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.simulation.boptest import read_number
from incident_platform.buildings.simulation.recording import Simulator
from incident_platform.buildings.simulation.signal_map import (
    OUTDOOR_TEMPERATURE,
    OUTLET_OPENING,
    ROOM_HEAT,
    TEMPERATURE_BIAS,
    InputPoint,
    SignalMap,
)


class EquipmentChange(DesignRecord):
    quantity: Literal["fan_health", "cooling_health"]
    entity_id: str
    target_min: float
    target_max: float
    ramp_seconds: float = 0
    mean_wait_seconds: float = 180

    @model_validator(mode="after")
    def valid_range(self) -> "EquipmentChange":
        if (not all(isfinite(x) for x in (self.target_min, self.target_max, self.ramp_seconds, self.mean_wait_seconds))
                or self.target_min > self.target_max or self.ramp_seconds < 0 or self.mean_wait_seconds <= 0):
            raise ValueError("Use finite ordered targets and positive event timing.")
        return self


class IntermittentSensor(DesignRecord):
    entity_id: str
    amplitude_min: float
    amplitude_max: float
    duration_min_seconds: int = 5
    duration_max_seconds: int = 20
    mean_wait_seconds: float = 25
    recovery_seconds: int = 8

    @model_validator(mode="after")
    def valid_parameters(self) -> "IntermittentSensor":
        if (not all(isfinite(x) for x in (self.amplitude_min, self.amplitude_max, self.mean_wait_seconds))
                or not 0 < self.amplitude_min <= self.amplitude_max
                or not 0 < self.duration_min_seconds <= self.duration_max_seconds
                or self.mean_wait_seconds <= 0 or self.recovery_seconds < 1):
            raise ValueError("Use finite amplitude bounds, positive durations and a recovery interval.")
        return self


class OperatingExperiment(DesignRecord):
    equipment_changes: tuple[EquipmentChange, ...] = ()
    intermittent_sensor: IntermittentSensor | None = None
    step_seconds: int | None = None
    duration_seconds: int | None = None


@dataclass
class _EquipmentState:
    port: InputPoint
    change: EquipmentChange
    random: Random
    value: float
    target: float | None = None


@dataclass
class _Control:
    port: InputPoint
    value: float
    target: float
    held_seconds: int = 0


class StochasticControls:
    """One random draw per delivered tick, with dwell times and bounded ramps.

    The seed and realized events belong to the simulator/grader. Only returned
    controller telemetry is published by OperateBuilding.
    """

    def __init__(self, signals: SignalMap, experiment: OperatingExperiment, *,
                 seed: int, step_seconds: int) -> None:
        self.random = Random(seed)
        self.step = step_seconds
        self.experiment = experiment
        self.states = [_Control(p, float(p.normal), float(p.normal))
                       for p in signals.inputs
                       if p.quantity in (OUTLET_OPENING, ROOM_HEAT, OUTDOOR_TEMPERATURE)]
        self.equipment: list[_EquipmentState] = []
        identities: set[tuple[str, str]] = set()
        for index, change in enumerate(experiment.equipment_changes):
            identity = (change.entity_id, change.quantity)
            port = next((p for p in signals.inputs if (p.entity_id, p.quantity) == identity), None)
            if identity in identities or port is None:
                raise ValueError("Each equipment change needs one distinct available physical input.")
            if not port.min <= change.target_min <= change.target_max <= port.max:
                raise ValueError("The requested change is outside the compiled model range.")
            identities.add(identity)
            self.equipment.append(_EquipmentState(port, change, Random(seed ^ ((index+1)*0x9E3779B1)), float(port.normal)))
        self.noise_ports = tuple(p for p in signals.inputs if p.quantity == TEMPERATURE_BIAS)
        self.sensor_offsets = {p.point:self.random.gauss(0,0.03) for p in self.noise_ports}
        self.shared_noise = 0.0
        self.last_second = -step_seconds
        self.last_inputs: dict[str, JsonValue] = {}
        self.events: list[dict[str, JsonValue]] = []
        self.sensor = experiment.intermittent_sensor
        self.sensor_port = next((p for p in signals.measurements if self.sensor is not None
                                 and p.entity_id == self.sensor.entity_id and p.quantity == "temperature"), None)
        if self.sensor is not None and self.sensor_port is None:
            raise ValueError("Intermittent temperature readings need an existing temperature channel.")
        self.sensor_random = Random(seed ^ 0x53454E534F52)
        self.sensor_second = -1
        self.sensor_until = -1
        self.sensor_amplitude = 0.0
        self.sensor_start = -1
        self.sensor_samples: list[dict[str, JsonValue]] = []

    def at(self, second: int) -> dict[str, JsonValue]:
        if second == self.last_second:
            return dict(self.last_inputs)
        if second != self.last_second + self.step:
            raise ValueError("Generate controls only for the next simulator tick.")
        inputs: dict[str, JsonValue] = {}
        for state in self.states:
            port = state.port
            # Dwell and transition probability are operating assumptions, not
            # a timetable or a detector threshold.
            if state.held_seconds >= 40 and self.random.random() < 1-exp(-self.step/90):
                if port.quantity == OUTLET_OPENING:
                    state.target = self.random.uniform(0.3,1.0)
                elif port.quantity == ROOM_HEAT:
                    state.target = self.random.uniform(0.45,1.0)*float(port.normal)
                else:
                    state.target = float(port.normal)+self.random.uniform(-1.5,1.5)
                state.target = min(float(port.max),max(float(port.min),state.target))
                state.held_seconds = 0
                self.events.append({"second":second,"entity_id":port.entity_id,
                                    "quantity":port.quantity,"target":state.target,
                                    "kind":"operating_target"})
            rate = (0.004 if port.quantity == OUTLET_OPENING else
                    max(float(port.normal)*0.002,0.1) if port.quantity == ROOM_HEAT else 0.01)
            delta = min(rate*self.step,max(-rate*self.step,state.target-state.value))
            state.value += delta
            state.held_seconds += self.step
            inputs[port.point] = state.value
            inputs[port.activation_point] = True
        # Explicit simulated instrumentation noise: persistent per-probe offset
        # plus a temporally correlated shared component, separate from physics.
        decay = exp(-self.step/60)
        self.shared_noise = decay*self.shared_noise + (1-decay*decay)**0.5*self.random.gauss(0,0.02)
        for port in self.noise_ports:
            value = self.sensor_offsets[port.point]+self.shared_noise+self.random.gauss(0,0.01)
            inputs[port.point] = min(float(port.max),max(float(port.min),value))
            inputs[port.activation_point] = True
        # Eligibility follows an observed normal baseline, not a sampled future
        # onset. A bounded run can legitimately finish with no fault realization.
        started_this_tick = False
        for equipment in self.equipment:
            change, port = equipment.change, equipment.port
            if (equipment.target is None and not started_this_tick and second >= 2*self.step
                    and equipment.random.random() < 1-exp(-self.step/change.mean_wait_seconds)):
                equipment.target = equipment.random.uniform(change.target_min, change.target_max)
                started_this_tick = True
                self.events.append({"second": second, "entity_id": port.entity_id,
                                    "quantity": port.quantity, "target": equipment.target,
                                    "ramp_seconds": change.ramp_seconds, "kind": "fault"})
            if equipment.target is not None:
                if change.ramp_seconds == 0:
                    equipment.value = equipment.target
                else:
                    rate = abs(float(port.normal)-equipment.target)/change.ramp_seconds
                    equipment.value += min(rate*self.step, max(-rate*self.step, equipment.target-equipment.value))
                inputs[port.point] = equipment.value
                inputs[port.activation_point] = True
        self.last_second = second
        self.last_inputs = inputs
        return dict(inputs)


    def instrument(self, sample: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """Sample an independent simulated sensor process, never a plant-health flag.

        One-second process ticks are independent of the collection phase. Episodes
        entirely between delivered samples are recorded as unobserved in the audit;
        their existence is never sent to the detector. BOPTEST base values remain
        separately recorded so this is not represented as a native FMU output.
        """
        if self.sensor is None or self.sensor_port is None:
            return sample
        second = int(read_number(sample, "time"))
        if second < self.sensor_second:
            raise ValueError("A sensor process cannot read future or rewind samples.")
        for tick in range(self.sensor_second+1, second+1):
            if (tick >= self.sensor_until + self.sensor.recovery_seconds
                    and tick >= 2*self.step and self.sensor_random.random() < 1-exp(-1/self.sensor.mean_wait_seconds)):
                self.sensor_start = tick
                self.sensor_until = tick + self.sensor_random.randint(self.sensor.duration_min_seconds, self.sensor.duration_max_seconds)
                self.sensor_amplitude = self.sensor_random.choice((-1,1))*self.sensor_random.uniform(self.sensor.amplitude_min,self.sensor.amplitude_max)
                self.events.append({"kind":"sensor_episode","second":tick,"end_second":self.sensor_until,
                                    "entity_id":self.sensor_port.entity_id,"amplitude_K":self.sensor_amplitude})
        self.sensor_second = second
        offset = self.sensor_amplitude if self.sensor_start <= second < self.sensor_until else 0.0
        base = read_number(sample, self.sensor_port.point)
        value = base + offset
        if not self.sensor_samples or self.sensor_samples[-1]["second"] != second:
            self.sensor_samples.append({"second":second,"point":self.sensor_port.point,
                "boptest_value":base,"sensor_value":value,"sensor_offset_K":offset})
        return sample | {self.sensor_port.point:value}


class InstrumentedSimulator:
    """A simulator's sensor channel may vary while its physical plant is unchanged."""
    def __init__(self, plant: Simulator, controls: StochasticControls) -> None:
        self.plant, self.controls = plant, controls

    def initialize(self) -> dict[str, JsonValue]:
        return self.controls.instrument(self.plant.initialize())

    def step_seconds(self) -> float:
        return self.plant.step_seconds()

    def measurements(self) -> dict[str, JsonValue]:
        return self.plant.measurements()

    def inputs(self) -> dict[str, JsonValue]:
        return self.plant.inputs()

    def advance(self, inputs: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return self.controls.instrument(self.plant.advance(inputs))
