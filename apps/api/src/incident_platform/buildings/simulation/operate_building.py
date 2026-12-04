"""Send fan commands to one checked simulation and report its replies."""

from dataclasses import dataclass
from math import isclose
from threading import Lock

import httpx
from pydantic import JsonValue

from incident_platform.buildings.design.components import (
    AirflowSensor,
    AirHandler,
    AirOutlet,
    DesignRecord,
)
from incident_platform.buildings.design.spec import BuildingSpec
from incident_platform.buildings.simulation.boptest import (
    SimulationOutcomeUnknown,
    check_signals,
    read_number,
)
from incident_platform.buildings.simulation.observations import (
    ObservationBatch,
    OperatingQuantity,
    OperatingReading,
    PointReading,
    ReadingKind,
    now_utc,
)
from incident_platform.buildings.simulation.recording import Simulator, read_frame
from incident_platform.buildings.simulation.signal_map import (
    AIRFLOW,
    AIRFLOW_UNIT,
    FAN_HEALTH,
    FRACTION_UNIT,
    InputPoint,
    SignalMap,
)
from incident_platform.buildings.simulation.telemetry import Second, TelemetryFrame
from incident_platform.contracts.fields import StableId


class FanCommand(DesignRecord):
    running: bool
    time_seconds: Second


class FanReading(DesignRecord):
    entity_id: StableId
    input_point: StableId
    input_value: float
    override_enabled: bool
    running: bool
    airflow_ids: tuple[StableId, ...]


class SimulationReadings(DesignRecord):
    confirmed: bool
    frame: TelemetryFrame
    previous_frame: TelemetryFrame | None
    fans: tuple[FanReading, ...]
    operating: tuple[OperatingReading, ...] = ()


class FanUnavailable(ValueError):
    """The checked model has no on and off control for this object."""


class SimulationMoved(ValueError):
    """The command was based on an earlier simulation time."""


@dataclass(frozen=True, slots=True)
class FanPort:
    input: InputPoint
    airflow_ids: tuple[str, ...]


def fan_ports(design: BuildingSpec, signals: SignalMap) -> dict[str, FanPort]:
    airflow = {
        point.entity_id for point in signals.measurements
        if point.quantity == AIRFLOW and point.unit == AIRFLOW_UNIT
    }
    outlets = {item.entity_id: item for item in design.equipment if isinstance(item, AirOutlet)}
    ports = {
        point.entity_id: point for point in signals.inputs
        if point.quantity == FAN_HEALTH and (point.min, point.max, point.normal) == (0, 1, 1)
        and point.unit == FRACTION_UNIT
    }
    fans = {}
    for handler in design.equipment:
        if not isinstance(handler, AirHandler) or handler.fan.entity_id not in ports:
            continue
        sensor_ids = tuple(
            sensor.entity_id for sensor in design.sensors
            if isinstance(sensor, AirflowSensor) and sensor.entity_id in airflow
            and outlets[sensor.outlet_id].air_handler_id == handler.entity_id
        )
        if sensor_ids:
            fans[handler.fan.entity_id] = FanPort(ports[handler.fan.entity_id], sensor_ids)
    return fans


class OperateBuilding:
    """Keep commands and replies ordered for the operator's simulation."""

    def __init__(self, simulator: Simulator, design: BuildingSpec, signals: SignalMap) -> None:
        self._simulator = simulator
        self._signals = signals
        self._ports = fan_ports(design, signals)
        self._lock = Lock()
        self._overrides: dict[str, JsonValue] = {}
        self.origin = now_utc()
        initial = simulator.initialize()
        self._received_at = now_utc()
        check_signals(signals, simulator.measurements(), simulator.inputs())
        step = simulator.step_seconds()
        if step <= 0 or not float(step).is_integer():
            raise ValueError("The interactive simulation needs a whole number of seconds per step.")
        self._step = int(step)
        self._last = self._check_reply(initial, 0)

    @property
    def step_seconds(self) -> int:
        return self._step

    def observation_batch(self) -> ObservationBatch:
        with self._lock:
            frame = self._last.frame
            readings = [
                PointReading(
                    entity_id=item.entity_id, point=item.point, kind=ReadingKind(item.quantity),
                    unit=item.unit, value=item.value,
                ) for item in frame.readings
            ]
            for fan in self._last.fans:
                port = self._ports[fan.entity_id].input
                readings.extend((
                    PointReading(entity_id=fan.entity_id, point=fan.input_point,
                                 kind=ReadingKind.FAN_SETTING, unit=port.unit, value=fan.input_value),
                    PointReading(entity_id=fan.entity_id, point=port.activation_point,
                                 kind=ReadingKind.FAN_OVERRIDE, unit=None, value=float(fan.override_enabled)),
                ))
            return ObservationBatch(
                simulation_second=frame.time_seconds, received_at=self._received_at.isoformat(),
                readings=tuple(readings), operating=self._last.operating,
            )

    def advance_readings(self) -> SimulationReadings:
        """Advance using the currently applied controls."""
        with self._lock:
            if not self._last.confirmed:
                raise SimulationOutcomeUnknown("Start a new simulation to read more points.")
            return self._advance(self._overrides)

    def advance_with_controls(
        self, controls: dict[str, JsonValue], start_second: int,
    ) -> SimulationReadings:
        """Apply checked schedule inputs at the start of one simulation step."""
        with self._lock:
            if not self._last.confirmed:
                raise SimulationOutcomeUnknown("Start a new simulation to read more points.")
            if self._last.frame.time_seconds != start_second:
                raise SimulationMoved("The schedule and simulation time do not match.")
            allowed = {
                name for point in self._signals.inputs
                for name in (point.point, point.activation_point)
            }
            if controls.keys() - allowed:
                raise ValueError("The schedule names a control outside the signal map.")
            return self._advance(self._overrides | controls)

    def readings(self) -> SimulationReadings:
        with self._lock:
            return self._last

    def check_connection(self) -> bool:
        with self._lock:
            if not self._last.confirmed:
                return False
            try:
                step = self._simulator.step_seconds()
            except (httpx.HTTPError, TypeError, ValueError):
                step = None
            if step == self._step:
                return True
            self._last = self._last.model_copy(update={"confirmed": False})
            return False

    def set_fan(self, entity_id: str, command: FanCommand) -> SimulationReadings:
        with self._lock:
            port = self._ports.get(entity_id)
            if port is None:
                raise FanUnavailable("This object has no fan switch in this simulation.")
            if not self._last.confirmed:
                raise SimulationOutcomeUnknown("Start a new simulation before sending more commands.")
            if command.time_seconds != self._last.frame.time_seconds:
                raise SimulationMoved("Refresh the readings before sending another command.")
            current = next(fan for fan in self._last.fans if fan.entity_id == entity_id)
            if current.running == command.running:
                return self._last

            point = port.input
            changed = self._overrides | {point.point: int(command.running), point.activation_point: True}
            return self._advance(changed)

    def _advance(self, controls: dict[str, JsonValue]) -> SimulationReadings:
        previous = self._last.frame
        try:
            sample = self._simulator.advance(controls)
            received_at = now_utc()
            checked = self._check_reply(sample, previous.time_seconds + self._step, previous=previous)
            for point in self._signals.inputs:
                if point.point in controls and (
                    sample.get(point.activation_point) not in (1, True)
                    or not isclose(
                        read_number(sample, point.point), read_number(controls, point.point),
                        rel_tol=1e-9, abs_tol=1e-9,
                    )
                ):
                    raise ValueError("BOPTEST returned a different control input.")
        except (httpx.HTTPError, TypeError, ValueError) as error:
            self._last = self._last.model_copy(update={"confirmed": False})
            raise SimulationOutcomeUnknown(
                "BOPTEST did not confirm the step. Start a new simulation to continue."
            ) from error
        self._overrides = controls
        self._last = checked
        self._received_at = received_at
        return checked

    def _check_reply(
        self, sample: dict[str, JsonValue], time: int, *, previous: TelemetryFrame | None = None,
    ) -> SimulationReadings:
        fans = []
        for entity_id, port in self._ports.items():
            value = read_number(sample, port.input.point)
            active = sample.get(port.input.activation_point)
            if active not in (0, 1) or not port.input.min <= value <= port.input.max:
                raise ValueError("BOPTEST did not return the fan input and its override state.")
            fans.append(FanReading(
                entity_id=entity_id, input_point=port.input.point, input_value=value,
                override_enabled=bool(active), running=(value if active else port.input.normal) > 0,
                airflow_ids=port.airflow_ids,
            ))
        return SimulationReadings(
            confirmed=True, frame=read_frame(sample, time, self._signals),
            previous_frame=previous, fans=tuple(fans),
            operating=tuple(OperatingReading(
                entity_id=point.entity_id, point=point.point,
                quantity=OperatingQuantity(point.quantity), unit=point.unit,
                value=read_number(sample, point.point),
                applied_at_second=previous.time_seconds if previous is not None else 0,
            ) for point in self._signals.inputs
                if point.quantity in set(OperatingQuantity) and point.point in sample),
        )
