"""Record a scheduled run and save the measured points apart from the controls."""

from collections import defaultdict
from pathlib import Path
from typing import Annotated, Protocol

from pydantic import Field, JsonValue, StrictInt

from incident_platform.buildings.design.components import DesignRecord, Number
from incident_platform.buildings.design.scene import BuildingHash
from incident_platform.buildings.simulation.boptest import check_signals, read_number
from incident_platform.buildings.simulation.signal_map import SIGNAL_MAP_FILE, SignalMap
from incident_platform.buildings.simulation.telemetry import (
    Second,
    TelemetryFrame,
    TelemetryReading,
    TelemetryRun,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads


class BuildResult(DesignRecord):
    compiler: str
    standard_library_commit: str
    buildings_library_commit: str
    building_hash: BuildingHash
    source_files: dict[str, BuildingHash]
    fmu_checksum: BuildingHash


class ProvisionedCase(DesignRecord):
    testcase: StableId
    fmu_checksum: BuildingHash


class ControlChange(DesignRecord):
    entity_id: StableId
    quantity: StableId
    time_seconds: Second
    value: Number


class RunSchedule(DesignRecord):
    step_seconds: Annotated[StrictInt, Field(gt=0)]
    duration_seconds: Annotated[StrictInt, Field(gt=0)]
    controls: tuple[ControlChange, ...] = ()


class Simulator(Protocol):
    def initialize(self) -> dict[str, JsonValue]: ...
    def step_seconds(self) -> float: ...
    def measurements(self) -> dict[str, JsonValue]: ...
    def inputs(self) -> dict[str, JsonValue]: ...
    def advance(self, inputs: dict[str, JsonValue]) -> dict[str, JsonValue]: ...


def check_build(
    build: Path, signal_data: bytes, signal_map: SignalMap, case: ProvisionedCase
) -> BuildResult:
    result = BuildResult.model_validate(strict_json_loads((build / "build_result.json").read_bytes()))
    if (
        result.fmu_checksum != case.fmu_checksum
        or result.fmu_checksum != hash_bytes((build / "wrapped.fmu").read_bytes())
        or result.building_hash != signal_map.building_hash
        or result.source_files.get(SIGNAL_MAP_FILE) != hash_bytes(signal_data)
    ):
        raise ValueError("The selected model, build and signal map must refer to the same files.")
    return result


def schedule_inputs(
    schedule: RunSchedule, signals: SignalMap,
) -> dict[int, dict[str, JsonValue]]:
    step = schedule.step_seconds
    duration = schedule.duration_seconds
    if duration % step:
        raise ValueError("The duration must be a whole number of simulation steps.")
    ports = {(item.entity_id, item.quantity): item for item in signals.inputs}
    changes: dict[int, dict[str, JsonValue]] = defaultdict(dict)
    for change in schedule.controls:
        time = change.time_seconds
        port = ports.get((change.entity_id, change.quantity))
        if port is None or not port.min <= change.value <= port.max:
            raise ValueError("A control must name an available input and use its allowed range.")
        if time >= duration or time % step or port.point in changes[time]:
            raise ValueError("A control change needs one value at the start of a simulation step.")
        changes[time].update({port.point: change.value, port.activation_point: True})
    return dict(changes)


def record_run(
    simulator: Simulator,
    signals: SignalMap,
    schedule: RunSchedule,
    *,
    controls: dict[int, dict[str, JsonValue]],
    case: ProvisionedCase,
    signal_checksum: str,
    run_id: str,
    received: list[dict[str, JsonValue]],
) -> TelemetryRun:
    received.append(simulator.initialize())
    step = schedule.step_seconds
    if simulator.step_seconds() != step:
        raise ValueError("The test case step must match the schedule.")
    check_signals(signals, simulator.measurements(), simulator.inputs())
    frames = [read_frame(received[-1], 0, signals)]
    active_inputs: dict[str, JsonValue] = {}
    for start in range(0, schedule.duration_seconds, step):
        active_inputs.update(controls.get(start, {}))
        received.append(simulator.advance(active_inputs))
        frames.append(read_frame(received[-1], start + step, signals))
    return TelemetryRun(
        building_id=signals.building_id, design_revision=signals.design_revision,
        building_hash=signals.building_hash, fmu_checksum=case.fmu_checksum,
        signal_map_checksum=signal_checksum, run_id=run_id, step_seconds=step,
        frames=tuple(frames),
    )


def read_frame(sample: dict[str, JsonValue], time: int, signals: SignalMap) -> TelemetryFrame:
    if read_number(sample, "time") != time:
        raise ValueError("The simulator returned a different time from the requested step.")
    readings = tuple(TelemetryReading.model_validate({
        "entity_id": item.entity_id, "point": item.point, "quantity": item.quantity,
        "unit": item.unit, "value": read_number(sample, item.point),
    }) for item in signals.measurements)
    return TelemetryFrame(time_seconds=time, readings=readings)
