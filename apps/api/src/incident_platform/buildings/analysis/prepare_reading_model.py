"""Prepare a temporal reading model from an independent BOPTEST exploration set."""

import argparse
from math import fsum, sqrt
from pathlib import Path

from incident_platform.buildings.analysis.analysis_sources import SourceFile, read_source_file
from incident_platform.buildings.analysis.calibrated_readings import (
    CalibrationPoint,
    CalibrationRow,
    ReadingCalibration,
)
from incident_platform.buildings.analysis.operating_reference import OperatingReferenceFiles
from incident_platform.buildings.design.components import (
    AirflowSensor,
    AirOutlet,
    DesignRecord,
    TemperatureSensor,
)
from incident_platform.buildings.design.spec import building_spec_hash, load_building_spec
from incident_platform.buildings.simulation.observations import ReadingKind
from incident_platform.buildings.simulation.recording import read_frame
from incident_platform.buildings.simulation.signal_map import (
    OUTDOOR_TEMPERATURE,
    OUTLET_OPENING,
    ROOM_HEAT,
    SignalMap,
)
from incident_platform.buildings.simulation.telemetry import TelemetryRun
from incident_platform.common.files import write_new_file
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads


class ExplorationRecording(DesignRecord):
    group: StableId
    source_class: StableId
    files: OperatingReferenceFiles


class ExplorationInputs(DesignRecord):
    design: SourceFile
    policy: SourceFile
    reference_class: StableId
    recordings: tuple[ExplorationRecording, ...]


def prepare_reading_model(inputs: ExplorationInputs, root: Path) -> ReadingCalibration:
    """Fit dispersion on independent paths, never on an analysis report."""
    design = load_building_spec(inputs.design.read(root))
    policy = strict_json_loads(inputs.policy.read(root))
    if not isinstance(policy, dict):
        raise TypeError("Use a checked acquisition-policy object.")
    runs = []
    signals = None
    identities = set()
    groups: dict[tuple[str, str], list[TelemetryRun]] = {}
    replies_by_run = {}
    for item in inputs.recordings:
        run = TelemetryRun.model_validate(strict_json_loads(item.files.recording.read(root)))
        current_signals = SignalMap.model_validate(strict_json_loads(item.files.signal_map.read(root)))
        replies = strict_json_loads(item.files.replies.read(root))
        if (run.building_id != design.building_id or run.building_hash != building_spec_hash(design)
            or run.design_revision != design.design_revision
            or run.signal_map_checksum != item.files.signal_map.checksum
            or (current_signals.building_id, current_signals.design_revision, current_signals.building_hash)
            != (run.building_id, run.design_revision, run.building_hash)):
            raise ValueError("Every calibration recording must match the checked design and signal map.")
        if not isinstance(replies, list) or len(replies) != len(run.frames):
            raise ValueError("Every recording needs its complete original simulator replies.")
        if any(not isinstance(reply, dict) or read_frame(reply, frame.time_seconds, current_signals) != frame
               for reply, frame in zip(replies, run.frames, strict=True)):
            raise ValueError("Calibration values differ from the original simulator replies.")
        if run.run_id in identities:
            raise ValueError("Use distinct independent calibration runs.")
        identities.add(run.run_id)
        groups.setdefault((item.group, item.source_class), []).append(run)
        replies_by_run[run.run_id] = tuple(reply for reply in replies if isinstance(reply, dict))
        runs.append((item, run))
        if signals is not None and current_signals != signals:
            raise ValueError("One prepared reading model must use one exact signal map.")
        signals = current_signals
    if not runs or signals is None:
        raise ValueError("Independent calibration recordings are required.")
    first = runs[0][1]
    times = tuple(frame.time_seconds for frame in first.frames)
    if any((run.fmu_checksum, run.signal_map_checksum, tuple(frame.time_seconds for frame in run.frames))
           != (first.fmu_checksum, first.signal_map_checksum, times) for _, run in runs):
        raise ValueError("Calibration runs must share their exact FMU, signal map and observation times.")
    classes = {item.source_class for item, _ in runs}
    group_ids = {item.group for item, _ in runs}
    if len(classes) < 2 or len(group_ids) < 2 or any((group, source) not in groups for group in group_ids for source in classes):
        raise ValueError("Use at least two complete independent groups, with every source represented.")
    if inputs.reference_class not in classes or any(
        len(groups[group, inputs.reference_class]) != 1 for group in group_ids
    ):
        raise ValueError("Each group needs exactly one independent reference condition.")
    operating = {OUTDOOR_TEMPERATURE, ROOM_HEAT, OUTLET_OPENING}
    for item, run in runs:
        reference_run = groups[item.group, inputs.reference_class][0]
        for reply, nominal in zip(replies_by_run[run.run_id], replies_by_run[reference_run.run_id], strict=True):
            for port in signals.inputs:
                if (port.point not in reply or port.point not in nominal
                    or port.quantity in operating and reply[port.point] != nominal[port.point]
                    or port.quantity not in operating and nominal[port.point] != port.normal):
                    raise ValueError("Calibration groups require matched operating inputs and a nominal reference.")
    physical = tuple(signals.measurements)
    matrices = {
        run.run_id: tuple({reading.point: float(reading.value) for reading in frame.readings} for frame in run.frames)
        for _, run in runs
    }
    errors = {}
    for point in physical:
        residuals: list[float] = []
        dof = 0
        for source in sorted(classes):
            class_runs = [run for item, run in runs if item.source_class == source]
            for time_index in range(len(times)):
                values = [matrices[run.run_id][time_index][point.point] for run in class_runs]
                mean = fsum(values) / len(values)
                residuals.extend((value - mean) ** 2 for value in values)
                dof += len(values) - 1
        variance = fsum(residuals) / dof
        if variance > 0:
            errors[point.point] = sqrt(variance)
    points = tuple(CalibrationPoint(
        point=point.point, entity_id=point.entity_id, quantity=ReadingKind(point.quantity),
        unit=point.unit, error_scale=errors[point.point],
    ) for point in physical if point.point in errors)
    if not points:
        raise ValueError("The independent paths provide no positive model-residual scale; do not invent one.")
    outlets = {item.entity_id: item for item in design.equipment if isinstance(item, AirOutlet)}
    rooms = {}
    for sensor in design.sensors:
        if isinstance(sensor, TemperatureSensor):
            rooms[sensor.entity_id] = sensor.room_id
        elif isinstance(sensor, AirflowSensor):
            rooms[sensor.entity_id] = outlets[sensor.outlet_id].served_room_id
    rows = []
    for item, run in runs:
        matrix = matrices[run.run_id]
        reference_run = groups[item.group, inputs.reference_class][0]
        reference = matrices[reference_run.run_id]
        reference_files = next(candidate.files for candidate, saved in runs if saved.run_id == reference_run.run_id)
        rows.append(CalibrationRow(
            source_class=item.source_class, run_id=run.run_id, recording_checksum=item.files.recording.checksum,
            values=tuple(frame[point.point] for frame in matrix for point in points),
            reference_values=tuple(frame[point.point] for frame in reference for point in points),
            reference_run_id=reference_run.run_id,
            reference_recording_checksum=reference_files.recording.checksum,
            rooms_by_step=tuple(tuple(sorted({
                rooms[point.entity_id] for point in points
                if frame[point.point] != reference[index][point.point]
            })) for index, frame in enumerate(matrix)),
        ))
    return ReadingCalibration.model_validate({
        "schema_id": "building_temporal_reading_calibration",
        "building_id": design.building_id, "model_checksum": first.fmu_checksum,
        "signal_map_checksum": first.signal_map_checksum,
        "uncertainty_policy": (
            "Pooled within-source, same-point and same-time sample residual dispersion across independent "
            "exploration groups. It describes variation among model paths, not measured sensor accuracy. "
            "Zero-dispersion points are excluded rather than assigned an invented noise floor. "
            "Room watch candidates are physical deviations from each group's paired reference, not confirmed causes."
        ),
        "policy_source_checksum": inputs.policy.checksum,
        "settings": policy["settings"], "extra_read_limit": policy["extra_read_limit"],
        "times": times, "points": points, "rows": rows, "baseline_source": inputs.reference_class,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs = ExplorationInputs.model_validate(strict_json_loads(read_source_file(args.manifest)))
    profile = prepare_reading_model(inputs, args.manifest.parent)
    write_new_file(args.output, write_model_json(profile))
    print("Prepared the checked independent temporal reading model.")


if __name__ == "__main__":
    main()
