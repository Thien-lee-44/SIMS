"""Check an independent recording and turn matching points into citable evidence."""

from pathlib import Path

from incident_platform.buildings.analysis.analysis_sources import SourceFile
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.reports.incident_context import ReportBuildingContext
from incident_platform.buildings.simulation.recording import read_frame
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.buildings.simulation.telemetry import TelemetryRun
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.model import EvidenceWithSource


class OperatingReferenceFiles(DesignRecord):
    recording: SourceFile
    replies: SourceFile
    signal_map: SourceFile
    collection_completed_at: UtcTimestamp


def operating_reference_records(
    files: OperatingReferenceFiles, root: Path, context: ReportBuildingContext, *, exercise_id: str,
) -> tuple[EvidenceWithSource, ...]:
    """Use only checked physical points and times available to this report."""
    run = TelemetryRun.model_validate(strict_json_loads(files.recording.read(root)))
    signals = SignalMap.model_validate(strict_json_loads(files.signal_map.read(root)))
    replies = strict_json_loads(files.replies.read(root))
    source = context.run.source
    if (
        run.building_id != source.building_id
        or run.design_revision != source.design_revision
        or run.building_hash != source.building_hash
        or run.fmu_checksum != context.run.model_checksum
        or run.signal_map_checksum != context.run.signal_map_checksum
        or run.signal_map_checksum != files.signal_map.checksum
        or (signals.building_id, signals.design_revision, signals.building_hash)
        != (run.building_id, run.design_revision, run.building_hash)
        or run.run_id in (context.run.run_id, context.run.run_id.removeprefix("building_"))
    ):
        raise ValueError("The independent recording must match this building, model and signal map.")
    if (
        files.collection_completed_at > context.read_at
        or context.through_simulation_second is None
        or not isinstance(replies, list)
        or len(replies) != len(run.frames)
    ):
        raise ValueError("The independent recording was not available for this report.")
    for frame, reply in zip(run.frames, replies, strict=True):
        if not isinstance(reply, dict) or read_frame(reply, frame.time_seconds, signals) != frame:
            raise ValueError("The reference measurements differ from the original simulator replies.")
    for frame, reply in zip(run.frames, replies, strict=True):
        if frame.time_seconds <= context.through_simulation_second and (
            not isinstance(reply, dict)
            or any(reply.get(port.point) != port.normal for port in signals.inputs)
        ):
            raise ValueError("The reference window does not use the model's nominal input values.")
    points = {(path.point, path.entity_id) for path in context.paths}
    times = {item.simulation_second for item in (*context.history, *context.latest)}
    selected = [
        frame for frame in run.frames
        if frame.time_seconds in times and frame.time_seconds <= context.through_simulation_second
    ]
    records = []
    for point in signals.measurements:
        if (point.point, point.entity_id) not in points:
            continue
        values = [
            {"simulation_second": frame.time_seconds, "value": item.value}
            for frame in selected for item in frame.readings if item.point == point.point
        ]
        if not values:
            continue
        payload = {
            "signal": point.quantity, "unit": point.unit,
            "measurement_role": "independent_operating_reference",
            "reference_condition": "nominal operation in the independent recording",
            "reference_run_id": run.run_id,
            "building_id": run.building_id, "building_hash": run.building_hash,
            "model_checksum": run.fmu_checksum,
            "signal_map_checksum": run.signal_map_checksum,
            "recording_checksum": files.recording.checksum,
            "simulator_replies_checksum": files.replies.checksum,
            "point": point.point, "readings": values,
            "collection_completed_at": files.collection_completed_at,
            "scope": "Compare only these physical channels at matching simulation times. "
                     "This recorded reference is not a universal fault threshold or proof about unmeasured channels.",
        }
        evidence_id = "reference_" + hash_bytes(write_stable_json(payload))
        records.append(EvidenceWithSource.model_validate({
            "schema_id": "evidence_with_source", "evidence_id": evidence_id,
            "source_id": point.entity_id, "modality": "sensor",
            "payload": payload, "entity_refs": [point.entity_id],
            "observed_at": files.collection_completed_at,
            "received_at": files.collection_completed_at,
            "raw_ref": f"simulation:{exercise_id}/{point.entity_id}/{evidence_id}",
            "processing_steps": [
                {"operation": "check_original_simulator_readings", "producer": "building_operating_reference"},
                {"operation": "select_matching_physical_points_and_times", "producer": "building_operating_reference"},
            ],
            "parent_evidence_ids": [],
        }))
    if not records:
        raise ValueError("The reference has no physical points at the report's observed times.")
    return tuple(records)
