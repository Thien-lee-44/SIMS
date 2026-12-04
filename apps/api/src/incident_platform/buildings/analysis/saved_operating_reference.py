"""Read a paired operating reference from saved simulator observations."""

from datetime import datetime
from pathlib import Path

from incident_platform.buildings.analysis.analysis_sources import SourceFile
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.spec import building_spec_hash, load_building_spec
from incident_platform.buildings.reports.incident_context import ReportBuildingContext
from incident_platform.buildings.simulation.observations import BuildingRun, ObservationBatch
from incident_platform.buildings.simulation.recording import RunSchedule, schedule_inputs
from incident_platform.buildings.simulation.signal_map import (
    OUTDOOR_TEMPERATURE,
    OUTLET_OPENING,
    ROOM_HEAT,
    SignalMap,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.model import EvidenceWithSource


class SavedReferenceFiles(DesignRecord):
    design: SourceFile
    reference_settings: SourceFile
    current_settings: SourceFile
    reference_schedule: SourceFile
    current_schedule: SourceFile
    signal_map: SourceFile
    reference_observations: SourceFile


class SavedReferenceObservations(DesignRecord):
    run_id: str
    observations: tuple[ObservationBatch, ...]


def saved_operating_reference_records(
    files: SavedReferenceFiles, root: Path, reference_run: BuildingRun,
    context: ReportBuildingContext, *, exercise_id: str,
) -> tuple[EvidenceWithSource, ...]:
    """Keep matched physical readings; never pass schedule controls to the model."""
    current = context.run
    saved = SavedReferenceObservations.model_validate(
        strict_json_loads(files.reference_observations.read(root))
    )
    if saved.run_id != reference_run.run_id:
        raise ValueError("Saved observations must belong to the selected reference run.")
    batches = saved.observations
    design = load_building_spec(files.design.read(root))
    signals = SignalMap.model_validate(strict_json_loads(files.signal_map.read(root)))
    if ((design.building_id, design.design_revision, building_spec_hash(design))
        != (current.source.building_id, current.source.design_revision, current.source.building_hash)
        or reference_run.run_id == current.run_id or reference_run.source != current.source
        or reference_run.model_checksum != current.model_checksum
        or reference_run.signal_map_checksum != current.signal_map_checksum
        or files.signal_map.checksum != current.signal_map_checksum
        or (signals.building_id, signals.design_revision, signals.building_hash)
        != (current.source.building_id, current.source.design_revision, current.source.building_hash)):
        raise ValueError("The paired reference must use another run of this building, model and map.")
    schedules = []
    for run, settings_file, schedule_file in (
        (reference_run, files.reference_settings, files.reference_schedule),
        (current, files.current_settings, files.current_schedule),
    ):
        settings = strict_json_loads(settings_file.read(root))
        schedule = RunSchedule.model_validate(strict_json_loads(schedule_file.read(root)))
        if not isinstance(settings, dict) or any(settings.get(key) != value for key, value in {
            "run_id": run.run_id, "building_id": run.source.building_id,
            "design_checksum": files.design.checksum, "model_checksum": run.model_checksum,
            "signal_map_checksum": run.signal_map_checksum, "schedule_checksum": schedule_file.checksum,
            "step_seconds": run.step_seconds, "duration_seconds": schedule.duration_seconds,
        }.items()) or schedule.step_seconds != run.step_seconds:
            raise ValueError("Saved settings must bind each run to its checked schedule and model.")
        schedule_inputs(schedule, signals)
        schedules.append(schedule)
    reference, incident = schedules
    operating = (OUTDOOR_TEMPERATURE, ROOM_HEAT, OUTLET_OPENING)
    def operating_changes(schedule: RunSchedule) -> list[tuple[int, str, str, int | float]]:
        return sorted((c.time_seconds, c.entity_id, c.quantity, c.value)
                      for c in schedule.controls if c.quantity in operating)
    ports = {(p.entity_id, p.quantity): p for p in signals.inputs}
    if (reference.duration_seconds != incident.duration_seconds
        or operating_changes(reference) != operating_changes(incident)
        or any(c.value != ports[c.entity_id, c.quantity].normal
               for c in reference.controls if c.quantity not in operating)):
        raise ValueError("Use matched operating conditions and nominal equipment inputs in the reference.")
    if context.through_simulation_second is None:
        raise ValueError("The report needs a simulation cutoff.")
    times = {item.simulation_second for item in (*context.history, *context.latest)}
    available = [
        batch for batch in batches
        if batch.simulation_second in times
        and batch.simulation_second <= context.through_simulation_second
        and datetime.fromisoformat(batch.received_at) <= datetime.fromisoformat(context.read_at)
    ]
    if len({b.simulation_second for b in available}) != len(available):
        raise ValueError("The reference contains repeated observation times.")
    available.sort(key=lambda b: b.simulation_second)
    points = {(path.point, path.entity_id) for path in context.paths}
    records = []
    for point in signals.measurements:
        if (point.point, point.entity_id) not in points:
            continue
        readings = []
        for batch in available:
            value = next((r for r in batch.readings if r.point == point.point), None)
            if value is None:
                continue
            if (value.entity_id, value.kind.value, value.unit) != (point.entity_id, point.quantity, point.unit):
                raise ValueError("A saved reference reading differs from the checked signal map.")
            readings.append({"simulation_second": batch.simulation_second, "value": value.value})
        if not readings:
            continue
        received_at = max(b.received_at for b in available)
        payload = {
            "signal": point.quantity, "unit": point.unit,
            "measurement_role": "independent_operating_reference",
            "reference_condition": "separate recorded run with matching operating conditions",
            "reference_run_id": reference_run.run_id,
            "building_id": current.source.building_id,
            "building_hash": current.source.building_hash,
            "model_checksum": current.model_checksum,
            "signal_map_checksum": current.signal_map_checksum,
            "reference_settings_checksum": files.reference_settings.checksum,
            "reference_observations_checksum": files.reference_observations.checksum,
            "current_settings_checksum": files.current_settings.checksum,
            "observation_checksums": [hash_bytes(write_model_json(b)) for b in available],
            "point": point.point, "readings": readings,
            "collection_completed_at": received_at,
            "scope": "Compare these physical channels at matching simulation times only. "
                     "The reference is not a universal fault threshold or proof about unmeasured channels.",
        }
        evidence_id = "reference_" + hash_bytes(write_stable_json(payload))
        records.append(EvidenceWithSource.model_validate({
            "schema_id": "evidence_with_source", "evidence_id": evidence_id,
            "source_id": point.entity_id, "modality": "sensor", "entity_refs": [point.entity_id],
            "observed_at": received_at, "received_at": received_at, "payload": payload,
            "raw_ref": f"simulation:{exercise_id}/{point.entity_id}/{evidence_id}",
            "processing_steps": [
                {"operation": "check_saved_run_and_matched_operating_inputs", "producer": "building_operating_reference"},
                {"operation": "select_saved_physical_points_and_times", "producer": "building_operating_reference"},
            ],
            "parent_evidence_ids": [],
        }))
    if not records:
        raise ValueError("The paired reference has no available matching physical observations.")
    return tuple(records)
