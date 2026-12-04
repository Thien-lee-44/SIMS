"""Check building history at the time each report reaches SIMS."""

import json
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from incident_platform.buildings.design.scene import BuildingSource
from incident_platform.buildings.reports.incident_context import (
    IncidentBuildingContext,
    ReportBuildingContext,
    SourceState,
)
from incident_platform.buildings.reports.practice_intake import PRACTICE_REPORTS, PracticeIntake
from incident_platform.buildings.reports.practice_review import (
    BUILDING_CONTEXT_FIELD,
    BUILDING_SOURCE_AT_REVIEW,
    PracticeReview,
    PracticeReviewError,
    review_practice_incident,
)
from incident_platform.buildings.reports.reading_map import ReadingMap, ReadingPath
from incident_platform.buildings.simulation.observations import (
    BuildingRun,
    ObservationBatch,
    PointReading,
    ReadingKind,
    now_utc,
)
from incident_platform.buildings.simulation.signal_map import (
    AIRFLOW_UNIT,
    FRACTION_UNIT,
    TEMPERATURE_UNIT,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.digital_twin.query_model import MapIdentity
from incident_platform.evidence.model import EvidenceKind, EvidenceWithSource
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.inference.model import (
    SETTING_NAMES,
    AdapterResponse,
    EffectiveSetting,
    GenerationSettings,
    InferenceLimits,
    InferenceRequest,
    Measurement,
    ModelIdentity,
    Usage,
)
from incident_platform.inference.port import InferencePort
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.output.model import OutputKind
from incident_platform.persistence import PersistenceError, PostgresStore
from incident_platform.persistence.building_observations import (
    BuildingObservationStore,
    BuildingSourceEnd,
)
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
)

ROOM = "east_office"
CONTROL_ROOM = "west_office"
TEMPERATURE_POINT = "east_office_temperature"
CHECKSUM = hash_bytes(b"building")
FAN = "east_supply_fan"
CONTROL_FAN = "west_supply_fan"


class ScriptedPracticeModel:
    provider = "scripted"

    def __init__(self) -> None:
        self.requests: list[InferenceRequest] = []
        self.invalid_citation = False
        self.cite_claim = True
        self.summary = "The operator reported a warm room."

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.requests.append(request)
        material = json.loads(request.messages[1].content)
        evidence_id = material["stored_evidence_records"][-1]["evidence_id"]
        reading = material.get(BUILDING_CONTEXT_FIELD)
        reference = "unavailable_report" if self.invalid_citation else evidence_id
        summary = self.summary
        missing = Measurement.unavailable("not_provided")
        return AdapterResponse(
            resolved_model=request.model, tool_requests=(), finish_reason=None,
            effective_settings=tuple(EffectiveSetting(
                name=name, requested=None, effective=None, status="not_requested", reason=None,
            ) for name in SETTING_NAMES),
            usage=Usage(input_tokens=missing, output_tokens=missing, provider_latency_ms=missing),
            completion_text=write_stable_json({
                "schema_id": OutputKind.REPORT,
                "run_id": request.context.run_id, "incident_id": request.context.incident_id,
                "state_version": request.context.state_version,
                "assessment": {"summary": summary, "claims": [{
                    "claim_id": "reported_heat", "statement": summary,
                    "evidence_refs": [{"evidence_id": reference}] if self.cite_claim else [],
                }]},
                "recommended_decision": HUMAN_HANDOFF,
                "proposed_actions": [], "unresolved_conflicts": [], "mandatory_missing_information": [],
                "outcome": {
                    "status": HUMAN_HANDOFF,
                    "reason": "Building readings were supplied." if reading else "The report needs a reading.",
                    "operator_decision_requested": "Can an operator check the room airflow?",
                },
            }).decode(),
        )


async def test_practice_uses_only_available_building_readings(store: PostgresStore, tmp_path: Path) -> None:
    origin = now_utc() - timedelta(seconds=500)
    run = BuildingRun(
        run_id=f"building_{uuid4().hex}", source_id="office_simulation", origin=origin.isoformat(),
        source=BuildingSource(
            building_id="practice_building", design_revision=1, building_hash=CHECKSUM,
            map_ref=MapIdentity(
                map_id="practice_building", map_revision="installed_design", value=CHECKSUM,
                hash_algorithm="sha-256", json_format="rfc8785", hash_fields="building_map",
            ),
        ),
        signal_map_checksum=CHECKSUM, model_checksum=CHECKSUM, step_seconds=60, collect_every_seconds=30,
    )
    readings = BuildingObservationStore(store.engine)
    await readings.start(run)
    points = (
        PointReading(
            entity_id="east_thermometer", point=TEMPERATURE_POINT, kind=ReadingKind.TEMPERATURE,
            unit=TEMPERATURE_UNIT, value=300.0,
        ),
        PointReading(
            entity_id="west_thermometer", point="west_office_temperature", kind=ReadingKind.TEMPERATURE,
            unit=TEMPERATURE_UNIT, value=294.0,
        ),
        PointReading(
            entity_id="east_airflow_sensor", point="east_office_airflow", kind=ReadingKind.AIRFLOW,
            unit=AIRFLOW_UNIT, value=0.2,
        ),
        PointReading(entity_id=FAN, point="east_fan_input", kind=ReadingKind.FAN_SETTING, unit=FRACTION_UNIT, value=0.4),
        PointReading(entity_id=CONTROL_FAN, point="west_fan_input", kind=ReadingKind.FAN_SETTING, unit=FRACTION_UNIT, value=1.0),
    )
    batch = ObservationBatch(
        simulation_second=360, received_at=now_utc().isoformat(), readings=points,
    )
    assert await readings.record(run, batch)
    assert not await readings.record(run, batch.model_copy(update={"received_at": now_utc().isoformat()}))
    changed = batch.model_copy(update={"readings": (points[0].model_copy(update={"value": 299.0}), *points[1:])})
    with pytest.raises(PersistenceError, match="same simulation time"):
        await readings.record(run, changed)
    paths = (
        ReadingPath(point=points[0].point, entity_id=points[0].entity_id, room_id=ROOM,
                    equipment_ids=(), relation_ids=("east_measurement_link",)),
        ReadingPath(point=points[1].point, entity_id=points[1].entity_id, room_id=CONTROL_ROOM,
                    equipment_ids=(), relation_ids=("west_measurement_link",)),
        ReadingPath(point=points[2].point, entity_id=points[2].entity_id, room_id=ROOM,
                    equipment_ids=(FAN,), relation_ids=("east_airflow_link",)),
        ReadingPath(point=points[3].point, entity_id=FAN, room_id=ROOM,
                    equipment_ids=(FAN,), relation_ids=("east_fan_link",)),
        ReadingPath(point=points[4].point, entity_id=CONTROL_FAN, room_id=CONTROL_ROOM,
                    equipment_ids=(CONTROL_FAN,), relation_ids=("west_fan_link",)),
    )
    context = IncidentBuildingContext(run, ReadingMap(paths, frozenset((ROOM, CONTROL_ROOM))))
    intake = PracticeIntake(store, context)
    without_twin = PracticeIntake(store)

    def report(
        incident: str, evidence_id: str, sequence: int, entities: tuple[str, ...] = (ROOM, FAN),
    ) -> tuple[EvidenceWithSource, EvidenceDelivery]:
        return EvidenceWithSource.model_validate({
            "schema_id": EvidenceKind.WITH_SOURCE, "evidence_id": evidence_id, "source_id": "operator_report",
            "modality": "field_report", "payload": {"text": "The office feels warm."},
            "observed_at": origin.isoformat(), "received_at": origin.isoformat(),
            "entity_refs": list(entities), "raw_ref": f"simulation:warm_office/operator_report/{evidence_id}",
            "processing_steps": [{"operation": "read_practice_report", "producer": "building_viewer"}],
            "parent_evidence_ids": [],
        }), EvidenceDelivery(
            run_id=incident, scenario_id="warm_office", scenario_input_id=PRACTICE_REPORTS,
            event_id=f"deliver_{evidence_id}", sequence=sequence,
        )

    incident = f"practice_{uuid4().hex}"
    off = f"practice_{uuid4().hex}"
    first = report(incident, "warm_room", 1)
    assert (await intake.ingest(*first)).status == SUBMISSION_ACCEPTED
    assert (await without_twin.ingest(*report(off, "warm_room", 1))).status == SUBMISSION_ACCEPTED
    assert await readings.read_context(off, "warm_room") is None
    adapter = ScriptedPracticeModel()
    port = InferencePort(adapter, limits=InferenceLimits(
        max_input_chars=32000, max_tools=1, max_output_chars=10000, max_tool_requests=1, max_timeout_ms=1000,
    ))

    async def review(condition: DigitalTwinCondition, incident_id: str = incident) -> PracticeReview:
        return await review_practice_incident(
            store, port, incident_id, digital_twin=condition,
            model=ModelIdentity(
                provider=adapter.provider, model_id="practice_reply", revision=None, revision_status="unavailable",
            ),
            settings=GenerationSettings(
                settings_id="practice_review", temperature=None, top_p=None, max_output_tokens=None, seed=None,
            ),
            timeout_ms=1000,
        )

    enabled = await review(DIGITAL_TWIN_ON)
    disabled = await review(DIGITAL_TWIN_OFF)
    with pytest.raises(PracticeReviewError, match="no saved Digital Twin readings"):
        await review(DIGITAL_TWIN_ON, off)
    assert len(adapter.requests) == 2
    assert enabled.basis == disabled.basis
    assert enabled.report_id == disabled.report_id == first[0].evidence_id
    assert enabled.draft_handoff.outcome.status == disabled.draft_handoff.outcome.status == HUMAN_HANDOFF
    on_call = json.loads(adapter.requests[0].messages[1].content)
    off_call = json.loads(adapter.requests[1].messages[1].content)
    on_context = ReportBuildingContext.model_validate(on_call[BUILDING_CONTEXT_FIELD])
    twin_fields = {BUILDING_CONTEXT_FIELD, BUILDING_SOURCE_AT_REVIEW}
    assert twin_fields.isdisjoint(off_call)
    assert {field: value for field, value in on_call.items() if field not in twin_fields} == off_call
    assert enabled.saved_readings == on_context.history and disabled.saved_readings == ()
    assert enabled.source_at_review is not None and enabled.source_at_review.state == SourceState.CURRENT
    assert {path.room_id for path in on_context.paths} == {ROOM}
    assert {item.reading.point for item in on_context.latest} == {points[n].point for n in (0, 2, 3)}
    assert {item.simulation_second for item in on_context.history} == {360}

    # The step at 300 s arrives with the 420 s step, after the first report.
    arrived = now_utc().isoformat()
    for second in (420, 300, 480):
        assert await readings.record(run, batch.model_copy(update={
            "simulation_second": second, "received_at": arrived,
        }))
    assert (await intake.ingest(*first)).status == SUBMISSION_DUPLICATE
    initial = ReportBuildingContext.model_validate(await readings.read_context(incident, "warm_room"))
    assert initial.source_state == SourceState.CURRENT
    assert initial.through_simulation_second == 360
    assert {item.simulation_second for item in initial.history} == {360}
    assert initial.history[0].received_at == batch.received_at
    assert initial == on_context
    repeated = await review(DIGITAL_TWIN_ON)
    repeated_material = json.loads(repeated.request.messages[1].content)
    assert repeated_material[BUILDING_CONTEXT_FIELD] == on_call[BUILDING_CONTEXT_FIELD]

    await readings.end(run.run_id, BuildingSourceEnd.DISCONNECTED, now_utc())
    after_disconnect = await review(DIGITAL_TWIN_ON)
    disconnect_material = json.loads(after_disconnect.request.messages[1].content)
    assert disconnect_material[BUILDING_CONTEXT_FIELD] == on_call[BUILDING_CONTEXT_FIELD]
    assert after_disconnect.source_at_review is not None
    assert after_disconnect.source_at_review.state == SourceState.OLD
    assert after_disconnect.source_at_review.end == BuildingSourceEnd.DISCONNECTED
    assert after_disconnect.saved_readings == enabled.saved_readings
    assert (await intake.ingest(*report(incident, "follow_up", 2))).status == SUBMISSION_ACCEPTED
    later = ReportBuildingContext.model_validate(await readings.read_context(incident, "follow_up"))
    assert later.source_state == SourceState.OLD and later.source_end == BuildingSourceEnd.DISCONNECTED
    assert later.through_simulation_second == 480
    assert sorted({item.simulation_second for item in later.history}) == [300, 360, 420, 480]
    assert {item.simulation_second for item in later.latest} == {480}
    delayed = later.history[0]
    assert delayed.simulated_observed_at == (origin + timedelta(seconds=300)).isoformat().replace("+00:00", "Z")
    assert initial.read_at < delayed.received_at < later.read_at
    follow_up = await review(DIGITAL_TWIN_ON)
    later_call = json.loads(adapter.requests[-1].messages[1].content)
    assert ReportBuildingContext.model_validate(later_call[BUILDING_CONTEXT_FIELD]) == later
    assert enabled.call.timing.started_at < delayed.received_at < follow_up.call.timing.started_at
    adapter.invalid_citation = True
    with pytest.raises(PracticeReviewError, match="valid handoff"):
        await review(DIGITAL_TWIN_ON)
    adapter.invalid_citation = False
    adapter.summary = "The temperature was 330 K."
    adapter.cite_claim = False
    with pytest.raises(PracticeReviewError, match="Each draft claim must cite"):
        await review(DIGITAL_TWIN_ON)
    adapter.cite_claim = True
    draft = await review(DIGITAL_TWIN_ON)
    assert draft.draft_handoff.assessment.summary == adapter.summary
    assert draft.saved_readings == later.history
    assert all(item.reading.value != 330.0 for item in draft.saved_readings)

    assert (await intake.ingest(*report(incident, "check_fan_location", 3, (ROOM, CONTROL_FAN)))).status == (
        SUBMISSION_ACCEPTED
    )
    conflict = await review(DIGITAL_TWIN_ON)
    conflict_material = json.loads(conflict.request.messages[1].content)[BUILDING_CONTEXT_FIELD]
    assert conflict_material["equipment_outside_rooms"] == [CONTROL_FAN]
    assert {item.reading.point for item in conflict.saved_readings} == {TEMPERATURE_POINT}
    assert len(adapter.requests) == 9
    (tmp_path / "practice_review.json").write_bytes(write_stable_json({
        key: {
            "report_id": result.report_id, "basis": result.basis.model_dump(mode="json"),
            "request": result.request.model_dump(mode="json"), "model_call": result.call.model_dump(mode="json"),
            "draft_handoff": result.draft_handoff.model_dump(mode="json"),
        }
        for key, result in (("begin_with_twin", enabled), ("begin_without_twin", disabled),
                            ("after_late_reading", follow_up))
    }))
