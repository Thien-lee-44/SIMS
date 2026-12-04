"""Check that exercise intake saves reports in order and accepts exact retries."""

from asyncio import gather
from uuid import uuid4

import pytest
from incident_platform.buildings.reports.demo_reports import (
    DemoReports,
    DemoReportView,
    OperatorReport,
    OperatorReportConflict,
)
from incident_platform.buildings.reports.practice_intake import PRACTICE_REPORTS, PracticeIntake
from incident_platform.buildings.simulation.demo_catalog import (
    AuthoredReport,
    CheckedFile,
    DemoScenario,
)
from incident_platform.buildings.simulation.observations import (
    ObservationBatch,
    PointReading,
    ReadingKind,
    now_utc,
)
from incident_platform.evidence.model import EvidenceKind, EvidenceWithSource
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.errors import (
    PRACTICE_REPORT_CONFLICT,
    PRACTICE_REPORT_ORDER,
    PersistenceError,
)
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
)


async def test_practice_intake_links_each_report_once_and_checks_order(
    store: PostgresStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    intake = PracticeIntake(store)
    run_id = f"practice_{uuid4().hex}"

    def report(evidence_id: str, sequence: int, second: int) -> tuple[EvidenceWithSource, EvidenceDelivery]:
        record = EvidenceWithSource.model_validate({
            "schema_id": EvidenceKind.WITH_SOURCE,
            "evidence_id": evidence_id,
            "source_id": "east_office_detector",
            "modality": "sensor",
            "payload": {"signal": "smoke_detected"},
            "observed_at": "2026-01-01T00:00:00Z",
            "received_at": f"2026-01-01T00:00:{second:02d}Z",
            "entity_refs": ["east_office", "east_office_detector"],
            "raw_ref": f"simulation:office_smoke/east_office_detector/{evidence_id}",
            "processing_steps": [{"operation": "read_practice_report", "producer": "building_viewer"}],
            "parent_evidence_ids": [],
        })
        return record, EvidenceDelivery(
            run_id=run_id, scenario_id="office_smoke", scenario_input_id=PRACTICE_REPORTS,
            event_id=f"deliver_{evidence_id}", sequence=sequence,
        )

    alarm = report("smoke_detector_alarm", 1, 2)
    check = report("door_camera_check", 2, 20)
    result = await intake.ingest(*check)
    assert result.status == SUBMISSION_REJECTED
    assert result.detail["code"] == PRACTICE_REPORT_ORDER
    assert await store.current_state(run_id, run_id) is None
    assert await store.evidence(run_id, check[0].evidence_id) is None

    async def reject_state_change(*_args: object) -> None:
        raise PersistenceError("WRITE_FAILED", "The state change could not be saved.")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_commit_on", reject_state_change)
        with pytest.raises(PersistenceError, match="The state change could not be saved"):
            await intake.ingest(*alarm)
    assert await store.current_state(run_id, run_id) is None
    assert await store.evidence(run_id, alarm[0].evidence_id) is None

    results = await gather(intake.ingest(*alarm), intake.ingest(*alarm))
    assert {result.status for result in results} == {SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE}
    assert all(result.detail == {"incident_id": run_id, "sequence": 1} for result in results)

    changed = await intake.ingest(*report("smoke_detector_alarm", 1, 3))
    assert changed.status == SUBMISSION_REJECTED
    assert changed.detail["code"] == PRACTICE_REPORT_CONFLICT
    earlier = await intake.ingest(*report("door_camera_check", 2, 1))
    assert earlier.status == SUBMISSION_REJECTED
    assert earlier.detail["code"] == PRACTICE_REPORT_ORDER
    assert await store.evidence(run_id, check[0].evidence_id) is None

    assert (await intake.ingest(*check)).status == SUBMISSION_ACCEPTED
    assert (await intake.ingest(*alarm)).status == SUBMISSION_DUPLICATE
    assert (await intake.ingest(*check)).status == SUBMISSION_DUPLICATE
    earlier = await intake.ingest(*report("guard_report", 3, 10))
    assert earlier.status == SUBMISSION_REJECTED
    assert earlier.detail["code"] == PRACTICE_REPORT_ORDER
    state = await store.current_state(run_id, run_id)
    assert state is not None and state.state_version == 2
    assert {reference.evidence_id for reference in state.evidence_refs} == {
        alarm[0].evidence_id, check[0].evidence_id,
    }
    saved = await store.evidence(run_id, check[0].evidence_id)
    assert saved is not None and (saved.record, saved.delivery) == check


async def test_operator_reports_share_the_exercise_with_scheduled_reports(store: PostgresStore) -> None:
    intake = PracticeIntake(store)
    run_id = f"building_{uuid4().hex}"
    incident_id = run_id.replace("building_", "practice_", 1)
    reports: list[tuple[str, DemoReportView]] = []

    def show_report(saved_incident: str, report: DemoReportView) -> None:
        reports.append((saved_incident, report))

    scenario = DemoScenario(
        id="office_exercise", name="Office exercise",
        schedule=CheckedFile(path="schedule.json", checksum="a" * 64),
        authored_reports=(
            AuthoredReport(observed_second=0, send_second=1, source_id="building_notice",
                           entity_ids=("east_office",), text="The room sensor sent a reading."),
            AuthoredReport(observed_second=10, send_second=11, source_id="building_notice",
                           entity_ids=("east_office",), text="A second reading is ready."),
        ),
    )
    delivery = DemoReports(intake=intake.ingest, run_id=run_id, scenario=scenario, save_report=show_report)
    temperature = PointReading(
        entity_id="office_sensor", point="office_temperature", kind=ReadingKind.TEMPERATURE,
        unit="K", value=297.0,
    )
    first = ObservationBatch(simulation_second=0, received_at=now_utc().isoformat(), readings=(temperature,))
    second = first.model_copy(update={"simulation_second": 10})
    await delivery.send(first, 10)
    operator = OperatorReport(
        run_id=run_id, floor_id="first_floor", room_id="east_office", text="The office feels warm.",
    )
    request_id = uuid4()
    first_report, other_report = await gather(
        delivery.save_operator_report(operator, 0, request_id),
        delivery.save_operator_report(operator, 0, uuid4()),
    )
    assert first_report.id != other_report.id
    assert await delivery.save_operator_report(operator, 0, request_id) == first_report
    edited = operator.model_copy(update={"text": "The office is cooler now."})
    with pytest.raises(OperatorReportConflict):
        await delivery.save_operator_report(edited, 0, request_id)
    await delivery.send(second, 20)
    await delivery.send(second, 20)
    assert [item.origin for _, item in reports] == ["simulation", "operator", "operator", "simulation"]
    assert {saved_incident for saved_incident, _ in reports} == {incident_id}
    assert len({item.id for _, item in reports}) == 4
    for sequence, (_, view) in enumerate(reports, start=1):
        saved = await store.evidence(incident_id, view.id)
        assert saved is not None and saved.delivery.sequence == sequence
        assert saved.record.modality == "field_report"
        if view.origin == "operator":
            assert view.source == saved.record.source_id == "operator_report"
            assert saved.record.entity_refs == ("east_office",)
            assert saved.record.payload == {"text": operator.text}
    state = await store.current_state(incident_id, incident_id)
    assert state is not None and len(state.evidence_refs) == 4
