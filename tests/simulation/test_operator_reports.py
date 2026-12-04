"""Check that typed reports stay within the current signed-in building run."""

from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from incident_platform.buildings.reports.demo_reports import (
    OPERATOR_REPORT_MAX_LENGTH,
    DemoReports,
    DemoReportView,
    OperatorReport,
)
from incident_platform.buildings.simulation.collect_readings import ReportDeliveryNotReady
from incident_platform.buildings.simulation.demo_catalog import (
    AuthoredReport,
    CheckedFile,
    DemoScenario,
    load_demo_catalog,
)
from incident_platform.buildings.simulation.demo_view import DemoSettings, create_demo_view
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SubmissionResult,
)

_CATALOG = Path(__file__).resolve().parents[2] / "simulation/building_catalog.json"
_ADDRESS = "http://127.0.0.1:8088"
_REPORTS = "/simulation/reports"


async def test_operator_report_route_checks_access_run_and_input(tmp_path: Path) -> None:
    app = create_demo_view(
        load_demo_catalog(_CATALOG), DemoSettings(_ADDRESS, "unused", tmp_path, 10),
        tmp_path, 8088, "viewer_key",
    )
    report = {
        "run_id": f"building_{uuid4().hex}", "floor_id": "first_floor",
        "room_id": "east_office", "text": "The office feels warm.",
    }
    signed_in = {"Authorization": "Bearer viewer_key", "Origin": _ADDRESS}
    async with httpx.AsyncClient(
        base_url=_ADDRESS, transport=httpx.ASGITransport(app, client=("127.0.0.1", 5000)),
    ) as client:
        assert (await client.post(_REPORTS, json=report)).status_code == 403
        wrong_origin = {**signed_in, "Origin": "https://other.example"}
        assert (await client.post(_REPORTS, json=report, headers=wrong_origin)).status_code == 403
        assert (await client.post(_REPORTS, json=report, headers=signed_in)).status_code == 404
        for text in (" \n ", "e" * (OPERATOR_REPORT_MAX_LENGTH + 1)):
            invalid = await client.post(_REPORTS, json={**report, "text": text}, headers=signed_in)
            assert invalid.status_code == 422
        invalid_header = {**signed_in, "Idempotency-Key": "not_a_request_id"}
        assert (await client.post(_REPORTS, json=report, headers=invalid_header)).status_code == 422


async def test_retry_uses_the_same_saved_operator_report_after_losing_a_reply() -> None:
    stored: dict[str, tuple[AnyEvidenceRecord, EvidenceDelivery]] = {}
    shown: list[DemoReportView] = []

    async def accept(record: AnyEvidenceRecord, delivery: EvidenceDelivery) -> SubmissionResult:
        previous = stored.get(delivery.event_id)
        if previous is None:
            stored[delivery.event_id] = (record, delivery)
            if delivery.sequence == 1:
                raise ConnectionError("The connection closed after saving the report.")
            return SubmissionResult(SUBMISSION_ACCEPTED, {})
        assert previous == (record, delivery)
        return SubmissionResult(SUBMISSION_DUPLICATE, {})

    def show(_incident_id: str, report: DemoReportView) -> None:
        shown.append(report)

    scenario = DemoScenario(
        id="office_exercise", name="Office exercise",
        schedule=CheckedFile(path="schedule.json", checksum="a" * 64),
        authored_reports=(AuthoredReport(
            observed_second=0, send_second=1, source_id="building_notice",
            entity_ids=("east_office",), text="A reading is ready.",
        ),),
    )
    run_id = f"building_{uuid4().hex}"
    reports = DemoReports(intake=accept, run_id=run_id, scenario=scenario, save_report=show)
    request_id = uuid4()
    report = OperatorReport(run_id=run_id, floor_id="first_floor",
                            room_id="east_office", text="  The office feels warm. ")
    with pytest.raises(ReportDeliveryNotReady):
        await reports.save_operator_report(report, 0, request_id)
    assert shown == []
    saved = await reports.save_operator_report(report, 10, request_id)
    assert saved.text == "The office feels warm." and saved.simulation_second == 0
    assert shown == [saved] and len(stored) == 1
    assert await reports.save_operator_report(report, 10, request_id) == saved
    assert shown == [saved] and len(stored) == 1
