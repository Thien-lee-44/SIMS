"""Keep real report times when the clock moves backward."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from incident_platform.buildings.reports import demo_reports
from incident_platform.buildings.reports.demo_reports import DemoReports, DemoReportView
from incident_platform.buildings.simulation.collect_readings import (
    ReportDeliveryNotReady,
)
from incident_platform.buildings.simulation.demo_catalog import (
    CheckedFile,
    DemoScenario,
    ReportTime,
)
from incident_platform.buildings.simulation.observations import (
    ObservationBatch,
    PointReading,
    ReadingKind,
)
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.scenario.scheduler import SUBMISSION_ACCEPTED, SubmissionResult


@pytest.mark.parametrize("saved_first", [False, True])
async def test_scheduled_report_waits_for_real_clock_before_sending(
    monkeypatch: pytest.MonkeyPatch, saved_first: bool,
) -> None:
    accepted: list[tuple[AnyEvidenceRecord, EvidenceDelivery]] = []
    shown: list[DemoReportView] = []

    async def accept(record: AnyEvidenceRecord, delivery: EvidenceDelivery) -> SubmissionResult:
        accepted.append((record, delivery))
        return SubmissionResult(SUBMISSION_ACCEPTED, {})

    scenario = DemoScenario(
        id="office_readings", name="Office readings",
        schedule=CheckedFile(path="schedule.json", checksum="a" * 64),
        source_type="sensor", reading_ids=("office_sensor",),
        report_times=(ReportTime(observed_second=0, send_second=1),
                      ReportTime(observed_second=10, send_second=11)),
    )
    reports = DemoReports(
        intake=accept, run_id=f"building_{uuid4().hex}", scenario=scenario,
        save_report=lambda _incident, report: shown.append(report),
    )
    reading = PointReading(
        entity_id="office_sensor", point="office_temperature",
        kind=ReadingKind.TEMPERATURE, unit="K", value=297.0,
    )
    batch = ObservationBatch(
        simulation_second=0, received_at="2026-01-01T00:00:09Z", readings=(reading,),
    )
    if saved_first:
        monkeypatch.setattr(demo_reports, "now_utc", lambda: datetime(2026, 1, 1, 0, 0, 10, tzinfo=UTC))
        await reports.send(batch, 10)
        batch = batch.model_copy(update={"simulation_second": 10})
    earlier = datetime(2026, 1, 1, 0, 0, 9 if saved_first else 8, tzinfo=UTC)
    monkeypatch.setattr(demo_reports, "now_utc", lambda: earlier)
    with pytest.raises(ReportDeliveryNotReady, match="clock"):
        await reports.send(batch, batch.simulation_second + 10)
    assert len(accepted) == len(shown) == int(saved_first)

    later = datetime(2026, 1, 1, 0, 0, 11, tzinfo=UTC)
    monkeypatch.setattr(demo_reports, "now_utc", lambda: later)
    await reports.send(batch, batch.simulation_second + 10)
    await reports.send(batch, batch.simulation_second + 10)
    assert len(accepted) == len(shown) == int(saved_first) + 1
    record, delivery = accepted[-1]
    assert record.observed_at == batch.received_at
    assert datetime.fromisoformat(record.received_at) == later
    assert delivery.sequence == int(saved_first) + 1
    assert record.payload == {"signal": "temperature", "unit": "K", "value": 297.0}
