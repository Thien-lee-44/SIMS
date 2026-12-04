import logging
from asyncio import Event, wait_for
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from json import loads
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from incident_platform.buildings.reports.demo_reports import DemoReportView, building_incident_id
from incident_platform.buildings.simulation.demo_catalog import SelectedDemo
from incident_platform.buildings.simulation.demo_run import (
    DemoRun,
    DemoSession,
    DemoStatus,
)
from incident_platform.tracing.run_logs import (
    LOG_EVENT_BUILDING_REPORT_SAVED,
    LOG_EVENT_BUILDING_RUNNING,
    LOG_EVENT_BUILDING_STARTING,
    LOG_EVENT_BUILDING_STOPPED,
    LOG_EVENT_BUILDING_STOPPING,
    use_run_logs,
)


@pytest.mark.asyncio
async def test_run_and_report_events_share_the_building_and_incident_ids() -> None:
    ready = Event()
    report_text = "The room is too warm."
    writer = Mock(min_level=logging.INFO)
    session_data: tuple[str, Callable[[str, DemoReportView], None]] | None = None

    @asynccontextmanager
    async def open_session(
        _choice: SelectedDemo, run_id: str, save_report: Callable[[str, DemoReportView], None],
    ) -> AsyncIterator[DemoSession]:
        nonlocal session_data
        session_data = run_id, save_report
        yield cast(DemoSession, Mock())

    async def collect(_session: DemoSession, stop: Event) -> DemoStatus:
        assert session_data is not None
        run_id, save_report = session_data
        report = DemoReportView(
            id="room_temperature_report", entity_id="east_office", source="field_report", origin="simulation",
            simulation_second=0, observed_at="2026-01-01T00:00:00Z",
            received_at="2026-01-01T00:00:01Z", text=report_text,
        )
        incident_id = building_incident_id(run_id)
        save_report(incident_id, report)
        save_report(incident_id, report)
        ready.set()
        await stop.wait()
        return DemoStatus.STOPPED

    with use_run_logs(writer):
        demo = DemoRun(open_session, collect)
        choice = Mock(spec=SelectedDemo)
        choice.profile = SimpleNamespace(id="office_building")
        choice.scenario = SimpleNamespace(id="room_temperature_report")
        started = await demo.start(choice)
        await wait_for(ready.wait(), timeout=2)
        stopped = await demo.stop(wait=True)

    assert stopped.status == DemoStatus.STOPPED
    entries = [loads(call.args[0].to_log_json()) for call in writer.put.call_args_list]
    assert [entry["event_name"] for entry in entries] == [
        LOG_EVENT_BUILDING_STARTING, LOG_EVENT_BUILDING_RUNNING, LOG_EVENT_BUILDING_REPORT_SAVED,
        LOG_EVENT_BUILDING_STOPPING, LOG_EVENT_BUILDING_STOPPED,
    ]
    assert {entry["run_id"] for entry in entries} == {started.run_id}
    assert {entry["incident_id"] for entry in entries} == {stopped.incident_id}
    assert len({entry["sims_trace_id"] for entry in entries}) == 1
    assert all(report_text not in str(entry) for entry in entries)
