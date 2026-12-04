"""Check the application worker without making provider calls."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_calibrated_readings import context

from incident_platform.buildings.analysis.automatic_analysis import AutomaticAnalysis
from incident_platform.buildings.analysis.building_analysis import BuildingAnalysisError
from incident_platform.buildings.analysis.source_readings import SourceAssessmentResult
from incident_platform.persistence.building_analysis_queue import (
    AnalysisJob,
    check_assessment_context,
)


def job():
    return AnalysisJob(incident_id="incident", report_id="report", building_run_id="building",
        context_checksum="checked", observed_at="2026-11-30T09:00:00Z",
        alert_at="2026-11-30T09:00:01Z", source_assessment=None, requires_source_assessment=True)


class Jobs:
    def __init__(self, items):
        self.items=list(items)
        self.finished=[]
        self.lock=asyncio.Lock()
    async def claim(self):
        async with self.lock:
            return self.items.pop(0) if self.items else None
    async def finish(self, item, result, error_code=None):
        self.finished.append((item,result,error_code))


def reply():
    return SimpleNamespace(status="completed",model_dump=lambda **kwargs:{"status":"completed","outcome":"human_handoff"})


@pytest.mark.asyncio
async def test_two_workers_dispatch_one_saved_incident_once():
    jobs=Jobs([job()])
    service=SimpleNamespace(attempts=AsyncMock(return_value=()),analyze_current=AsyncMock(return_value=reply()))
    first,second=AutomaticAnalysis(jobs,service),AutomaticAnalysis(jobs,service)
    assert sorted(await asyncio.gather(first.run_next(),second.run_next()))==[False,True]
    service.analyze_current.assert_awaited_once_with("incident","B3",report_id="report",
        require_source_assessment=True,expected_context_checksum="checked")
    assert jobs.finished[0][2] is None
    assert not await first.run_next()


@pytest.mark.asyncio
async def test_healthy_observations_with_no_incident_do_not_dispatch():
    service=SimpleNamespace(attempts=AsyncMock(),analyze_current=AsyncMock())
    assert not await AutomaticAnalysis(Jobs([]),service).run_next()
    service.attempts.assert_not_awaited()
    service.analyze_current.assert_not_awaited()


@pytest.mark.asyncio
async def test_saved_attempt_is_never_sent_to_model_again():
    service=SimpleNamespace(attempts=AsyncMock(return_value=(reply(),)),analyze_current=AsyncMock())
    jobs=Jobs([job()])
    await AutomaticAnalysis(jobs,service).run_next()
    service.analyze_current.assert_not_awaited()
    assert jobs.finished[0][2]=="analysis_already_recorded"


@pytest.mark.asyncio
async def test_source_failure_finishes_request_without_blind_retry():
    jobs=Jobs([job()])
    service=SimpleNamespace(attempts=AsyncMock(return_value=()),
        analyze_current=AsyncMock(side_effect=BuildingAnalysisError("Source failed")))
    worker=AutomaticAnalysis(jobs,service)
    assert await worker.run_next()
    assert not await worker.run_next()
    assert jobs.finished[0][2]=="BuildingAnalysisError"
    assert service.analyze_current.await_count==1


def test_source_request_rejects_future_sample_and_keeps_checked_samples():
    building=context()
    sample=building.latest[0]
    assessment=SourceAssessmentResult(source=None,reading_order=("selected",),reads=1,
        rooms_to_watch=(),recovered_reads=(),outside_model=False,selected_readings=(sample,))
    check_assessment_context(building,assessment)
    future=sample.model_copy(update={"simulation_second":building.through_simulation_second+10})
    with pytest.raises(ValueError,match="after its report cutoff"):
        check_assessment_context(building,assessment.model_copy(update={"selected_readings":(future,)}))


@pytest.mark.asyncio
async def test_worker_context_mismatch_stops_before_sources_or_model():
    from incident_platform.buildings.analysis.building_analysis import BuildingAnalysisService
    from incident_platform.contracts.baselines import B3
    building=context()
    installed=SimpleNamespace(runners={B3:object()},check_sources=AsyncMock())
    service=SimpleNamespace(_installation=installed,
        _read_current_report=AsyncMock(return_value=(object(),object(),building)),
        _check_source_readings=AsyncMock(),_run_analysis=AsyncMock())
    with pytest.raises(BuildingAnalysisError,match="queued analysis"):
        await BuildingAnalysisService.analyze_current(service,"incident",B3,
            report_id="report",expected_context_checksum="different")
    installed.check_sources.assert_not_awaited()
    service._run_analysis.assert_not_awaited()
