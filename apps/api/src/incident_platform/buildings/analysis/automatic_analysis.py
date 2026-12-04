"""Run queued incident analyses in the application lifecycle, independently of input producers."""
from asyncio import Event, wait_for
from typing import Protocol

from sqlalchemy.exc import SQLAlchemyError

from incident_platform.buildings.analysis.building_analysis import (
    BuildingAnalysisAttempt,
    BuildingAnalysisError,
)
from incident_platform.contracts.baselines import B3, Baseline
from incident_platform.persistence.building_analysis_queue import AnalysisJobs

POLL_SECONDS = 0.25

class IncidentAnalysis(Protocol):
    async def attempts(self, incident_id: str) -> tuple[BuildingAnalysisAttempt, ...]: ...
    async def analyze_current(self, incident_id: str, configuration: Baseline, *,
                              report_id: str | None = None,
                              require_source_assessment: bool = False,
                              expected_context_checksum: str | None = None) -> BuildingAnalysisAttempt: ...

class AutomaticAnalysis:
    def __init__(self, jobs: AnalysisJobs, service: IncidentAnalysis) -> None:
        self.jobs, self.service = jobs, service
        self.stop_requested = Event()

    async def run_next(self) -> bool:
        job = await self.jobs.claim()
        if job is None:
            return False
        try:
            # An interrupted execution is never submitted to the provider a second time.
            existing = await self.service.attempts(job.incident_id)
            if existing:
                await self.jobs.finish(job, existing[-1].model_dump(mode="json"), "analysis_already_recorded")
                return True
            result = await self.service.analyze_current(job.incident_id, B3, report_id=job.report_id,
                require_source_assessment=job.requires_source_assessment, expected_context_checksum=job.context_checksum)
            await self.jobs.finish(job, result.model_dump(mode="json"),
                                   "analysis_failed" if result.status == "failed" else None)
        except (BuildingAnalysisError, SQLAlchemyError, OSError, ValueError) as error:
            await self.jobs.finish(job, None, type(error).__name__)
        return True

    async def run(self) -> None:
        while not self.stop_requested.is_set():
            if not await self.run_next():
                try:
                    await wait_for(self.stop_requested.wait(), timeout=POLL_SECONDS)
                except TimeoutError:
                    pass

    def stop(self) -> None:
        self.stop_requested.set()
