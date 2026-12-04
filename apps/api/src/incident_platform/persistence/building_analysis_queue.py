"""Queue one automatic analysis for a saved building incident and report."""
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from pydantic import JsonValue
from sqlalchemy import Column, DateTime, MetaData, String, Table, func, select, update
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncEngine

from incident_platform.buildings.analysis.source_readings import SourceAssessmentResult
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.reports.incident_context import ReportBuildingContext
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.persistence.building_observations import BuildingObservationStore
from incident_platform.persistence.records import checked_id
from incident_platform.persistence.transaction import read_transaction, write_transaction


class AnalysisJobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class AnalysisJob(DesignRecord):
    incident_id: str
    report_id: str
    building_run_id: str
    context_checksum: str
    observed_at: str
    alert_at: str
    source_assessment: SourceAssessmentResult | None
    requires_source_assessment: bool

_tables = MetaData()
_jobs = Table(
    "building_analysis_queue", _tables,
    Column("incident_id", String, primary_key=True),
    Column("report_id", String), Column("building_run_id", String),
    Column("document", JSONB), Column("status", String),
    Column("queued_at", DateTime(timezone=True)),
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
    Column("result", JSONB), Column("error_code", String),
)

class AnalysisJobs(Protocol):
    async def claim(self) -> AnalysisJob | None: ...
    async def finish(self, job: AnalysisJob, result: dict[str, JsonValue] | None,
                     error_code: str | None = None) -> None: ...

class BuildingAnalysisQueue:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def context(self, incident_id: str, report_id: str) -> ReportBuildingContext:
        document = await BuildingObservationStore(self.engine).read_context(checked_id(incident_id), checked_id(report_id))
        if document is None:
            raise ValueError("Automatic analysis needs the saved report context.")
        return ReportBuildingContext.model_validate(document)

    async def enqueue(self, incident_id: str, report_id: str,
                      assessment: SourceAssessmentResult | None) -> bool:
        incident_id, report_id = checked_id(incident_id), checked_id(report_id)
        context = await self.context(incident_id, report_id)
        check_assessment_context(context, assessment)
        async with write_transaction(self.engine) as connection:
            times = [reading.received_at for reading in context.latest]
            times.extend(indicator.observed_at for indicator in context.indicators)
            if not times:
                raise ValueError("Automatic analysis needs a saved observation.")
            job = AnalysisJob(
                incident_id=incident_id, report_id=report_id, building_run_id=context.run.run_id,
                context_checksum=hash_bytes(write_model_json(context)),
                observed_at=max(times, key=datetime.fromisoformat), alert_at=context.report_received_at,
                source_assessment=assessment, requires_source_assessment=bool(context.latest),
            )
            result = await connection.execute(insert(_jobs).values(
                incident_id=incident_id, report_id=report_id, building_run_id=context.run.run_id,
                document=job.model_dump(mode="json"), status=AnalysisJobStatus.QUEUED.value,
                queued_at=func.clock_timestamp(),
            ).on_conflict_do_nothing().returning(_jobs.c.incident_id))
            return result.scalar_one_or_none() is not None

    async def claim(self) -> AnalysisJob | None:
        async with write_transaction(self.engine) as connection:
            row = (await connection.execute(select(_jobs).where(
                _jobs.c.status == AnalysisJobStatus.QUEUED.value,
            ).order_by(_jobs.c.queued_at, _jobs.c.incident_id).limit(1)
                .with_for_update(skip_locked=True))).mappings().one_or_none()
            if row is None:
                return None
            job = AnalysisJob.model_validate(row["document"])
            await connection.execute(update(_jobs).where(_jobs.c.incident_id == job.incident_id).values(
                status=AnalysisJobStatus.RUNNING.value, started_at=func.clock_timestamp(),
            ))
            return job

    async def finish(self, job: AnalysisJob, result: dict[str, JsonValue] | None,
                     error_code: str | None = None) -> None:
        async with write_transaction(self.engine) as connection:
            await connection.execute(update(_jobs).where(
                _jobs.c.incident_id == job.incident_id, _jobs.c.status == AnalysisJobStatus.RUNNING.value,
            ).values(status=AnalysisJobStatus.FAILED.value if error_code else AnalysisJobStatus.COMPLETED.value,
                     finished_at=func.clock_timestamp(), result=result, error_code=error_code))

    async def assessment(self, context: ReportBuildingContext) -> SourceAssessmentResult | None:
        async with read_transaction(self.engine) as connection:
            documents: list[object] = list((await connection.execute(select(_jobs.c.document).where(
                _jobs.c.building_run_id == context.run.run_id,
            ))).scalars().all())
        for document in documents:
            job = AnalysisJob.model_validate(document)
            if job.context_checksum == hash_bytes(write_model_json(context)):
                return job.source_assessment
        raise ValueError("The queued source assessment belongs to another report context.")

    async def status(self, building_run_id: str) -> dict[str, JsonValue]:
        async with read_transaction(self.engine) as connection:
            row = (await connection.execute(select(_jobs).where(
                _jobs.c.building_run_id == building_run_id,
            ).order_by(_jobs.c.queued_at.desc()).limit(1))).mappings().one_or_none()
        if row is None:
            return {}
        job = AnalysisJob.model_validate(row["document"])
        value: dict[str, JsonValue] = {"status": row["status"], "report_id": job.report_id,
            "incident_id": job.incident_id, "observed_at": job.observed_at, "alert_at": job.alert_at}
        for key in ("queued_at", "started_at", "finished_at"):
            at = row[key]
            value[key] = at.isoformat() if at is not None else None
        result = row["result"]
        if isinstance(result, dict):
            for key in ("execution_id", "trace_id", "outcome", "model_calls"):
                value[key] = result.get(key)
        if row["error_code"] is not None:
            value["error_code"] = row["error_code"]
        return value


def check_assessment_context(context: ReportBuildingContext, assessment: SourceAssessmentResult | None) -> None:
    if assessment is None:
        return
    for sample in assessment.selected_readings:
        if (context.through_simulation_second is None
            or sample.simulation_second > context.through_simulation_second
            or datetime.fromisoformat(sample.received_at) > datetime.fromisoformat(context.read_at)):
            raise ValueError("A source assessment cannot use observations after its report cutoff.")
