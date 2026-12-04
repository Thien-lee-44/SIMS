"""Save the source check for the matching incident analysis."""

from sqlalchemy import Column, MetaData, String, Table, select
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.buildings.analysis.source_readings import SavedSourceAssessment
from incident_platform.buildings.reports.incident_context import ReportBuildingContext
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.persistence.schema import role_episode_executions
from incident_platform.persistence.transaction import read_transaction, write_transaction

_source_checks = Table(
    "building_source_checks", MetaData(),
    Column("execution_id", String, primary_key=True),
    Column("incident_id", String, nullable=False),
    Column("report_id", String, nullable=False),
    Column("document", JSONB, nullable=False),
)


_report_contexts = Table(
    "incident_building_contexts", MetaData(),
    Column("run_id", String, primary_key=True),
    Column("evidence_id", String, primary_key=True),
    Column("building_run_id", String, nullable=False),
    Column("document", JSONB, nullable=False),
)


async def _check_links(connection: AsyncConnection, record: SavedSourceAssessment) -> None:
    run = role_episode_executions.c
    execution = await connection.scalar(select(run.execution_id).where(
        run.execution_id == record.execution_id, run.run_id == record.incident_id,
        run.incident_id == record.incident_id, run.state_version == record.state_version,
    ))
    context = _report_contexts.c
    document = await connection.scalar(select(context.document).where(
        context.run_id == record.incident_id, context.evidence_id == record.report_id,
        context.building_run_id == record.building_run_id,
    ))
    if execution is not None and document is not None:
        building = ReportBuildingContext.model_validate(document)
        if (building.run.run_id, hash_bytes(write_model_json(building))) == (
            record.building_run_id, record.report_context_checksum,
        ):
            return
    raise PersistenceError(
        STORAGE_INTEGRITY_MISMATCH, "The source check does not match its analysis and report."
    )


class BuildingSourceStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def save(self, record: SavedSourceAssessment) -> None:
        document = record.model_dump(mode="json")
        async with write_transaction(self._engine) as connection:
            await _check_links(connection, record)
            statement = insert(_source_checks).values(
                execution_id=record.execution_id, incident_id=record.incident_id,
                report_id=record.report_id, document=document,
            ).on_conflict_do_nothing().returning(_source_checks.c.execution_id)
            if await connection.scalar(statement) is None:
                before = await connection.scalar(select(_source_checks.c.document).where(
                    _source_checks.c.execution_id == record.execution_id,
                ))
                if before != document:
                    raise PersistenceError(
                        STORAGE_INTEGRITY_MISMATCH, "The saved source check is different."
                    )

    async def read(self, incident_id: str, execution_id: str) -> SavedSourceAssessment | None:
        async with read_transaction(self._engine) as connection:
            row = (await connection.execute(select(
                _source_checks.c.report_id, _source_checks.c.document,
            ).where(
                _source_checks.c.incident_id == incident_id,
                _source_checks.c.execution_id == execution_id,
            ))).one_or_none()
        if row is None:
            return None
        report_id, document = row
        result = SavedSourceAssessment.model_validate(document)
        if (result.incident_id, result.execution_id, result.report_id) != (
            incident_id, execution_id, report_id,
        ):
            raise PersistenceError(
                STORAGE_INTEGRITY_MISMATCH, "The source check does not match its saved report."
            )
        return result
