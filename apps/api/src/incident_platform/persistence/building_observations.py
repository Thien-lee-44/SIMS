"""Keep building readings and the context saved with an incident report."""

from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from typing import cast

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    MetaData,
    String,
    Table,
    func,
    select,
    true,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.buildings.simulation.observations import BuildingRun, ObservationBatch
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.persistence.schema import role_episode_executions
from incident_platform.persistence.transaction import read_transaction, write_transaction

_tables = MetaData()
_runs = Table(
    "building_runs", _tables,
    Column("run_id", String, primary_key=True),
    Column("document", JSONB),
    Column("ended_at", DateTime(timezone=True)),
    Column("end_reason", String),
)
_batches = Table(
    "building_observations", _tables,
    Column("run_id", String, primary_key=True),
    Column("simulation_second", BigInteger, primary_key=True),
    Column("received_at", DateTime(timezone=True)),
    Column("stored_at", DateTime(timezone=True)),
    Column("document", JSONB),
)
_contexts = Table(
    "incident_building_contexts", _tables,
    Column("run_id", String, primary_key=True),
    Column("evidence_id", String, primary_key=True),
    Column("building_run_id", String),
    Column("document", JSONB),
)


class BuildingSourceEnd(StrEnum):
    STOPPED = "stopped"
    COMPLETED = "completed"
    DISCONNECTED = "disconnected"
    SIMULATION_FAILED = "simulation_failed"
    STORAGE_FAILED = "storage_failed"
    REPORT_FAILED = "report_failed"


class BuildingObservationStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def start(self, run: BuildingRun) -> None:
        async with write_transaction(self._engine) as connection:
            await connection.execute(insert(_runs).values(
                run_id=run.run_id, document=run.model_dump(mode="json"),
            ))

    async def record(self, run: BuildingRun, batch: ObservationBatch) -> bool:
        if batch.simulation_second % run.step_seconds:
            raise ValueError("The reading time must match a simulation step.")
        key = (_batches.c.run_id == run.run_id, _batches.c.simulation_second == batch.simulation_second)
        async with write_transaction(self._engine) as connection:
            saved = await connection.execute(insert(_batches).values(
                run_id=run.run_id, simulation_second=batch.simulation_second,
                received_at=datetime.fromisoformat(batch.received_at),
                stored_at=func.clock_timestamp(), document=batch.model_dump(mode="json"),
            ).on_conflict_do_nothing().returning(_batches.c.simulation_second))
            if saved.scalar_one_or_none() is not None:
                return True
            document = await connection.scalar(select(_batches.c.document).where(*key))
            first = ObservationBatch.model_validate(document)
            if first.simulation_second != batch.simulation_second or first.readings != batch.readings:
                raise PersistenceError(
                    STORAGE_INTEGRITY_MISMATCH, "Two replies disagree at the same simulation time."
                )
            return False

    async def end(self, run_id: str, reason: BuildingSourceEnd, at: datetime) -> None:
        async with write_transaction(self._engine) as connection:
            await connection.execute(update(_runs).where(
                _runs.c.run_id == run_id, _runs.c.ended_at.is_(None),
            ).values(ended_at=at, end_reason=reason.value))

    async def source_status(
        self, run_id: str,
    ) -> tuple[datetime, datetime | None, BuildingSourceEnd | None]:
        cutoff = func.statement_timestamp()
        latest = select(_batches.c.received_at).where(
            _batches.c.run_id == run_id,
            _batches.c.received_at <= cutoff,
            _batches.c.stored_at <= cutoff,
        ).order_by(_batches.c.simulation_second.desc()).limit(1).scalar_subquery()
        async with read_transaction(self._engine) as connection:
            row = (await connection.execute(select(
                cutoff, latest, _runs.c.ended_at, _runs.c.end_reason,
            ).where(_runs.c.run_id == run_id))).one_or_none()
        if row is None:
            raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The building run is missing.")
        checked_at, last_received, ended_at, reason = cast(
            tuple[datetime, datetime | None, datetime | None, str | None], tuple(row)
        )
        end = BuildingSourceEnd(reason) if reason is not None and ended_at is not None and ended_at <= checked_at else None
        return checked_at, last_received, end

    @staticmethod
    async def recent(
        connection: AsyncConnection, run_id: str, *, limit: int,
    ) -> tuple[datetime, tuple[ObservationBatch, ...], BuildingSourceEnd | None]:
        """Use one database read for the read time, source status and readings."""
        cutoff = func.statement_timestamp()
        recent = select(_batches).where(
            _batches.c.run_id == run_id,
            _batches.c.received_at <= cutoff,
            _batches.c.stored_at <= cutoff,
        ).order_by(_batches.c.simulation_second.desc()).limit(limit).lateral()
        rows = (await connection.execute(select(
            cutoff.label("read_at"), _runs.c.ended_at, _runs.c.end_reason,
            recent.c.document, recent.c.simulation_second, recent.c.received_at,
        ).select_from(_runs.outerjoin(recent, true())).where(
            _runs.c.run_id == run_id,
        ).order_by(recent.c.simulation_second.desc()))).mappings().all()
        if not rows:
            raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The building run is missing.")
        read_at = cast(datetime, rows[0]["read_at"])
        ended = rows[0]["ended_at"]
        end = BuildingSourceEnd(rows[0]["end_reason"]) if ended is not None and ended <= read_at else None
        batches = []
        for row in rows:
            if row["document"] is None:
                continue
            batch = ObservationBatch.model_validate(row["document"])
            if (batch.simulation_second != row["simulation_second"]
                or datetime.fromisoformat(batch.received_at) != row["received_at"]):
                raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The saved reading time differs from its index.")
            batches.append(batch)
        return read_at, tuple(batches), end


    async def history_at(
        self, run: BuildingRun, *, seconds: tuple[int, ...], cutoff: datetime,
    ) -> tuple[ObservationBatch, ...]:
        """Read only observations already stored for this run at the report cutoff."""
        if any(type(second) is not int or second < 0 or second % run.step_seconds for second in seconds):
            raise ValueError("Use recorded simulation steps for the source history.")
        async with read_transaction(self._engine) as connection:
            document = await connection.scalar(select(_runs.c.document).where(_runs.c.run_id == run.run_id))
            if document is None or BuildingRun.model_validate(document) != run:
                raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The source history belongs to another building run.")
            rows = (await connection.execute(select(
                _batches.c.document, _batches.c.simulation_second, _batches.c.received_at,
            ).where(
                _batches.c.run_id == run.run_id, _batches.c.simulation_second.in_(seconds),
                _batches.c.received_at <= cutoff, _batches.c.stored_at <= cutoff,
            ).order_by(_batches.c.simulation_second))).mappings().all()
        batches = []
        for row in rows:
            batch = ObservationBatch.model_validate(row["document"])
            if (batch.simulation_second != row["simulation_second"]
                or datetime.fromisoformat(batch.received_at) != row["received_at"]):
                raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The saved source reading differs from its index.")
            batches.append(batch)
        return tuple(batches)

    @staticmethod
    async def save_context(
        connection: AsyncConnection, run_id: str, evidence_id: str, building_run_id: str,
        document: Mapping[str, object],
    ) -> None:
        await connection.execute(insert(_contexts).values(
            run_id=run_id, evidence_id=evidence_id, building_run_id=building_run_id, document=dict(document),
        ))

    async def saved_incidents(
        self, allowed_run_ids: tuple[str, ...], building_ids: tuple[str, ...], *,
        execution_prefix: str, limit: int, offset: int, search: str, analysed_only: bool,
        related_run_id: str = "", incident_id: str = "",
    ) -> tuple[tuple[str, BuildingRun, str, int], ...]:
        """List saved incidents by latest report time within the caller's run scope."""
        if not allowed_run_ids or not building_ids:
            return ()
        latest = select(
            _contexts.c.run_id, _contexts.c.building_run_id,
            _contexts.c.document["report_received_at"].astext.cast(DateTime(timezone=True)).label("report_at"),
        ).where(_contexts.c.building_run_id.in_(allowed_run_ids)).distinct(_contexts.c.run_id).order_by(
            _contexts.c.run_id, _contexts.c.document["report_received_at"].astext.cast(DateTime(timezone=True)).desc(),
            _contexts.c.evidence_id.desc(),
        ).subquery()
        roles = select(
            role_episode_executions.c.incident_id,
            func.count().label("attempt_count"),
        ).where(
            role_episode_executions.c.run_id == role_episode_executions.c.incident_id,
            func.left(role_episode_executions.c.execution_id, len(execution_prefix)) == execution_prefix,
        ).group_by(role_episode_executions.c.incident_id).subquery()
        building = _runs.c.document["source"]["building_id"].astext
        statement = select(
            latest.c.run_id, _runs.c.run_id.label("building_run_id"), _runs.c.document,
            latest.c.report_at, func.coalesce(roles.c.attempt_count, 0).label("attempt_count"),
        ).select_from(latest.join(_runs, _runs.c.run_id == latest.c.building_run_id)
                      .outerjoin(roles, roles.c.incident_id == latest.c.run_id)).where(
            _runs.c.run_id.in_(allowed_run_ids), building.in_(building_ids),
        )
        if related_run_id:
            statement = statement.where((_runs.c.run_id == related_run_id) | (latest.c.run_id == related_run_id))
        if incident_id:
            statement = statement.where(latest.c.run_id == incident_id)
        if analysed_only:
            statement = statement.where(roles.c.attempt_count > 0)
        if search:
            statement = statement.where(
                latest.c.run_id.icontains(search, autoescape=True)
                | building.icontains(search, autoescape=True))
        statement = statement.order_by(latest.c.report_at.desc(), latest.c.run_id).limit(limit).offset(offset)
        async with read_transaction(self._engine) as connection:
            rows = (await connection.execute(statement)).mappings().all()
        result = []
        for row in rows:
            run = BuildingRun.model_validate(row["document"])
            if run.run_id != row["building_run_id"]:
                raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The saved building run differs from its index.")
            result.append((str(row["run_id"]), run, row["report_at"].isoformat(), int(row["attempt_count"])))
        return tuple(result)

    async def read_context(self, run_id: str, evidence_id: str) -> dict[str, object] | None:
        async with read_transaction(self._engine) as connection:
            return cast(dict[str, object] | None, await connection.scalar(select(_contexts.c.document).where(
                _contexts.c.run_id == run_id, _contexts.c.evidence_id == evidence_id,
            )))
