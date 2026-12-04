"""Save role history, reservations and completion records in PostgreSQL."""

from collections.abc import Awaitable, Callable, Sequence
from typing import cast

from sqlalchemy import insert, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.decisions.final_decision_commands import _binding, _current
from incident_platform.persistence.errors import ROLE_RUN_UNSUPPORTED, PersistenceError
from incident_platform.persistence.records import checked_bytes, checked_id
from incident_platform.persistence.roles.role_execution_history import (
    RoleExecutionHistory,
    replay_role_run,
)
from incident_platform.persistence.roles.role_execution_records import (
    AcceptanceObserved,
    AcceptanceStarted,
    CallObserved,
    CallReserved,
    RoleRunEvent,
    RoleRunRecord,
    RunRoleSettings,
    digest,
)
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.schema import role_run_events, role_runs
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState


def _stored[T: FullRecord](row: RowMapping, model: type[T]) -> T:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    parsed = model.model_validate(strict_json_loads(raw))
    if write_model_json(parsed) != raw:
        raise PersistenceError("SAVED_ROLE_RECORD_MISMATCH", "The saved observation does not match its original record.")
    return parsed


class RoleHistoryStore:
    """Save role calls made by the installed workflow."""

    def __init__(self, engine: AsyncEngine, service_id: str, profile: RunRoleSettings) -> None:
        self.engine = engine
        self.service_id = checked_id(service_id)
        self.profile = RunRoleSettings.model_validate(profile)

    async def create(
        self, execution_id: str, run_id: str, incident_id: str, trace_id: str
    ) -> RoleExecutionHistory:
        identity = checked_id(execution_id)
        async with write_transaction(self.engine) as connection:
            state = await _current(
                connection, checked_id(run_id), checked_id(incident_id), lock=True
            )
            if (
                not isinstance(state, IncidentState)
                or state.routing_metadata.retrieval_count
                or state.routing_metadata.replan_count
            ):
                raise PersistenceError(
                    ROLE_RUN_UNSUPPORTED,
                    "this workflow requires an active incident without earlier routing steps",
                )
            existing = (
                (
                    await connection.execute(
                        select(role_runs).where(
                            role_runs.c.execution_id == identity
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            header = RoleRunRecord(
                schema_id=RoleRecordKind.CALL_RUN,
                execution_id=identity,
                service_id=self.service_id,
                trace_id=checked_id(trace_id),
                basis=bind_incident_state(state),
                profile=self.profile,
                profile_hash=digest(write_model_json(self.profile)),
            )
            if existing is not None:
                if write_model_json(_stored(existing, RoleRunRecord)) != write_model_json(header):
                    raise PersistenceError(
                        "ROLE_RUN_ID_CONFLICT",
                        "execution identity already belongs to different scope",
                    )
                return await self._load(connection, identity, lock=False)
            raw = write_model_json(header)
            await connection.execute(
                insert(role_runs).values(
                    execution_id=identity,
                    run_id=run_id,
                    incident_id=incident_id,
                    state_version=state.state_version,
                    document=raw,
                    storage_sha256=hash_bytes(raw),
                )
            )
        return replay_role_run(header, ())

    async def inspect(self, execution_id: str) -> RoleExecutionHistory:
        """Check who wrote the saved role record."""
        async with read_transaction(self.engine) as connection:
            return await self._load(connection, checked_id(execution_id), lock=False)

    async def _load(
        self, connection: AsyncConnection, execution_id: str, *, lock: bool
    ) -> RoleExecutionHistory:
        statement = select(role_runs).where(
            role_runs.c.execution_id == execution_id
        )
        if lock:
            statement = statement.with_for_update()
        row = (await connection.execute(statement)).mappings().one_or_none()
        header = self._header(row)
        rows = (
            (
                await connection.execute(
                    select(role_run_events)
                    .where(role_run_events.c.execution_id == execution_id)
                    .order_by(role_run_events.c.sequence)
                )
            )
            .mappings()
            .all()
        )
        return self._history(header, rows)

    def load_on(self, connection: Connection, execution_id: str) -> RoleExecutionHistory:
        """Read saved role history on the caller's active run_sync connection.

        The final completion seals progression. This reads the saved records,
        not a replacement for the final command's current-head/source checks.
        """
        if connection.engine is not self.engine.sync_engine or not connection.in_transaction():
            raise ValueError("the role run needs an open transaction on the configured database")
        row = connection.execute(
            select(role_runs).where(
                role_runs.c.execution_id == checked_id(execution_id)
            )
        ).mappings().one_or_none()
        header = self._header(row)
        rows = connection.execute(
            select(role_run_events).where(
                role_run_events.c.execution_id == execution_id
            ).order_by(role_run_events.c.sequence)
        ).mappings().all()
        return self._history(header, rows)

    def _header(self, row: RowMapping | None) -> RoleRunRecord:
        if row is None:
            raise PersistenceError("ROLE_RUN_NOT_FOUND", "the role run was not found")
        header = _stored(row, RoleRunRecord)
        if (
            (
                header.execution_id,
                header.basis.run_id,
                header.basis.incident_id,
                header.basis.state_version,
            )
            != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])
            or header.service_id != self.service_id
            or write_model_json(header.profile) != write_model_json(self.profile)
        ):
            raise PersistenceError(
                "SAVED_ROLE_RECORD_MISMATCH",
                "The saved run differs from the installed run, profile, or index.",
            )
        return header

    @staticmethod
    def _history(
        header: RoleRunRecord, rows: Sequence[RowMapping]
    ) -> RoleExecutionHistory:
        events = tuple(_stored(row, RoleRunEvent) for row in rows)
        if any(
            (event.execution_id, event.sequence) != (row["execution_id"], row["sequence"])
            for event, row in zip(events, rows, strict=True)
        ):
            raise PersistenceError(
                "SAVED_ROLE_RECORD_MISMATCH", "event index differs from document"
            )
        return replay_role_run(header, events)

    async def _active(self, connection: AsyncConnection, basis: StateBinding) -> IncidentState:
        state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
        if not isinstance(state, IncidentState) or _binding(state) != basis:
            raise PersistenceError(
                "ROLE_RUN_STATE_CHANGED", "The run used an older incident state."
            )
        return state

    async def _append(
        self,
        parent: RoleExecutionHistory,
        observation: CallReserved | CallObserved | AcceptanceStarted | AcceptanceObserved,
        *,
        require_active: bool,
        source_guard: Callable[[AsyncConnection], Awaitable[None]] | None = None,
    ) -> RoleExecutionHistory:
        # Lock the execution before checking state. Keep model calls outside this
        # transaction. A failed call result can be saved after the state changes.
        # A new approval uses the current state.
        async with write_transaction(self.engine) as connection:
            current = await self._load(connection, parent.execution.execution_id, lock=True)
            if current.last_hash != parent.last_hash or len(current.events) != len(parent.events):
                raise PersistenceError(
                    "ROLE_PARENT_RUN_CONFLICT", "execution has an unresolved or changed parent"
                )
            if require_active:
                await self._active(connection, current.execution.basis)
            if isinstance(observation, AcceptanceObserved) and source_guard is None:
                raise PersistenceError(
                    "ROLE_RUN_NEEDS_SOURCE_READER",
                    "publishing the result requires sources checked against current state",
                )
            if source_guard is not None:
                await source_guard(connection)
            event = RoleRunEvent(
                schema_id=RoleRecordKind.CALL_EVENT,
                execution_id=current.execution.execution_id,
                sequence=len(current.events),
                previous_hash=current.last_hash,
                observation=observation,
            )
            advanced = replay_role_run(current.execution, (*current.events, event))
            raw = write_model_json(event)
            await connection.execute(
                insert(role_run_events).values(
                    execution_id=event.execution_id,
                    sequence=event.sequence,
                    document=raw,
                    storage_sha256=hash_bytes(raw),
                )
            )
            if source_guard is not None:
                await source_guard(connection)
        return advanced
