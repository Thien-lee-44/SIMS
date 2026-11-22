"""PostgreSQL ownership chain with checkpoint-style reservation/completion semantics."""

from collections.abc import Awaitable, Callable, Sequence
from typing import cast

from sqlalchemy import insert, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import checked_bytes, checked_id, storage_digest
from incident_platform.persistence.role_execution_history import (
    RoleExecutionHistory,
    replay_owned_execution,
)
from incident_platform.persistence.role_execution_records import (
    AcceptanceObserved,
    AcceptanceStarted,
    CallObserved,
    CallReserved,
    OwnedRoleEvent,
    OwnedRoleExecution,
    OwnedRoleProfile,
    digest,
    exact_bytes,
)
from incident_platform.persistence.schema import owned_role_events, owned_role_executions
from incident_platform.persistence.terminal_commands import _binding, _current
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState


def _stored[T: FullRecord](row: RowMapping, model: type[T]) -> T:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    parsed = model.model_validate(strict_json_loads(raw))
    if exact_bytes(parsed) != raw:
        raise PersistenceError("OWNED_ROLE_STORAGE_MISMATCH", "noncanonical owned observation")
    return parsed


class RoleExecutionJournal:
    """Private append surface for the installed producer, never an archive importer."""

    def __init__(self, engine: AsyncEngine, owner_id: str, profile: OwnedRoleProfile) -> None:
        self.engine = engine
        self.owner_id = checked_id(owner_id)
        self.profile = OwnedRoleProfile.model_validate(profile)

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
                    "OWNED_ROLE_CAPABILITY",
                    "foundation requires active State with zero routing episodes",
                )
            existing = (
                (
                    await connection.execute(
                        select(owned_role_executions).where(
                            owned_role_executions.c.execution_id == identity
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            header = OwnedRoleExecution(
                schema_id="owned_role_execution",
                schema_version="1.0.0",
                execution_id=identity,
                owner_id=self.owner_id,
                trace_id=checked_id(trace_id),
                basis=bind_incident_state(state),
                profile=self.profile,
                profile_hash=digest(exact_bytes(self.profile)),
            )
            if existing is not None:
                if exact_bytes(_stored(existing, OwnedRoleExecution)) != exact_bytes(header):
                    raise PersistenceError(
                        "OWNED_ROLE_ID_CONFLICT",
                        "execution identity already belongs to different scope",
                    )
                return await self._load(connection, identity, lock=False)
            raw = exact_bytes(header)
            await connection.execute(
                insert(owned_role_executions).values(
                    execution_id=identity,
                    run_id=run_id,
                    incident_id=incident_id,
                    state_version=state.state_version,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
        return replay_owned_execution(header, ())

    async def inspect(self, execution_id: str) -> RoleExecutionHistory:
        """Historical ownership inspection; never redispatch or fresh source approval."""
        async with read_transaction(self.engine) as connection:
            return await self._load(connection, checked_id(execution_id), lock=False)

    async def _load(
        self, connection: AsyncConnection, execution_id: str, *, lock: bool
    ) -> RoleExecutionHistory:
        statement = select(owned_role_executions).where(
            owned_role_executions.c.execution_id == execution_id
        )
        if lock:
            statement = statement.with_for_update()
        row = (await connection.execute(statement)).mappings().one_or_none()
        header = self._header(row)
        rows = (
            (
                await connection.execute(
                    select(owned_role_events)
                    .where(owned_role_events.c.execution_id == execution_id)
                    .order_by(owned_role_events.c.sequence)
                )
            )
            .mappings()
            .all()
        )
        return self._history(header, rows)

    def load_on(self, connection: Connection, execution_id: str) -> RoleExecutionHistory:
        """Actual owned history on the caller's active async run_sync connection.

        The final completion seals progression. This read is historical ownership,
        not a replacement for the terminal command's current-head/source checks.
        """
        if connection.engine is not self.engine.sync_engine or not connection.in_transaction():
            raise ValueError("owned execution requires its installed active transaction")
        row = connection.execute(
            select(owned_role_executions).where(
                owned_role_executions.c.execution_id == checked_id(execution_id)
            )
        ).mappings().one_or_none()
        header = self._header(row)
        rows = connection.execute(
            select(owned_role_events).where(
                owned_role_events.c.execution_id == execution_id
            ).order_by(owned_role_events.c.sequence)
        ).mappings().all()
        return self._history(header, rows)

    def _header(self, row: RowMapping | None) -> OwnedRoleExecution:
        if row is None:
            raise PersistenceError("OWNED_ROLE_NOT_FOUND", "no installed execution receipt")
        header = _stored(row, OwnedRoleExecution)
        if (
            (
                header.execution_id,
                header.basis.run_id,
                header.basis.incident_id,
                header.basis.state_version,
            )
            != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])
            or header.owner_id != self.owner_id
            or exact_bytes(header.profile) != exact_bytes(self.profile)
        ):
            raise PersistenceError(
                "OWNED_ROLE_STORAGE_MISMATCH",
                "execution differs from installed owner/profile/index",
            )
        return header

    @staticmethod
    def _history(
        header: OwnedRoleExecution, rows: Sequence[RowMapping]
    ) -> RoleExecutionHistory:
        events = tuple(_stored(row, OwnedRoleEvent) for row in rows)
        if any(
            (event.execution_id, event.sequence) != (row["execution_id"], row["sequence"])
            for event, row in zip(events, rows, strict=True)
        ):
            raise PersistenceError(
                "OWNED_ROLE_STORAGE_MISMATCH", "event index differs from document"
            )
        return replay_owned_execution(header, events)

    async def _active(self, connection: AsyncConnection, basis: StateBinding) -> IncidentState:
        state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
        if not isinstance(state, IncidentState) or _binding(state) != basis:
            raise PersistenceError(
                "OWNED_ROLE_STALE_STATE", "original live execution basis is no longer current"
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
        # Serialize on the execution owner, then exact head. No provider or semantic
        # inference runs inside this transaction. Failed result observations can be
        # retained historically after a head change; fresh admission cannot.
        async with write_transaction(self.engine) as connection:
            current = await self._load(connection, parent.execution.execution_id, lock=True)
            if current.last_hash != parent.last_hash or len(current.events) != len(parent.events):
                raise PersistenceError(
                    "OWNED_ROLE_PARENT_CONFLICT", "execution has an unresolved or changed parent"
                )
            if require_active:
                await self._active(connection, current.execution.basis)
            if isinstance(observation, AcceptanceObserved) and source_guard is None:
                raise PersistenceError(
                    "OWNED_ROLE_SOURCE_OWNER_REQUIRED",
                    "live acceptance publication requires independent current sources",
                )
            if source_guard is not None:
                await source_guard(connection)
            event = OwnedRoleEvent(
                schema_id="owned_role_event",
                schema_version="1.0.0",
                execution_id=current.execution.execution_id,
                sequence=len(current.events),
                previous_hash=current.last_hash,
                observation=observation,
            )
            advanced = replay_owned_execution(current.execution, (*current.events, event))
            raw = exact_bytes(event)
            await connection.execute(
                insert(owned_role_events).values(
                    execution_id=event.execution_id,
                    sequence=event.sequence,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
            if source_guard is not None:
                await source_guard(connection)
        return advanced
