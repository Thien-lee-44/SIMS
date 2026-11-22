"""Original owned live acceptance to canonical terminal commands, without reassessment."""

from collections.abc import Callable
from typing import cast

from sqlalchemy import insert, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import source_document, storage_digest
from incident_platform.persistence.role_execution_history import RoleExecutionHistory
from incident_platform.persistence.role_live_execution import OwnedRoleProducer
from incident_platform.persistence.role_terminal_records import (
    RoleTerminalRequest,
    selected_completion,
    source_request,
)
from incident_platform.persistence.schema import (
    role_terminal_intents,
    terminal_commands,
    terminal_preparations,
)
from incident_platform.persistence.terminal_commands import TerminalCommandStore, _document, _wire
from incident_platform.persistence.terminal_records import (
    TerminalCommandOutcome,
    TerminalCommandPreparation,
    TerminalCommandRequest,
)
from incident_platform.persistence.terminal_sources import load_terminal_sources
from incident_platform.persistence.transaction import read_transaction, write_transaction


def _intent(row: RowMapping, request: RoleTerminalRequest) -> None:
    recorded = _document(row, RoleTerminalRequest)
    if _wire(recorded) != _wire(request) or (
        row["command_id"],
        row["execution_id"],
        row["completion_sequence"],
    ) != (request.execution_id, request.execution_id, request.completion_sequence):
        raise PersistenceError(
            "ROLE_TERMINAL_INTENT_MISMATCH", "owned intent differs from exact completion"
        )


class _CompletionOwner:
    """Same-transaction reads of the actual journal, never a declared counter ledger."""

    def __init__(self, producer: OwnedRoleProducer) -> None:
        self.producer = producer

    def verify_on(self, connection: Connection, request: TerminalCommandRequest) -> None:
        self.producer._check_installation()
        history = self.producer._journal.load_on(connection, request.command_id)
        row = (
            connection.execute(
                select(role_terminal_intents).where(
                    role_terminal_intents.c.command_id == request.command_id
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise PersistenceError("ROLE_TERMINAL_INTENT_MISSING", "owned role intent required")
        selected = _document(row, RoleTerminalRequest)
        _intent(row, selected)
        selected_completion(history, selected)
        if _wire(source_request(history)) != _wire(request):
            raise PersistenceError(
                "TERMINAL_EXECUTION_MISMATCH", "request differs from original owned completion"
            )
        self.producer._check_installation()


class RoleTerminalCommandStore:
    """A separate installed capability; no public request1 or preparation importer."""

    def __init__(self, producer: OwnedRoleProducer, *, clock: Callable[[], str]) -> None:
        producer._check_installation()
        self._producer = producer
        self._owner = _CompletionOwner(producer)
        self._commands = TerminalCommandStore(
            producer._sources,
            service_id=producer._journal.owner_id,
            clock=clock,
            execution_owner=self._owner,
        )

    def _request(self, value: RoleTerminalRequest) -> RoleTerminalRequest:
        self._producer._check_installation()
        request = RoleTerminalRequest.model_validate(source_document(value))
        if request.owner_id != self._producer._journal.owner_id:
            raise PersistenceError(
                "ROLE_TERMINAL_OWNER_MISMATCH", "request names another installed owner"
            )
        return request

    async def _history(
        self, connection: AsyncConnection, request: RoleTerminalRequest, *, lock: bool
    ) -> RoleExecutionHistory:
        history = await self._producer._journal._load(connection, request.execution_id, lock=lock)
        selected_completion(history, request)
        self._producer._check_installation()
        return history

    async def _row(
        self, connection: AsyncConnection, request: RoleTerminalRequest
    ) -> RowMapping | None:
        return (
            (
                await connection.execute(
                    select(role_terminal_intents).where(
                        role_terminal_intents.c.command_id == request.execution_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )

    def _preparation(
        self, history: RoleExecutionHistory, request: TerminalCommandRequest, created: str
    ) -> TerminalCommandPreparation:
        entry, completed = history.acceptance, history.completed
        assert entry is not None and completed is not None
        return self._commands._observed_preparation(
            request,
            created,
            completed.assessment,
            completed.acceptance,
            completed.decision,
            entry.source_material.encode(),
        )

    async def _sources(
        self,
        connection: AsyncConnection,
        history: RoleExecutionHistory,
        request: TerminalCommandRequest,
    ) -> None:
        self._producer._check_installation()
        assert history.acceptance is not None
        loaded = await load_terminal_sources(self._producer._sources, connection, request)
        if loaded.material(request) != history.acceptance.source_material.encode():
            raise PersistenceError(
                "TERMINAL_SOURCE_DRIFT", "owned acceptance source material is no longer current"
            )
        self._producer._check_installation()

    async def _stage(
        self, request: RoleTerminalRequest
    ) -> tuple[TerminalCommandRequest, TerminalCommandOutcome | None]:
        async with write_transaction(self._producer._sources.engine) as connection:
            history = await self._history(connection, request, lock=True)
            derived = source_request(history)
            row = await self._row(connection, request)
            if row is not None:
                _intent(row, request)
                reservation = await self._commands._owned_request(connection, derived)
                stored = (
                    (
                        await connection.execute(
                            select(terminal_preparations).where(
                                terminal_preparations.c.command_id == request.execution_id
                            )
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                expected = self._preparation(history, derived, cast(str, reservation["created_at"]))
                if stored is None or _wire(_document(stored, TerminalCommandPreparation)) != _wire(
                    expected
                ):
                    raise PersistenceError(
                        "ROLE_TERMINAL_PREPARATION_MISMATCH",
                        "original owned preparation is unavailable",
                    )
                await connection.run_sync(self._owner.verify_on, derived)
                return derived, await self._commands._outcome(connection, request.execution_id)
            collision = (
                await connection.execute(
                    select(terminal_commands.c.command_id).where(
                        terminal_commands.c.command_id == request.execution_id
                    )
                )
            ).first()
            if collision is not None:
                raise PersistenceError(
                    "ROLE_TERMINAL_COMMAND_CONFLICT", "identity already belongs to another command"
                )
            _, created = await self._commands._reserve_on(connection, derived)
            await self._sources(connection, history, derived)
            await self._commands._retain_preparation_on(
                connection, derived, self._preparation(history, derived, created)
            )
            raw = _wire(request)
            await connection.execute(
                insert(role_terminal_intents).values(
                    command_id=request.execution_id,
                    execution_id=request.execution_id,
                    completion_sequence=request.completion_sequence,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
            await self._sources(connection, history, derived)
            await connection.run_sync(self._owner.verify_on, derived)
        return derived, None

    async def submit(self, value: RoleTerminalRequest) -> TerminalCommandOutcome:
        """Reserve/finish or reconcile the exact owned completion; never invokes inference."""
        request = self._request(value)
        derived, existing = await self._stage(request)
        self._producer._check_installation()
        if existing is not None:
            return existing
        result = await self._commands._finish(derived)
        self._producer._check_installation()
        return result

    async def outcome(self, value: RoleTerminalRequest) -> TerminalCommandOutcome | None:
        """Historical receipt inspection, not fresh active-State/source approval."""
        request = self._request(value)
        async with read_transaction(self._producer._sources.engine) as connection:
            history = await self._history(connection, request, lock=False)
            row = await self._row(connection, request)
            if row is None:
                return None
            _intent(row, request)
            derived = source_request(history)
            await connection.run_sync(self._owner.verify_on, derived)
            result = await self._commands._outcome(connection, request.execution_id)
        self._producer._check_installation()
        return result
