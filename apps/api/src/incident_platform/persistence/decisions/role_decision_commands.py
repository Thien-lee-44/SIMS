"""Save the final decision from a role result that has already been checked."""

from collections.abc import Callable
from typing import cast

from sqlalchemy import insert, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.content_hash import hash_bytes
from incident_platform.persistence.decisions.final_decision_commands import (
    DecisionCommandStore,
    _document,
    _wire,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DecisionCommandOutcome,
    DecisionCommandPreparation,
    DecisionCommandRequest,
)
from incident_platform.persistence.decisions.final_decision_sources import load_decision_sources
from incident_platform.persistence.decisions.role_decision_records import (
    StateRoleFinishRequest,
    selected_completion,
    source_request,
)
from incident_platform.persistence.errors import (
    DECISION_EXECUTION_MISMATCH,
    DECISION_SOURCE_DRIFT,
    PersistenceError,
)
from incident_platform.persistence.records import source_document
from incident_platform.persistence.roles.role_calls import RoleCallRunner
from incident_platform.persistence.roles.role_execution_history import RoleExecutionHistory
from incident_platform.persistence.schema import (
    decision_commands,
    decision_preparations,
    role_completion_intents,
)
from incident_platform.persistence.transaction import read_transaction, write_transaction


def _intent(row: RowMapping, request: StateRoleFinishRequest) -> None:
    recorded = _document(row, StateRoleFinishRequest)
    if _wire(recorded) != _wire(request) or (
        row["command_id"],
        row["execution_id"],
        row["completion_sequence"],
    ) != (request.execution_id, request.execution_id, request.completion_sequence):
        raise PersistenceError(
            "ROLE_DECISION_INTENT_MISMATCH", "The requested decision differs from the saved completed role result."
        )


class _SavedCompletionCheck:
    """Read the saved role history in the same transaction."""

    def __init__(self, producer: RoleCallRunner) -> None:
        self.producer = producer

    def verify_on(self, connection: Connection, request: DecisionCommandRequest) -> None:
        self.producer._check_installation()
        history = self.producer._history_store.load_on(connection, request.command_id)
        row = (
            connection.execute(
                select(role_completion_intents).where(
                    role_completion_intents.c.command_id == request.command_id
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise PersistenceError("ROLE_DECISION_INTENT_MISSING", "The saved request to finish this role is required.")
        selected = _document(row, StateRoleFinishRequest)
        _intent(row, selected)
        selected_completion(history, selected)
        if _wire(source_request(history)) != _wire(request):
            raise PersistenceError(
                DECISION_EXECUTION_MISMATCH, "The request does not match the original saved role completion."
            )
        self.producer._check_installation()


class RoleDecisionCommandStore:
    """A separate installed capability; no public request1 or preparation importer."""

    def __init__(self, producer: RoleCallRunner, *, clock: Callable[[], str]) -> None:
        producer._check_installation()
        self._producer = producer
        self._completion_check = _SavedCompletionCheck(producer)
        self._commands = DecisionCommandStore(
            producer._sources,
            service_id=producer._history_store.service_id,
            clock=clock,
            completion_check=self._completion_check,
        )

    def _request(self, value: StateRoleFinishRequest) -> StateRoleFinishRequest:
        self._producer._check_installation()
        request = StateRoleFinishRequest.model_validate(source_document(value))
        if request.service_id != self._producer._history_store.service_id:
            raise PersistenceError(
                "ROLE_DECISION_SERVICE_MISMATCH", "The request names a different decision service."
            )
        return request

    async def _history(
        self, connection: AsyncConnection, request: StateRoleFinishRequest, *, lock: bool
    ) -> RoleExecutionHistory:
        history = await self._producer._history_store._load(connection, request.execution_id, lock=lock)
        selected_completion(history, request)
        self._producer._check_installation()
        return history

    async def _row(
        self, connection: AsyncConnection, request: StateRoleFinishRequest
    ) -> RowMapping | None:
        return (
            (
                await connection.execute(
                    select(role_completion_intents).where(
                        role_completion_intents.c.command_id == request.execution_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )

    def _preparation(
        self, history: RoleExecutionHistory, request: DecisionCommandRequest, created: str
    ) -> DecisionCommandPreparation:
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
        request: DecisionCommandRequest,
    ) -> None:
        self._producer._check_installation()
        assert history.acceptance is not None
        loaded = await load_decision_sources(self._producer._sources, connection, request)
        if loaded.material(request) != history.acceptance.source_material.encode():
            raise PersistenceError(
                DECISION_SOURCE_DRIFT, "The sources used in the saved output check have changed."
            )
        self._producer._check_installation()

    async def _stage(
        self, request: StateRoleFinishRequest
    ) -> tuple[DecisionCommandRequest, DecisionCommandOutcome | None]:
        async with write_transaction(self._producer._sources.engine) as connection:
            history = await self._history(connection, request, lock=True)
            decision_request = source_request(history)
            row = await self._row(connection, request)
            if row is not None:
                _intent(row, request)
                reservation = await self._commands._load_reserved_request(connection, decision_request)
                stored = (
                    (
                        await connection.execute(
                            select(decision_preparations).where(
                                decision_preparations.c.command_id == request.execution_id
                            )
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                expected = self._preparation(history, decision_request, cast(str, reservation["created_at"]))
                if stored is None or _wire(_document(stored, DecisionCommandPreparation)) != _wire(
                    expected
                ):
                    raise PersistenceError(
                        "ROLE_DECISION_PREPARATION_MISMATCH",
                        "The saved preparation is missing or differs from the original.",
                    )
                await connection.run_sync(self._completion_check.verify_on, decision_request)
                return decision_request, await self._commands._outcome(connection, request.execution_id)
            collision = (
                await connection.execute(
                    select(decision_commands.c.command_id).where(
                        decision_commands.c.command_id == request.execution_id
                    )
                )
            ).first()
            if collision is not None:
                raise PersistenceError(
                    "ROLE_DECISION_COMMAND_CONFLICT", "identity already belongs to another command"
                )
            _, created = await self._commands._reserve_on(connection, decision_request)
            await self._sources(connection, history, decision_request)
            await self._commands._save_preparation_on(
                connection, decision_request, self._preparation(history, decision_request, created)
            )
            raw = _wire(request)
            await connection.execute(
                insert(role_completion_intents).values(
                    command_id=request.execution_id,
                    execution_id=request.execution_id,
                    completion_sequence=request.completion_sequence,
                    document=raw,
                    storage_sha256=hash_bytes(raw),
                )
            )
            await self._sources(connection, history, decision_request)
            await connection.run_sync(self._completion_check.verify_on, decision_request)
        return decision_request, None

    async def submit(self, value: StateRoleFinishRequest) -> DecisionCommandOutcome:
        """Save the final decision or return the matching decision already saved."""
        request = self._request(value)
        decision_request, existing = await self._stage(request)
        self._producer._check_installation()
        if existing is not None:
            return existing
        result = await self._commands._finish(decision_request)
        self._producer._check_installation()
        return result

    async def outcome(self, value: StateRoleFinishRequest) -> DecisionCommandOutcome | None:
        """Read a saved decision using its original state and sources."""
        request = self._request(value)
        async with read_transaction(self._producer._sources.engine) as connection:
            history = await self._history(connection, request, lock=False)
            row = await self._row(connection, request)
            if row is None:
                return None
            _intent(row, request)
            decision_request = source_request(history)
            await connection.run_sync(self._completion_check.verify_on, decision_request)
            result = await self._commands._outcome(connection, request.execution_id)
        self._producer._check_installation()
        return result
