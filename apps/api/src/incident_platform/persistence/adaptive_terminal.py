"""Exact adaptive completion selector to the existing terminal CAS owner; no assessment replay."""

from collections.abc import Callable
from typing import Literal, cast

from sqlalchemy import select
from sqlalchemy.engine import Connection

from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import NonNegativeInt
from incident_platform.persistence.adaptive_acceptance import check_retained_tail, source_request
from incident_platform.persistence.adaptive_records import (
    AdaptiveEvent,
    AdaptiveExecution,
    AdaptiveHistory,
    RouteAdmitted,
    replay_adaptive,
)
from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import source_document
from incident_platform.persistence.role_execution_journal import _stored
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.schema import (
    role_episode_events,
    role_episode_executions,
    state_versions,
    terminal_commands,
    terminal_preparations,
)
from incident_platform.persistence.store import _scope, _state
from incident_platform.persistence.terminal_commands import TerminalCommandStore, _document, _wire
from incident_platform.persistence.terminal_records import (
    TerminalCommandOutcome,
    TerminalCommandPreparation,
    TerminalCommandRequest,
)
from incident_platform.persistence.terminal_sources import load_terminal_sources
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateHashRef
from incident_platform.state.terminal import TerminalRecord


class AdaptiveTerminalRequest(TerminalRecord):
    schema_id: Literal["adaptive_terminal_request"]
    schema_version: Literal["1.0.0"]
    owner_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


def select_completion(history: AdaptiveHistory, request: AdaptiveTerminalRequest) -> None:
    last = history.events[-1].observation if history.events else None
    if (request.owner_id != history.execution.owner_id or request.execution_id != history.execution.execution_id
        or request.completion_sequence != len(history.events) - 1 or request.completion_hash != history.last_hash
        or not isinstance(last, RouteAdmitted) or last.action != "a6" or last.disposition != "terminal_candidate"
        or history.completion is None or history.completion.completed.decision is None or history.verification is None):
        raise PersistenceError("ADAPTIVE_TERMINAL_SELECTOR", "actual original a6 and accepted completion required")


class _Owner:
    def __init__(self, store: AdaptiveAdmissionStore) -> None:
        self.store = store

    def verify_on(self, connection: Connection, request: TerminalCommandRequest) -> None:
        store = self.store
        store.check()
        if connection.engine is not store.sources.engine.sync_engine or not connection.in_transaction() or request.intent.kind != "output3":
            raise PersistenceError("ADAPTIVE_TERMINAL_OWNER", "actual original transaction/execution required")
        execution_id = request.intent.execution.execution_id
        row = connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == execution_id)).mappings().one_or_none()
        if row is None:
            raise PersistenceError("ADAPTIVE_TERMINAL_OWNER", "owned execution missing")
        header = _stored(row, AdaptiveExecution)
        if (header.owner_id != store.owner_id or exact_bytes(header.profile) != store._profile_bytes
            or (header.execution_id, header.initial_basis.run_id, header.initial_basis.incident_id, header.initial_basis.state_version) !=
               (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])):
            raise PersistenceError("ADAPTIVE_TERMINAL_OWNER", "actual original owner/profile differs")
        rows = connection.execute(select(role_episode_events).where(role_episode_events.c.execution_id == execution_id).order_by(role_episode_events.c.sequence)).mappings().all()
        events = tuple(_stored(row, AdaptiveEvent) for row in rows)
        if any((event.execution_id, event.sequence) != (row["execution_id"], row["sequence"]) for event, row in zip(events, rows, strict=True)):
            raise PersistenceError("ADAPTIVE_TERMINAL_OWNER", "indexed event differs")
        history = replay_adaptive(header, events)
        select_completion(history, AdaptiveTerminalRequest(schema_id="adaptive_terminal_request", schema_version="1.0.0",
            owner_id=header.owner_id, execution_id=execution_id, completion_sequence=len(events) - 1, completion_hash=history.last_hash))
        if _wire(source_request(history)) != _wire(request):
            raise PersistenceError("ADAPTIVE_TERMINAL_OWNER", "request differs from actual completed producer")
        row = connection.execute(select(state_versions).where(_scope(state_versions, history.basis.run_id, history.basis.incident_id),
            state_versions.c.state_version == history.basis.state_version)).mappings().one()
        check_retained_tail(history, _state(row))
        store.check()


class AdaptiveTerminalStore:
    def __init__(self, store: AdaptiveAdmissionStore, *, clock: Callable[[], str]) -> None:
        self.store = store
        self.owner = _Owner(store)
        self.commands = TerminalCommandStore(store.sources, service_id=store.owner_id, clock=clock, execution_owner=self.owner)

    def _request(self, request: AdaptiveTerminalRequest) -> AdaptiveTerminalRequest:
        self.store.check()
        selected = AdaptiveTerminalRequest.model_validate(source_document(request))
        if selected.owner_id != self.store.owner_id:
            raise PersistenceError("ADAPTIVE_TERMINAL_OWNER", "selector belongs to another owner")
        return selected

    def _preparation(self, history: AdaptiveHistory, request: TerminalCommandRequest, created: str) -> TerminalCommandPreparation:
        assert history.completion is not None and history.verification is not None
        completed = history.completion.completed
        return self.commands._observed_preparation(request, created, completed.assessment, completed.acceptance,
            completed.decision, history.verification.entry.source_material.encode())

    async def submit(self, request: AdaptiveTerminalRequest) -> TerminalCommandOutcome:
        selected = self._request(request)
        async with write_transaction(self.store.sources.engine) as connection:
            history = await self.store._load(connection, selected.execution_id, lock=True)
            select_completion(history, selected)
            derived = source_request(history)
            assert history.verification is not None
            material = history.verification.entry.source_material.encode()
            prior = (await connection.execute(select(terminal_commands).where(terminal_commands.c.command_id == derived.command_id))).mappings().one_or_none()
            if prior is not None:
                owned = await self.commands._owned_request(connection, derived)
                row = (await connection.execute(select(terminal_preparations).where(terminal_preparations.c.command_id == derived.command_id))).mappings().one_or_none()
                expected = self._preparation(history, derived, cast(str, owned["created_at"]))
                if row is None or _wire(_document(row, TerminalCommandPreparation)) != _wire(expected):
                    raise PersistenceError("ADAPTIVE_TERMINAL_PREPARATION", "original preparation differs")
                await connection.run_sync(self.owner.verify_on, derived)
                outcome = await self.commands._outcome(connection, derived.command_id)
            else:
                await self.store.active(connection, history.basis)
                _, created = await self.commands._reserve_on(connection, derived)
                loaded = await load_terminal_sources(self.store.sources, connection, derived)
                if loaded.material(derived) != material:
                    raise PersistenceError("ADAPTIVE_SOURCE_DRIFT", "source changed before terminal admission")
                await self.commands._retain_preparation_on(connection, derived, self._preparation(history, derived, created))
                loaded = await load_terminal_sources(self.store.sources, connection, derived)
                if loaded.material(derived) != material:
                    raise PersistenceError("ADAPTIVE_SOURCE_DRIFT", "source changed before preparation publication")
                await connection.run_sync(self.owner.verify_on, derived)
                outcome = None
            self.store.check()
        if outcome is not None:
            return outcome
        result = await self.commands._finish(derived)
        self.store.check()
        return result

    async def outcome(self, request: AdaptiveTerminalRequest) -> TerminalCommandOutcome | None:
        selected = self._request(request)
        async with read_transaction(self.store.sources.engine) as connection:
            history = await self.store._load(connection, selected.execution_id, lock=False)
            select_completion(history, selected)
            derived = source_request(history)
            await connection.run_sync(self.owner.verify_on, derived)
            return await self.commands._outcome(connection, derived.command_id)
