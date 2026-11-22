"""Lookup-only mutable-role completion admission to the existing terminal CAS owner."""

from collections.abc import Callable
from typing import ClassVar, Literal, cast

from sqlalchemy import select
from sqlalchemy.engine import Connection

from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import NonNegativeInt
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.five_role_producer import (
    OwnedFiveRoleProducer,
    common_source_request,
)
from incident_platform.persistence.records import source_document
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.schema import terminal_commands, terminal_preparations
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


class FiveRoleTerminalRequest(TerminalRecord):
    schema_id: Literal["role_terminal_request"]
    schema_version: Literal["2.0.0"]
    capability: Literal["owned-mutable-five-role-terminal-commit-r1"]
    owner_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


class NeutralRoleTerminalRequest(TerminalRecord):
    schema_id: Literal["role_terminal_request"]
    schema_version: Literal["3.0.0"]
    capability: Literal["owned-neutral-five-role-terminal-commit-r1"]
    owner_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


def select_completion(history: ToolEpisodeHistory, request: FiveRoleTerminalRequest | NeutralRoleTerminalRequest) -> None:
    if (history.execution.owner_id != request.owner_id
        or history.execution.execution_id != request.execution_id
        or history.acceptance is None or history.completion is None
        or request.completion_sequence != len(history.events) - 1
        or request.completion_hash != history.last_hash
        or exact_bytes(history.events[-1].observation) != exact_bytes(history.completion)):
        raise PersistenceError("OWNED_COMMON_COMPLETION", "exact original owned completion required")


class _CompletionOwner:
    def __init__(self, producer: OwnedFiveRoleProducer) -> None:
        self.producer = producer

    def verify_on(self, connection: Connection, request: TerminalCommandRequest) -> None:
        self.producer._check()
        if request.intent.kind != "output3":
            raise PersistenceError("OWNED_COMMON_TERMINAL_KIND", "native output3 completion required")
        history = self.producer._store.load_on(connection, request.intent.execution.execution_id)
        if history.completion is None or _wire(common_source_request(history)) != _wire(request):
            raise PersistenceError("OWNED_COMMON_TERMINAL_OWNER", "request differs from actual completed producer")
        self.producer._check()


class FiveRoleTerminalStore:
    """No inference or imported preparations; original live ownership feeds shared CAS."""

    request_model: ClassVar[type[FiveRoleTerminalRequest] | type[NeutralRoleTerminalRequest]] = FiveRoleTerminalRequest
    profile_version: ClassVar[str] = "3.0.0"

    def __init__(self, producer: OwnedFiveRoleProducer, *, clock: Callable[[], str]) -> None:
        producer._check()
        if producer._store.profile.schema_version != self.profile_version:
            raise PersistenceError("OWNED_COMMON_TERMINAL_CAPABILITY", "terminal selector differs from installed role capability")
        self._producer = producer
        self._owner = _CompletionOwner(producer)
        self._commands = TerminalCommandStore(producer._store.sources,
            service_id=producer._store.owner_id, clock=clock, execution_owner=self._owner)

    def _request(self, value: FiveRoleTerminalRequest | NeutralRoleTerminalRequest) -> FiveRoleTerminalRequest | NeutralRoleTerminalRequest:
        self._producer._check()
        request = self.request_model.model_validate(source_document(value))
        if request.owner_id != self._producer._store.owner_id:
            raise PersistenceError("OWNED_COMMON_TERMINAL_OWNER", "selector names another installed owner")
        return request

    def _preparation(self, history: ToolEpisodeHistory, request: TerminalCommandRequest,
                     created: str) -> TerminalCommandPreparation:
        entry, completed = history.acceptance, history.completion
        assert entry is not None and completed is not None
        return self._commands._observed_preparation(request, created,
            completed.assessment, completed.acceptance, completed.decision, entry.source_material.encode())

    async def submit(self, value: FiveRoleTerminalRequest | NeutralRoleTerminalRequest) -> TerminalCommandOutcome:
        request = self._request(value)
        store = self._producer._store
        async with write_transaction(store.sources.engine) as connection:
            history = await store.load_owned(connection, request.execution_id, lock=True)
            select_completion(history, request)
            derived = common_source_request(history)
            assert history.acceptance is not None
            prior = (await connection.execute(select(terminal_commands).where(
                terminal_commands.c.command_id == derived.command_id))).mappings().one_or_none()
            if prior is not None:
                owned = await self._commands._owned_request(connection, derived)
                stored = (await connection.execute(select(terminal_preparations).where(
                    terminal_preparations.c.command_id == derived.command_id))).mappings().one_or_none()
                expected = self._preparation(history, derived, cast(str, owned["created_at"]))
                if stored is None or _wire(_document(stored, TerminalCommandPreparation)) != _wire(expected):
                    raise PersistenceError("OWNED_COMMON_TERMINAL_PREPARATION", "original owned preparation differs")
                await connection.run_sync(self._owner.verify_on, derived)
                existing = await self._commands._outcome(connection, derived.command_id)
            else:
                # Historical ownership alone does not admit a new active command.
                # Holding the owned header serializes competing same-execution admissions.
                await store._verify_receipts(connection, history)
                await store.active(connection, history.basis)
                _, created = await self._commands._reserve_on(connection, derived)
                loaded = await load_terminal_sources(store.sources, connection, derived)
                if loaded.material(derived) != history.acceptance.source_material.encode():
                    raise PersistenceError("TERMINAL_SOURCE_DRIFT", "original source material is no longer current")
                await self._commands._retain_preparation_on(connection, derived,
                    self._preparation(history, derived, created))
                loaded = await load_terminal_sources(store.sources, connection, derived)
                if loaded.material(derived) != history.acceptance.source_material.encode():
                    raise PersistenceError("TERMINAL_SOURCE_DRIFT", "sources changed before owned preparation publication")
                await connection.run_sync(self._owner.verify_on, derived)
                existing = None
            self._producer._check()
        if existing is not None:
            return existing
        result = await self._commands._finish(derived)
        self._producer._check()
        return result

    async def outcome(self, value: FiveRoleTerminalRequest | NeutralRoleTerminalRequest) -> TerminalCommandOutcome | None:
        """Original historical ownership/receipt, never fresh approval at terminal n+1."""
        request = self._request(value)
        async with read_transaction(self._producer._store.sources.engine) as connection:
            history = await self._producer._store.load_owned(connection, request.execution_id, lock=False)
            select_completion(history, request)
            derived = common_source_request(history)
            await connection.run_sync(self._owner.verify_on, derived)
            result = await self._commands._outcome(connection, derived.command_id)
        self._producer._check()
        return result


class NeutralRoleTerminalStore(FiveRoleTerminalStore):
    """Exact neutral-completion selector over the same original terminal CAS owner."""

    request_model = NeutralRoleTerminalRequest
    profile_version = "4.0.0"
