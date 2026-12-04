"""Find the saved role result and pass it to the final decision store."""

from collections.abc import Callable
from typing import ClassVar, Literal, Protocol, cast

from sqlalchemy import select
from sqlalchemy.engine import Connection

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.model import OutputKind
from incident_platform.persistence.decisions.final_decision_commands import (
    DecisionCommandStore,
    _document,
    _wire,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DecisionCommandOutcome,
    DecisionCommandPreparation,
    DecisionCommandRequest,
    SharedReviewIntent,
)
from incident_platform.persistence.decisions.final_decision_sources import load_decision_sources
from incident_platform.persistence.errors import DECISION_SOURCE_DRIFT, PersistenceError
from incident_platform.persistence.records import source_document
from incident_platform.persistence.roles.five_role_producer import common_source_request
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.roles.role_tool_store import RoleToolStore
from incident_platform.persistence.schema import decision_commands, decision_preparations
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateHashRef
from incident_platform.state.final_state import DecisionRecord


class FixedRoleFinishRequest(DecisionRecord):
    schema_id: Literal[RoleRecordKind.FIXED_FINISH_REQUEST]
    service_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


class SeparateVerifierFinishRequest(DecisionRecord):
    schema_id: Literal[RoleRecordKind.SEPARATE_VERIFIER_FINISH_REQUEST]
    service_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


def select_completion(history: ToolEpisodeHistory, request: FixedRoleFinishRequest | SeparateVerifierFinishRequest) -> None:
    if (history.execution.service_id != request.service_id
        or history.execution.execution_id != request.execution_id
        or history.acceptance is None or history.completion is None
        or request.completion_sequence != len(history.events) - 1
        or request.completion_hash != history.last_hash
        or write_model_json(history.events[-1].observation) != write_model_json(history.completion)):
        raise PersistenceError("SAVED_ROLE_COMPLETION_REQUIRED", "Use the original saved role completion.")


class RoleHistoryReader(Protocol):
    @property
    def _store(self) -> RoleToolStore: ...
    def _check(self) -> None: ...


class _FixedRunCheck:
    def __init__(self, producer: RoleHistoryReader) -> None:
        self.producer = producer

    def verify_on(self, connection: Connection, request: DecisionCommandRequest) -> None:
        self.producer._check()
        intent = request.intent
        if not isinstance(intent, SharedReviewIntent) or intent.kind != OutputKind.WITH_CONTEXT:
            raise PersistenceError("ROLE_OUTPUT_COMPLETION_REQUIRED", "Use the saved output with its source context.")
        history = self.producer._store.load_on(connection, intent.execution.execution_id)
        if history.completion is None or _wire(common_source_request(history)) != _wire(request):
            raise PersistenceError("FIXED_ROLE_COMPLETION_MISMATCH", "request differs from actual completed producer")
        self.producer._check()


class FiveRoleFinishStore:
    """Use the result from this run to prepare a decision and check the state revision."""

    request_model: ClassVar[type[FixedRoleFinishRequest] | type[SeparateVerifierFinishRequest]] = FixedRoleFinishRequest
    profile_kind: ClassVar[RoleRecordKind] = RoleRecordKind.FIXED_PROFILE

    def __init__(self, producer: RoleHistoryReader, *, clock: Callable[[], str]) -> None:
        producer._check()
        if producer._store.profile.schema_id != self.profile_kind:
            raise PersistenceError("ROLE_COMPLETION_PERMISSIONS_MISMATCH", "final selector differs from installed role capability")
        self._producer = producer
        self._completion_check = _FixedRunCheck(producer)
        self._commands = DecisionCommandStore(producer._store.sources,
            service_id=producer._store.service_id, clock=clock, completion_check=self._completion_check)

    def _request(self, value: FixedRoleFinishRequest | SeparateVerifierFinishRequest) -> FixedRoleFinishRequest | SeparateVerifierFinishRequest:
        self._producer._check()
        request = self.request_model.model_validate(source_document(value))
        if request.service_id != self._producer._store.service_id:
            raise PersistenceError("FIXED_ROLE_COMPLETION_MISMATCH", "The request names a different completion service.")
        return request

    def _preparation(self, history: ToolEpisodeHistory, request: DecisionCommandRequest,
                     created: str) -> DecisionCommandPreparation:
        entry, completed = history.acceptance, history.completion
        assert entry is not None and completed is not None
        return self._commands._observed_preparation(request, created,
            completed.assessment, completed.acceptance, completed.decision, entry.source_material.encode())

    async def submit(self, value: FixedRoleFinishRequest | SeparateVerifierFinishRequest) -> DecisionCommandOutcome:
        request = self._request(value)
        store = self._producer._store
        async with write_transaction(store.sources.engine) as connection:
            history = await store.read_saved_role_run(connection, request.execution_id, lock=True)
            select_completion(history, request)
            decision_request = common_source_request(history)
            assert history.acceptance is not None
            prior = (await connection.execute(select(decision_commands).where(
                decision_commands.c.command_id == decision_request.command_id))).mappings().one_or_none()
            if prior is not None:
                saved_request = await self._commands._load_reserved_request(connection, decision_request)
                stored = (await connection.execute(select(decision_preparations).where(
                    decision_preparations.c.command_id == decision_request.command_id))).mappings().one_or_none()
                expected = self._preparation(history, decision_request, cast(str, saved_request["created_at"]))
                if stored is None or _wire(_document(stored, DecisionCommandPreparation)) != _wire(expected):
                    raise PersistenceError("SAVED_ROLE_PREPARATION_MISMATCH", "The preparation differs from the original saved record.")
                await connection.run_sync(self._completion_check.verify_on, decision_request)
                existing = await self._commands._outcome(connection, decision_request.command_id)
            else:
                # Check current permission before applying a new command.
                # Lock the run row so only one caller can enter at a time.
                await store._verify_receipts(connection, history)
                await store.active(connection, history.basis)
                _, created = await self._commands._reserve_on(connection, decision_request)
                loaded = await load_decision_sources(store.sources, connection, decision_request)
                if loaded.material(decision_request) != history.acceptance.source_material.encode():
                    raise PersistenceError(DECISION_SOURCE_DRIFT, "original source material is no longer current")
                await self._commands._save_preparation_on(connection, decision_request,
                    self._preparation(history, decision_request, created))
                loaded = await load_decision_sources(store.sources, connection, decision_request)
                if loaded.material(decision_request) != history.acceptance.source_material.encode():
                    raise PersistenceError(DECISION_SOURCE_DRIFT, "The sources changed before the prepared result was saved.")
                await connection.run_sync(self._completion_check.verify_on, decision_request)
                existing = None
            self._producer._check()
        if existing is not None:
            return existing
        result = await self._commands._finish(decision_request)
        self._producer._check()
        return result

    async def outcome(self, value: FixedRoleFinishRequest | SeparateVerifierFinishRequest) -> DecisionCommandOutcome | None:
        """Return the original approval record for the completed state."""
        request = self._request(value)
        async with read_transaction(self._producer._store.sources.engine) as connection:
            history = await self._producer._store.read_saved_role_run(connection, request.execution_id, lock=False)
            select_completion(history, request)
            decision_request = common_source_request(history)
            await connection.run_sync(self._completion_check.verify_on, decision_request)
            result = await self._commands._outcome(connection, decision_request.command_id)
        self._producer._check()
        return result


class NeutralRoleFinishStore(FiveRoleFinishStore):
    """Select the original completion that saved no assessed outcome."""

    request_model = SeparateVerifierFinishRequest
    profile_kind = RoleRecordKind.SEPARATE_VERIFIER_PROFILE
