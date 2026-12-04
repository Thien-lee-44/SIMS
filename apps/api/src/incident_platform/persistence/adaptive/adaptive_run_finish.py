"""Select the saved adaptive completion for the service that checks and updates state."""

from collections.abc import Callable
from typing import cast

from sqlalchemy import select
from sqlalchemy.engine import Connection

from incident_platform.agents.route_choices import ROUTE_CONSIDER_FINISH
from incident_platform.common.json_bytes import write_model_json
from incident_platform.output.model import OutputKind
from incident_platform.persistence.adaptive.adaptive_run_acceptance import (
    check_saved_verification,
    source_request,
)
from incident_platform.persistence.adaptive.adaptive_run_records import (
    ROUTE_FINISH_CANDIDATE,
    AdaptiveEvent,
    AdaptiveExecution,
    AdaptiveHistory,
    RouteAdmitted,
    replay_adaptive,
)
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    ADAPTIVE_FINISH_REQUEST_KIND,
    AdaptiveFinishRequest,
)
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
from incident_platform.persistence.errors import (
    ADAPTIVE_SOURCE_DRIFT,
    ADAPTIVE_WORKFLOW_INSTALLATION,
    PersistenceError,
)
from incident_platform.persistence.records import source_document
from incident_platform.persistence.roles.role_history_store import _stored
from incident_platform.persistence.schema import (
    decision_commands,
    decision_preparations,
    role_episode_events,
    role_episode_executions,
    state_versions,
)
from incident_platform.persistence.state_rows import incident_scope, state_from_row
from incident_platform.persistence.transaction import read_transaction, write_transaction


def select_completion(history: AdaptiveHistory, request: AdaptiveFinishRequest) -> None:
    last = history.events[-1].observation if history.events else None
    if (request.service_id != history.execution.service_id or request.execution_id != history.execution.execution_id
        or request.completion_sequence != len(history.events) - 1 or request.completion_hash != history.last_hash
        or not isinstance(last, RouteAdmitted) or last.action != ROUTE_CONSIDER_FINISH or last.disposition != ROUTE_FINISH_CANDIDATE
        or history.completion is None or history.completion.completed.decision is None or history.verification is None):
        raise PersistenceError("ADAPTIVE_DECISION_SELECTOR", "Use the saved decision and its completed review.")


class _AdaptiveRunCheck:
    def __init__(self, store: AdaptiveAdmissionStore) -> None:
        self.store = store

    def verify_on(self, connection: Connection, request: DecisionCommandRequest) -> None:
        store = self.store
        store.check()
        intent = request.intent
        if (
            connection.engine is not store.sources.engine.sync_engine
            or not connection.in_transaction()
            or not isinstance(intent, SharedReviewIntent)
            or intent.kind != OutputKind.WITH_CONTEXT
        ):
            raise PersistenceError("ADAPTIVE_COMPLETION_MISMATCH", "actual original transaction/execution required")
        execution_id = intent.execution.execution_id
        row = connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == execution_id)).mappings().one_or_none()
        if row is None:
            raise PersistenceError("ADAPTIVE_COMPLETION_MISMATCH", "The original run record is missing.")
        header = _stored(row, AdaptiveExecution)
        if (header.service_id != store.service_id or write_model_json(header.profile) != store._profile_bytes
            or (header.execution_id, header.initial_basis.run_id, header.initial_basis.incident_id, header.initial_basis.state_version) !=
               (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])):
            raise PersistenceError("ADAPTIVE_COMPLETION_MISMATCH", "The installed run or profile differs from the original.")
        rows = connection.execute(select(role_episode_events).where(role_episode_events.c.execution_id == execution_id).order_by(role_episode_events.c.sequence)).mappings().all()
        events = tuple(_stored(row, AdaptiveEvent) for row in rows)
        if any((event.execution_id, event.sequence) != (row["execution_id"], row["sequence"]) for event, row in zip(events, rows, strict=True)):
            raise PersistenceError("ADAPTIVE_COMPLETION_MISMATCH", "indexed event differs")
        history = replay_adaptive(header, events)
        select_completion(history, AdaptiveFinishRequest(schema_id=ADAPTIVE_FINISH_REQUEST_KIND,
            service_id=header.service_id, execution_id=execution_id, completion_sequence=len(events) - 1, completion_hash=history.last_hash))
        if _wire(source_request(history)) != _wire(request):
            raise PersistenceError("ADAPTIVE_COMPLETION_MISMATCH", "request differs from actual completed producer")
        row = connection.execute(select(state_versions).where(incident_scope(state_versions, history.basis.run_id, history.basis.incident_id),
            state_versions.c.state_version == history.basis.state_version)).mappings().one()
        check_saved_verification(history, state_from_row(row))
        store.check()


class AdaptiveFinishStore:
    def __init__(self, store: AdaptiveAdmissionStore, *, clock: Callable[[], str]) -> None:
        self.store = store
        self.completion_check = _AdaptiveRunCheck(store)
        self.commands = DecisionCommandStore(store.sources, service_id=store.service_id, clock=clock, completion_check=self.completion_check)
        self._installed = (store, clock, self.completion_check, self.commands)

    def check_installation(self) -> None:
        store, clock, completion_check, commands = self._installed
        if (
            self.store is not store
            or self.completion_check is not completion_check
            or self.commands is not commands
            or not self.commands.uses_installation(
                sources=store.sources, clock=clock, completion_check=completion_check
            )
        ):
            raise PersistenceError(
                ADAPTIVE_WORKFLOW_INSTALLATION,
                "The adaptive workflow installation changed before checking the decision.",
            )

    def _request(self, request: AdaptiveFinishRequest) -> AdaptiveFinishRequest:
        self.store.check()
        selected = AdaptiveFinishRequest.model_validate(source_document(request))
        if selected.service_id != self.store.service_id:
            raise PersistenceError("ADAPTIVE_COMPLETION_MISMATCH", "The request names a different service.")
        return selected

    def _preparation(self, history: AdaptiveHistory, request: DecisionCommandRequest, created: str) -> DecisionCommandPreparation:
        assert history.completion is not None and history.verification is not None
        completed = history.completion.completed
        return self.commands._observed_preparation(request, created, completed.assessment, completed.acceptance,
            completed.decision, history.verification.entry.source_material.encode())

    async def submit(self, request: AdaptiveFinishRequest) -> DecisionCommandOutcome:
        selected = self._request(request)
        async with write_transaction(self.store.sources.engine) as connection:
            history = await self.store._load(connection, selected.execution_id, lock=True)
            select_completion(history, selected)
            decision_request = source_request(history)
            assert history.verification is not None
            material = history.verification.entry.source_material.encode()
            prior = (await connection.execute(select(decision_commands).where(decision_commands.c.command_id == decision_request.command_id))).mappings().one_or_none()
            if prior is not None:
                saved_request = await self.commands._load_reserved_request(connection, decision_request)
                row = (await connection.execute(select(decision_preparations).where(decision_preparations.c.command_id == decision_request.command_id))).mappings().one_or_none()
                expected = self._preparation(history, decision_request, cast(str, saved_request["created_at"]))
                if row is None or _wire(_document(row, DecisionCommandPreparation)) != _wire(expected):
                    raise PersistenceError("ADAPTIVE_DECISION_PREPARATION", "original preparation differs")
                await connection.run_sync(self.completion_check.verify_on, decision_request)
                outcome = await self.commands._outcome(connection, decision_request.command_id)
            else:
                await self.store.active(connection, history.basis)
                _, created = await self.commands._reserve_on(connection, decision_request)
                loaded = await load_decision_sources(self.store.sources, connection, decision_request)
                if loaded.material(decision_request) != material:
                    raise PersistenceError(ADAPTIVE_SOURCE_DRIFT, "source changed before final admission")
                await self.commands._save_preparation_on(connection, decision_request, self._preparation(history, decision_request, created))
                loaded = await load_decision_sources(self.store.sources, connection, decision_request)
                if loaded.material(decision_request) != material:
                    raise PersistenceError(ADAPTIVE_SOURCE_DRIFT, "source changed before preparation publication")
                await connection.run_sync(self.completion_check.verify_on, decision_request)
                outcome = None
            self.store.check()
        if outcome is not None:
            return outcome
        result = await self.commands._finish(decision_request)
        self.store.check()
        return result

    async def outcome(self, request: AdaptiveFinishRequest) -> DecisionCommandOutcome | None:
        selected = self._request(request)
        async with read_transaction(self.store.sources.engine) as connection:
            history = await self.store._load(connection, selected.execution_id, lock=False)
            select_completion(history, selected)
            decision_request = source_request(history)
            await connection.run_sync(self.completion_check.verify_on, decision_request)
            return await self.commands._outcome(connection, decision_request.command_id)
