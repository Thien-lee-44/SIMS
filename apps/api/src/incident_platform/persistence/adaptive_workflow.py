"""ADR0047 explicit owned B4 composition; no alternative State engine or inferred adoption."""

import json
from dataclasses import dataclass
from typing import Literal, Self

from pydantic import model_validator
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy_handoff import PolicyHandoffProfile, StopExecutionReference
from incident_platform.persistence.adaptive_records import (
    AdaptiveAdmissionProfile,
    AdaptiveHistory,
    RouteAdmitted,
)
from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore
from incident_platform.persistence.adaptive_terminal import (
    AdaptiveTerminalRequest,
    AdaptiveTerminalStore,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.policy_handoff_commands import PolicyHandoffStore
from incident_platform.persistence.policy_handoff_owner import AdaptivePolicyStopOwner
from incident_platform.persistence.policy_handoff_records import PolicyHandoffOutcome
from incident_platform.persistence.records import checked_id, storage_digest
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_journal import _stored
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.schema import role_episode_executions
from incident_platform.persistence.terminal_commands import _current
from incident_platform.persistence.terminal_records import TerminalCommandOutcome
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.model import IncidentState
from incident_platform.state.policy_terminal import policy_bytes


class WorkflowSourceBinding(FullRecord):
    sop_resolver_id: StableId
    sop_resolver_rules_version: StableId
    dt_owner: Literal["installed", "absent"]


class OwnedAdaptiveWorkflowProfile(FullRecord):
    schema_id: Literal["owned_adaptive_workflow_profile"]
    schema_version: Literal["1.0.0"]
    capability: Literal["owned-adaptive-assessed-and-policy-terminal-r1"]
    adaptive: AdaptiveAdmissionProfile
    sources: WorkflowSourceBinding
    assessed_terminal: Literal["original-output3-state2-r1"]
    policy_terminal: PolicyHandoffProfile


class OwnedAdaptiveWorkflowExecution(FullRecord):
    schema_id: Literal["owned_adaptive_workflow_execution"]
    schema_version: Literal["1.0.0"]
    execution_id: StableId
    owner_id: StableId
    adaptive_execution_id: StableId
    initial_basis: StateBinding
    trace_id: StableId
    source_receipt_ids: tuple[StableId, ...]
    profile: OwnedAdaptiveWorkflowProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _binding(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)) or self.adaptive_execution_id != adaptive_identity(self.owner_id, self.execution_id):
            raise ValueError("exact workflow profile and domain-separated adaptive identity required")
        if len(set(self.source_receipt_ids)) != len(self.source_receipt_ids):
            raise ValueError("duplicate original source selection")
        return self


def adaptive_identity(owner_id: str, workflow_id: str) -> str:
    return identity("workflow-adaptive", json.dumps([owner_id, workflow_id]), 0)


def source_binding(adaptive: AdaptiveAdmissionStore) -> WorkflowSourceBinding:
    source = adaptive.sources
    return WorkflowSourceBinding(sop_resolver_id=source._resolver.resolver_id,
        sop_resolver_rules_version=source._resolver.resolver_rules_version,
        dt_owner="absent" if source._dt is None else "installed")


@dataclass(frozen=True)
class OwnedAdaptiveWorkflowSnapshot:
    execution: OwnedAdaptiveWorkflowExecution
    history: AdaptiveHistory


@dataclass(frozen=True)
class OwnedAdaptiveWorkflowResult:
    snapshot: OwnedAdaptiveWorkflowSnapshot
    disposition: Literal["ready", "nonterminal", "failed", "cancelled", "assessed_terminal", "policy_terminal"]
    assessed: TerminalCommandOutcome | None = None
    policy: PolicyHandoffOutcome | None = None


def fallback_disposition(
    history: AdaptiveHistory,
) -> Literal["ready", "nonterminal", "failed", "cancelled"]:
    """Derive the owner result when no terminal command outcome is retained."""
    last = history.events[-1].observation if history.events else None
    if isinstance(last, RouteAdmitted) and last.action in ("a6", "a7"):
        return "nonterminal"
    if history.stopped:
        if (
            history.completion is not None
            and history.completion.completed.acceptance.outcome
            not in ("failed", "cancelled")
        ):
            return "nonterminal"
        cancelled = (
            getattr(last, "outcome", None) == "cancelled"
            or history.completion is not None
            and history.completion.completed.acceptance.outcome == "cancelled"
        )
        return "cancelled" if cancelled else "failed"
    return "ready"


class OwnedAdaptiveWorkflow:
    def __init__(self, adaptive: AdaptiveAdmissionStore, profile: OwnedAdaptiveWorkflowProfile) -> None:
        self.adaptive = adaptive
        self.profile = OwnedAdaptiveWorkflowProfile.model_validate(source_snapshot(profile))
        self._profile_bytes = exact_bytes(self.profile)
        self.assessed = AdaptiveTerminalStore(adaptive, clock=adaptive.clock)
        self.policy = PolicyHandoffStore(AdaptivePolicyStopOwner(adaptive, self.profile.policy_terminal), clock=adaptive.clock)
        self._installed = self._resources()
        self.check()

    def _resources(self) -> tuple[object, ...]:
        adaptive = self.adaptive
        dt = adaptive.sources._dt
        commands = self.assessed.commands
        return (adaptive, adaptive.sources, adaptive.sources.engine, adaptive.clock,
            self.assessed, self.assessed.owner, commands, commands._clock, commands._execution_owner,
            commands._sources, commands._engine, self.policy, self.policy._owner, self.policy._engine,
            self.policy._clock, dt, *( () if dt is None else (dt.context_owner, dt.policy, dt.clock, dt.new_context_id)))

    def check(self) -> None:
        adaptive = self.adaptive
        adaptive.check()
        actual = self._resources()
        if (len(actual) != len(self._installed) or any(a is not b for a, b in zip(actual, self._installed, strict=True))
            or exact_bytes(self.profile) != self._profile_bytes
            or exact_bytes(self.profile.adaptive) != adaptive._profile_bytes
            or source_binding(adaptive) != self.profile.sources
            or self.assessed.store is not adaptive or self.policy._owner.adaptive is not adaptive
            or policy_bytes(self.policy._owner.profile) != policy_bytes(self.profile.policy_terminal)):
            raise PersistenceError("ADAPTIVE_WORKFLOW_INSTALLATION", "original explicit workflow installation required")
        self.policy._owner.check()

    async def _load(self, connection: AsyncConnection, workflow_id: str) -> OwnedAdaptiveWorkflowSnapshot:
        self.check()
        row = (await connection.execute(select(role_episode_executions).where(
            role_episode_executions.c.execution_id == checked_id(workflow_id)))).mappings().one_or_none()
        if row is None:
            raise PersistenceError("ADAPTIVE_WORKFLOW_MISSING", "original owned workflow required")
        header = _stored(row, OwnedAdaptiveWorkflowExecution)
        if (header.owner_id != self.adaptive.owner_id or exact_bytes(header.profile) != self._profile_bytes
            or (header.execution_id, header.initial_basis.run_id, header.initial_basis.incident_id, header.initial_basis.state_version)
            != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])):
            raise PersistenceError("ADAPTIVE_WORKFLOW_BINDING", "original indexed workflow/profile differs")
        history = await self.adaptive._load(connection, header.adaptive_execution_id, lock=False)
        if (history.execution.initial_basis != header.initial_basis or history.execution.owner_id != header.owner_id
            or history.execution.trace_id != header.trace_id or history.execution.initial_receipt_ids != header.source_receipt_ids
            or self.adaptive.verifier_trace.context_ids != (header.initial_basis.run_id, header.trace_id, header.initial_basis.incident_id)
            or exact_bytes(history.execution.profile) != exact_bytes(header.profile.adaptive)):
            raise PersistenceError("ADAPTIVE_WORKFLOW_BINDING", "actual original adaptive execution differs")
        self.check()
        return OwnedAdaptiveWorkflowSnapshot(header, history)

    async def create(self, workflow_id: str, run_id: str, incident_id: str, trace_id: str,
                     source_receipt_ids: tuple[str, ...] = ()) -> OwnedAdaptiveWorkflowSnapshot:
        self.check()
        workflow_id, run_id, incident_id, trace_id = map(checked_id, (workflow_id, run_id, incident_id, trace_id))
        ids = tuple(checked_id(value) for value in source_receipt_ids)
        async with write_transaction(self.adaptive.sources.engine) as connection:
            row = (await connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == workflow_id))).mappings().one_or_none()
            if row is None:
                state = await _current(connection, run_id, incident_id, lock=True)
                if not isinstance(state, IncidentState):
                    raise PersistenceError("ADAPTIVE_WORKFLOW_STALE", "fresh active State required")
                # Another creator may have committed while this transaction waited on the head.
                row = (await connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == workflow_id))).mappings().one_or_none()
            if row is not None:
                existing = await self._load(connection, workflow_id)
                if (existing.execution.initial_basis.run_id, existing.execution.initial_basis.incident_id,
                    existing.execution.trace_id, existing.execution.source_receipt_ids) != (run_id, incident_id, trace_id, ids):
                    raise PersistenceError("ADAPTIVE_WORKFLOW_CONFLICT", "original workflow scope differs")
                return existing
            adaptive_id = adaptive_identity(self.adaptive.owner_id, workflow_id)
            attached = (await connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == adaptive_id))).mappings().one_or_none()
            if attached is not None:
                raise PersistenceError("ADAPTIVE_WORKFLOW_ATTACHMENT", "new workflow cannot adopt an old adaptive execution")
            history = await self.adaptive._start_on(connection, adaptive_id, run_id, incident_id, trace_id, ids)
            header = OwnedAdaptiveWorkflowExecution(schema_id="owned_adaptive_workflow_execution", schema_version="1.0.0",
                execution_id=workflow_id, owner_id=self.adaptive.owner_id, adaptive_execution_id=adaptive_id,
                initial_basis=history.basis, trace_id=trace_id, source_receipt_ids=ids, profile=self.profile,
                profile_hash=digest(self._profile_bytes))
            raw = exact_bytes(header)
            await connection.execute(insert(role_episode_executions).values(execution_id=workflow_id, run_id=run_id,
                incident_id=incident_id, state_version=header.initial_basis.state_version, document=raw, storage_sha256=storage_digest(raw)))
            self.check()
            return OwnedAdaptiveWorkflowSnapshot(header, history)

    async def inspect(self, workflow_id: str) -> OwnedAdaptiveWorkflowSnapshot:
        async with read_transaction(self.adaptive.sources.engine) as connection:
            return await self._load(connection, workflow_id)

    def _selectors(self, snapshot: OwnedAdaptiveWorkflowSnapshot) -> tuple[AdaptiveTerminalRequest, StopExecutionReference]:
        history = snapshot.history
        return (AdaptiveTerminalRequest(schema_id="adaptive_terminal_request", schema_version="1.0.0",
            owner_id=self.adaptive.owner_id, execution_id=history.execution.execution_id,
            completion_sequence=len(history.events)-1, completion_hash=history.last_hash),
            StopExecutionReference(owner_id=self.adaptive.owner_id, execution_id=history.execution.execution_id,
                event_sequence=len(history.events)-1, event_hash=history.last_hash))

    async def _result(self, snapshot: OwnedAdaptiveWorkflowSnapshot, *, recover: bool) -> OwnedAdaptiveWorkflowResult:
        history = snapshot.history
        last = history.events[-1].observation if history.events else None
        if isinstance(last, RouteAdmitted) and last.action in ("a6", "a7"):
            assessed, policy = self._selectors(snapshot)
            if last.disposition == "terminal_candidate":
                outcome = await (self.assessed.outcome(assessed) if recover else self.assessed.submit(assessed))
                self.check()
                if outcome is not None:
                    disposition: Literal["assessed_terminal", "nonterminal", "failed", "cancelled"] = (
                        "assessed_terminal" if outcome.disposition == "committed" else
                        "nonterminal" if outcome.disposition == "not_terminal" else outcome.disposition)
                    return OwnedAdaptiveWorkflowResult(snapshot, disposition, assessed=outcome)
                raise CommitOutcomeUnknown()
            elif last.disposition == "handoff_proposal":
                stopped = await (self.policy.recover(policy) if recover else self.policy.submit(policy))
                self.check()
                if stopped is not None:
                    return OwnedAdaptiveWorkflowResult(snapshot, "policy_terminal" if stopped.disposition == "committed" else stopped.disposition, policy=stopped)
            return OwnedAdaptiveWorkflowResult(snapshot, "nonterminal")
        return OwnedAdaptiveWorkflowResult(snapshot, fallback_disposition(history))

    async def recover(self, workflow_id: str) -> OwnedAdaptiveWorkflowResult:
        snapshot = await self.inspect(workflow_id)
        if snapshot.history.pending is not None:
            await self.adaptive.resolve(snapshot.execution.adaptive_execution_id, decision_id=snapshot.history.pending.decision_id)
            self.check()
            snapshot = await self.inspect(workflow_id)
        return await self._result(snapshot, recover=True)

    async def run(self, workflow_id: str) -> OwnedAdaptiveWorkflowResult:
        snapshot = await self.inspect(workflow_id)
        # A restarted caller never acquires an earlier admission by observing its selector.
        if snapshot.history.pending is not None:
            return await self.recover(workflow_id)
        while not snapshot.history.stopped:
            admitted = await self.adaptive.route(snapshot.execution.adaptive_execution_id, expected_history=snapshot.history.last_hash)
            self.check()
            if admitted.pending is not None:
                await self.adaptive.run_pending(snapshot.execution.adaptive_execution_id, decision_id=admitted.pending.decision_id)
                self.check()
            snapshot = await self.inspect(workflow_id)
        return await self._result(snapshot, recover=False)
