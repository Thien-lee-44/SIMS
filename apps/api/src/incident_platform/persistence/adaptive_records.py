"""ADR0044 owned routing observations; declarations never authorize child execution."""

from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.router import AdaptivePolicy, Reason, RouterAction, RoutingFacts
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.common_acceptance_record import CommonAcceptanceRecord
from incident_platform.inference.model import InferenceRequest, InferenceResult, NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.five_role_records import CommonAcceptanceStarted
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile
from incident_platform.persistence.role_execution_records import (
    AcceptanceObserved,
    digest,
    exact_bytes,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tracing.model import FinishedEvent, StartedEvent


class AdaptiveAdmissionProfile(FullRecord):
    schema_id: Literal["adaptive_admission_profile"]
    schema_version: Literal["1.0.0"]
    capability: Literal["owned-adaptive-nonterminal-episodes-r1"]
    policy: AdaptivePolicy
    episode: NeutralRoleProfile
    max_handler_calls: NonNegativeInt

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        for name in ("max_agent_calls", "max_retrievals", "max_replans"):
            if getattr(self.policy, name) > getattr(self.episode.bounds, name):
                raise ValueError("adaptive bounds exceed common episode limits")
        for name in ("max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"):
            if getattr(self.policy, name) != getattr(self.episode.role_execution, name):
                raise ValueError("adaptive and physical episode bounds differ")
        return self


class AdaptiveExecution(FullRecord):
    schema_id: Literal["adaptive_admission_execution"]
    schema_version: Literal["1.0.0"]
    execution_id: StableId
    owner_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    initial_receipt_ids: tuple[StableId, ...]
    profile: AdaptiveAdmissionProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)):
            raise ValueError("adaptive profile hash differs")
        return self


class RouteAdmitted(FullRecord):
    kind: Literal["route_admitted"]
    decision_id: StableId
    before: StateBinding
    after: StateBinding
    facts: RoutingFacts
    action: RouterAction
    reason: Reason
    child_execution_id: StableId | None
    child_profile_hash: StateHashRef | None
    counter_receipt_id: StableId | None
    source_receipt_ids: tuple[StableId, ...]
    remaining_calls: NonNegativeInt
    remaining_handlers: NonNegativeInt
    disposition: Literal["episode_pending", "handoff_proposal", "verification_pending", "terminal_candidate", "acceptance_required"]


class EpisodeObserved(FullRecord):
    kind: Literal["episode_observed"]
    child_execution_id: StableId
    child_last_hash: StateHashRef
    after: StateBinding
    provider_calls: NonNegativeInt
    handler_calls: NonNegativeInt
    outcome: Literal["completed", "failed", "cancelled"]


class VerificationEntry(FullRecord):
    kind: Literal["verification_entry"]
    planning_child_id: StableId
    planning_child_hash: StateHashRef
    entry: CommonAcceptanceStarted


class VerificationStarted(FullRecord):
    kind: Literal["verification_started"]


class VerificationReserved(FullRecord):
    kind: Literal["verification_reserved"]
    request: InferenceRequest


class VerificationObserved(FullRecord):
    kind: Literal["verification_observed"]
    result: InferenceResult
    events: tuple[StartedEvent | FinishedEvent, ...]


class AdaptiveAcceptance(FullRecord):
    kind: Literal["adaptive_acceptance"]
    completed: AcceptanceObserved
    original_acceptance: CommonAcceptanceRecord


class AdaptiveEvent(FullRecord):
    schema_id: Literal["adaptive_admission_event"]
    schema_version: Literal["1.0.0"]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[RouteAdmitted | EpisodeObserved | VerificationEntry | VerificationStarted | VerificationReserved | VerificationObserved | AdaptiveAcceptance, Field(discriminator="kind")]


@dataclass(frozen=True)
class AdaptiveHistory:
    execution: AdaptiveExecution
    events: tuple[AdaptiveEvent, ...]
    basis: StateBinding
    pending: RouteAdmitted | None
    stopped: bool
    provider_calls: int
    handler_calls: int
    steps: int
    last_hash: StateHashRef
    verification: VerificationEntry | None = None
    verification_request: VerificationReserved | None = None
    verification_result: VerificationObserved | None = None
    completion: AdaptiveAcceptance | None = None
    verification_started: bool = False


def replay_adaptive(execution: object, events: tuple[AdaptiveEvent, ...]) -> AdaptiveHistory:
    """Structural progression only; actual State/child/derivation joins are owner checks."""
    header = AdaptiveExecution.model_validate(execution)
    retained = tuple(AdaptiveEvent.model_validate(e) for e in events)
    previous, basis = digest(exact_bytes(header)), header.initial_basis
    pending = None
    verification = request = result = completion = None
    stopped = False
    verification_started = False
    calls = handlers = steps = 0
    decisions: set[str] = set()
    children: set[str] = set()
    for index, event in enumerate(retained):
        if stopped or (event.execution_id, event.sequence, event.previous_hash) != (header.execution_id, index, previous):
            raise ValueError("adaptive history is stopped, gapped or rebound")
        item = event.observation
        if isinstance(item, RouteAdmitted):
            if pending is not None or item.before != basis or item.facts.basis != basis or item.decision_id in decisions:
                raise ValueError("routing requires the original resolved State and unique decision")
            if (item.facts.derivation_id, item.facts.derivation_version) != (header.profile.policy.derivation_id, header.profile.policy.derivation_version):
                raise ValueError("routing derivation differs from frozen policy")
            if (item.remaining_calls, item.remaining_handlers) != (header.profile.policy.max_agent_calls - calls, header.profile.max_handler_calls - handlers):
                raise ValueError("remaining global budgets differ from original observations")
            decisions.add(item.decision_id)
            if item.disposition == "episode_pending":
                if (item.action not in ("a1", "a2", "a3", "a4") or item.child_execution_id is None
                    or item.child_profile_hash is None or item.child_execution_id in children
                    or item.remaining_calls == 0 or steps >= header.profile.policy.max_steps):
                    raise ValueError("actual unique bounded child selection required")
                counter = item.action == "a3" or item.reason == "replan_needed"
                if counter != (item.counter_receipt_id is not None):
                    raise ValueError("exactly retrieval/replan admission owns one counter")
                if counter:
                    if (item.after.run_id, item.after.incident_id, item.after.state_version) != (basis.run_id, basis.incident_id, basis.state_version + 1):
                        raise ValueError("admission counter must retain adjacent State")
                elif item.after != basis:
                    raise ValueError("ordinary admission cannot mutate State")
                children.add(item.child_execution_id)
                pending = item
                steps += 1
            elif item.disposition == "verification_pending":
                if (item.action != "a5" or item.child_execution_id is not None or item.child_profile_hash is not None
                    or item.counter_receipt_id is not None or item.after != basis or item.remaining_calls == 0
                    or verification is not None or steps >= header.profile.policy.max_steps):
                    raise ValueError("one bounded original verification required")
                pending = item
                steps += 1
            else:
                if (item.child_execution_id is not None or item.child_profile_hash is not None
                    or item.counter_receipt_id is not None or item.after != basis
                    or (item.disposition == "handoff_proposal") != (item.action == "a7")
                    or (item.disposition in ("terminal_candidate", "acceptance_required") and item.action != "a6")
                    or (item.disposition == "terminal_candidate" and (completion is None or completion.completed.decision is None))):
                    raise ValueError("router stop is nonterminal, never a fabricated child")
                stopped = True
            basis = item.after
        elif isinstance(item, EpisodeObserved):
            if (pending is None or item.child_execution_id != pending.child_execution_id
                or item.provider_calls > pending.remaining_calls or item.handler_calls > pending.remaining_handlers
                or (item.after.run_id, item.after.incident_id) != (basis.run_id, basis.incident_id)
                or item.after.state_version < basis.state_version):
                raise ValueError("observed child differs from reserved identity/budget")
            calls += item.provider_calls
            handlers += item.handler_calls
            basis = item.after
            pending = None
            stopped = item.outcome != "completed"
        elif isinstance(item, VerificationEntry):
            if (pending is None or pending.action != "a5" or verification is not None
                or item.entry.context.basis.kind != "state" or item.entry.context.basis.state != basis
                or item.entry.prefix_hash != previous or item.entry.prefix_provider_calls != calls
                or item.entry.context.counts.agent_call_count != calls):
                raise ValueError("verification entry must retain exact owned prefix")
            verification = item
        elif isinstance(item, VerificationStarted):
            if verification is None or verification_started or pending is None or pending.action != "a5":
                raise ValueError("one original owned acceptance attempt required")
            verification_started = True
        elif isinstance(item, VerificationReserved):
            if (not verification_started or verification is None or request is not None or result is not None or completion is not None
                or item.request.context.role != "verification" or item.request.context.state_version != basis.state_version
                or (item.request.context.run_id, item.request.context.incident_id) != (basis.run_id, basis.incident_id)
                or calls >= header.profile.policy.max_agent_calls):
                raise ValueError("single original verification reservation required")
            request = item
        elif isinstance(item, VerificationObserved):
            if (request is None or result is not None or completion is not None
                or item.result.call_id != request.request.call_id or item.result.context != request.request.context
                or item.result.requested_model != request.request.model):
                raise ValueError("verification result differs from original call")
            calls += int(item.result.adapter_invoked)
            result = item
        else:
            if (not verification_started or verification is None or completion is not None or item.completed.final_provider_calls != calls
                or item.completed.acceptance.observation.kind != "output3"
                or exact_bytes(item.completed.acceptance.observation.candidate) != exact_bytes(verification.entry.candidate)
                or exact_bytes(item.completed.acceptance.observation.context) != exact_bytes(verification.entry.context)):
                raise ValueError("acceptance must retain original candidate/context/counts")
            if item.completed.acceptance.outcome in ("accepted_recommendation", "human_handoff") and (result is None or result.result.status != "completed" or not result.result.adapter_invoked):
                raise ValueError("terminal acceptance requires actual completed verifier")
            original = item.original_acceptance
            observation = item.completed.acceptance.observation
            verification_result = original.result.verification
            if (exact_bytes(original.context) != exact_bytes(verification.entry.context)
                or original.result.outcome != item.completed.acceptance.outcome
                or original.result.output != observation.output
                or original.result.operator_decision_requested != item.completed.acceptance.operator_decision_requested
                or tuple(v.to_dict() for v in original.result.restored().violations) != tuple(v.model_dump(mode="json") for v in item.completed.acceptance.violations)
                or (() if verification_result is None else verification_result.judgments) != observation.judgments):
                raise ValueError("original full acceptance differs from terminal projection")
            completion = item
            pending = None
            stopped = item.completed.decision is None
        previous = digest(exact_bytes(event))
    return AdaptiveHistory(header, retained, basis, pending, stopped, calls, handlers, steps, previous, verification, request, result, completion, verification_started)
