"""Record routing choices and the roles that actually ran."""

from dataclasses import dataclass
from typing import Annotated, Final, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.agents.route_choices import (
    ROUTE_ASSESS,
    ROUTE_CHECK_EVIDENCE,
    ROUTE_CONSIDER_FINISH,
    ROUTE_HANDOFF,
    ROUTE_PLAN,
    ROUTE_READ_SOURCES,
    ROUTE_VERIFY,
)
from incident_platform.agents.router import AdaptivePolicy, Reason, RouterAction, RoutingFacts
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.inference.model import (
    CALL_COMPLETED,
    InferenceRequest,
    InferenceResult,
    NonNegativeInt,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.model import OutputKind
from incident_platform.output.tool_run_acceptance import CommonAcceptanceRecord
from incident_platform.persistence.roles.five_role_records import CommonAcceptanceStarted
from incident_platform.persistence.roles.role_execution_records import AcceptanceObserved, digest
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.shared_verifier_run_records import NeutralRoleProfile
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tracing.model import FinishedEvent, StartedEvent


class AdaptiveAdmissionProfile(FullRecord):
    schema_id: Literal[RoleRecordKind.ADAPTIVE_PROFILE]
    policy: AdaptivePolicy
    episode: NeutralRoleProfile
    max_handler_calls: NonNegativeInt

    @model_validator(mode="after")
    def _check_role_limits(self) -> Self:
        for name in ("max_agent_calls", "max_retrievals", "max_replans"):
            if getattr(self.policy, name) > getattr(self.episode.run_limits, name):
                raise ValueError("Routing exceeds the limits set for this run.")
        for name in ("max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"):
            if getattr(self.policy, name) != getattr(self.episode.role_execution, name):
                raise ValueError("Routing must use the same call and tool limits as the role.")
        return self


class AdaptiveExecution(FullRecord):
    schema_id: Literal[RoleRecordKind.ADAPTIVE_RUN]
    execution_id: StableId
    service_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    initial_receipt_ids: tuple[StableId, ...]
    profile: AdaptiveAdmissionProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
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
    disposition: Literal["role_ready", "handoff_proposal", "verify_plan_next", "finish_candidate", "acceptance_required"]


ROUTE_FINISH_CANDIDATE: Final = "finish_candidate"
ROUTE_HANDOFF_PROPOSAL: Final = "handoff_proposal"


EPISODE_COMPLETED: Final = "completed"
EPISODE_CANCELLED: Final = "cancelled"
EPISODE_FAILED: Final = "failed"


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
    schema_id: Literal[RoleRecordKind.ADAPTIVE_STEP]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[RouteAdmitted | EpisodeObserved | VerificationEntry | VerificationStarted | VerificationReserved | VerificationObserved | AdaptiveAcceptance, Field(discriminator="kind")]


@dataclass(frozen=True)
class AdaptiveHistory:
    execution: AdaptiveExecution
    events: tuple[AdaptiveEvent, ...]
    basis: StateBinding
    step_to_finish: RouteAdmitted | None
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
    """Check event order here. The run store checks links to the state and child role records."""
    header = AdaptiveExecution.model_validate(execution)
    checked_events = tuple(AdaptiveEvent.model_validate(e) for e in events)
    previous, basis = digest(write_model_json(header)), header.initial_basis
    step_to_finish = None
    verification = request = result = completion = None
    stopped = False
    verification_started = False
    calls = handlers = steps = 0
    decisions: set[str] = set()
    children: set[str] = set()
    for index, event in enumerate(checked_events):
        if stopped or (event.execution_id, event.sequence, event.previous_hash) != (header.execution_id, index, previous):
            raise ValueError("adaptive history is stopped, gapped or rebound")
        item = event.observation
        if isinstance(item, RouteAdmitted):
            if step_to_finish is not None or item.before != basis or item.facts.basis != basis or item.decision_id in decisions:
                raise ValueError("routing requires the original resolved State and unique decision")
            if item.facts.fact_rules != header.profile.policy.fact_rules:
                raise ValueError("The routing decision differs from the saved rules.")
            if (item.remaining_calls, item.remaining_handlers) != (header.profile.policy.max_agent_calls - calls, header.profile.max_handler_calls - handlers):
                raise ValueError("remaining global budgets differ from original observations")
            decisions.add(item.decision_id)
            if item.disposition == "role_ready":
                if (item.action not in (ROUTE_ASSESS, ROUTE_CHECK_EVIDENCE, ROUTE_READ_SOURCES, ROUTE_PLAN) or item.child_execution_id is None
                    or item.child_profile_hash is None or item.child_execution_id in children
                    or item.remaining_calls == 0 or steps >= header.profile.policy.max_steps):
                    raise ValueError("expected a unique child run within the call limit")
                counter = item.action == ROUTE_READ_SOURCES or item.reason == "replan_needed"
                if counter != (item.counter_receipt_id is not None):
                    raise ValueError("Starting a source read or a new plan needs exactly one matching counter.")
                if counter:
                    if (item.after.run_id, item.after.incident_id, item.after.state_version) != (basis.run_id, basis.incident_id, basis.state_version + 1):
                        raise ValueError("The admission count needs the states just before and after the decision.")
                elif item.after != basis:
                    raise ValueError("ordinary admission cannot mutate State")
                children.add(item.child_execution_id)
                step_to_finish = item
                steps += 1
            elif item.disposition == "verify_plan_next":
                if (item.action != ROUTE_VERIFY or item.child_execution_id is not None or item.child_profile_hash is not None
                    or item.counter_receipt_id is not None or item.after != basis or item.remaining_calls == 0
                    or verification is not None or steps >= header.profile.policy.max_steps):
                    raise ValueError("expected one original verification within the call limit")
                step_to_finish = item
                steps += 1
            else:
                if (item.child_execution_id is not None or item.child_profile_hash is not None
                    or item.counter_receipt_id is not None or item.after != basis
                    or (item.disposition == ROUTE_HANDOFF_PROPOSAL) != (item.action == ROUTE_HANDOFF)
                    or (item.disposition in (ROUTE_FINISH_CANDIDATE, "acceptance_required") and item.action != ROUTE_CONSIDER_FINISH)
                    or (item.disposition == ROUTE_FINISH_CANDIDATE and (completion is None or completion.completed.decision is None))):
                    raise ValueError("A routing stop must end without opening a role.")
                stopped = True
            basis = item.after
        elif isinstance(item, EpisodeObserved):
            if (step_to_finish is None or item.child_execution_id != step_to_finish.child_execution_id
                or item.provider_calls > step_to_finish.remaining_calls or item.handler_calls > step_to_finish.remaining_handlers
                or (item.after.run_id, item.after.incident_id) != (basis.run_id, basis.incident_id)
                or item.after.state_version < basis.state_version):
                raise ValueError("observed child differs from reserved identity/budget")
            calls += item.provider_calls
            handlers += item.handler_calls
            basis = item.after
            step_to_finish = None
            stopped = item.outcome != EPISODE_COMPLETED
        elif isinstance(item, VerificationEntry):
            if (step_to_finish is None or step_to_finish.action != ROUTE_VERIFY or verification is not None
                or item.entry.context.basis.kind != "state" or item.entry.context.basis.state != basis
                or item.entry.prefix_hash != previous or item.entry.prefix_provider_calls != calls
                or item.entry.context.counts.agent_call_count != calls):
                raise ValueError("The verification entry must keep the exact earlier run records.")
            verification = item
        elif isinstance(item, VerificationStarted):
            if verification is None or verification_started or step_to_finish is None or step_to_finish.action != ROUTE_VERIFY:
                raise ValueError("Exactly one original output check is required.")
            verification_started = True
        elif isinstance(item, VerificationReserved):
            if (not verification_started or verification is None or request is not None or result is not None or completion is not None
                or item.request.context.role != ROLE_VERIFICATION or item.request.context.state_version != basis.state_version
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
                or item.completed.acceptance.observation.kind != OutputKind.WITH_CONTEXT
                or write_model_json(item.completed.acceptance.observation.candidate) != write_model_json(verification.entry.candidate)
                or write_model_json(item.completed.acceptance.observation.context) != write_model_json(verification.entry.context)):
                raise ValueError("The output check needs the original reply, context and counts.")
            if item.completed.acceptance.outcome in (ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF) and (result is None or result.result.status != CALL_COMPLETED or not result.result.adapter_invoked):
                raise ValueError("final acceptance requires actual completed verifier")
            original = item.original_acceptance
            observation = item.completed.acceptance.observation
            verification_result = original.result.verification
            if (write_model_json(original.context) != write_model_json(verification.entry.context)
                or original.result.outcome != item.completed.acceptance.outcome
                or original.result.output != observation.output
                or original.result.operator_decision_requested != item.completed.acceptance.operator_decision_requested
                or tuple(v.to_dict() for v in original.result.restored().violations) != tuple(v.model_dump(mode="json") for v in item.completed.acceptance.violations)
                or (() if verification_result is None else verification_result.claim_checks) != observation.claim_checks):
                raise ValueError("original full acceptance differs from the final decision record")
            completion = item
            step_to_finish = None
            stopped = item.completed.decision is None
        previous = digest(write_model_json(event))
    return AdaptiveHistory(header, checked_events, basis, step_to_finish, stopped, calls, handlers, steps, previous, verification, request, result, completion, verification_started)
