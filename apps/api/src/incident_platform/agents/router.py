"""Experimental report section 3.7 policy, without an empirical or production acceptance claim.

State1 cannot express several report markers. Their installed derivation must retain
unknown; these nested application values do not extend State or its hash projection.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.output.full_model import FullRecord
from incident_platform.state.binding import StateBinding, bind_incident_state, verify_state_binding
from incident_platform.state.model import IncidentState

Truth = Literal["true", "false", "unknown"]
RouterAction = Literal["a1", "a2", "a3", "a4", "a5", "a6", "a7"]
Reason = Literal[
    "human_authority",
    "sources_exhausted",
    "retrieval_limit",
    "replan_limit",
    "agent_call_limit",
    "step_limit",
    "unknown",
    "new_evidence",
    "unchecked_conflict",
    "retrieval_needed",
    "plan_needed",
    "replan_needed",
    "verification_needed",
    "completion_candidate",
    "blocked",
]


class AdaptivePolicy(RoleExecutionPolicy):
    policy_id: Literal["b4-experimental-state-router"]
    policy_version: Literal["report-3.7-trial-r1"]
    derivation_id: StableId
    derivation_version: StableId
    unknown_policy: Literal["handoff_proposal"]
    max_retrievals: NonNegativeInt
    max_replans: NonNegativeInt
    max_agent_calls: PositiveInt
    max_steps: PositiveInt


class RoutingFacts(FullRecord):
    """State-bound observations, never permissions or terminal acceptance evidence."""

    basis: StateBinding
    derivation_id: StableId
    derivation_version: StableId
    provenance: Literal["deterministic-current-state", "deterministic-synthetic-allowance-and-current-state"]
    source: Literal["incident_state", "synthetic_benchmark_owned_journal"]
    handoff_required: Truth
    sources_exhausted: Truth
    new_evidence: Truth
    unchecked_conflict: Truth
    retrieval_needed: Truth
    replan_needed: Truth
    plan_current: Truth
    verification_pending: Truth
    completion_candidate: Truth


class RoutingDeriver(Protocol):
    """Independently installed application policy; model output cannot install it."""

    def derive(self, state: IncidentState) -> RoutingFacts: ...


class StateV1RoutingDeriver:
    """Honest built-in inspection: missing State1 markers remain unknown."""

    def derive(self, state: IncidentState) -> RoutingFacts:
        unresolved = any(item.status == "unresolved" for item in state.conflicts)
        retrieval = (
            bool(state.mandatory_missing_information)
            or any(step.applicability == "unknown" for step in state.sop_applicability)
            or any(item.resolution_status != "resolved" for item in state.digital_twin_context_refs)
        )
        return RoutingFacts(
            basis=bind_incident_state(state),
            derivation_id="state1-inspection",
            derivation_version="state1-inspection-r1",
            provenance="deterministic-current-state",
            source="incident_state",
            handoff_required="unknown",
            sources_exhausted="unknown",
            new_evidence="unknown" if state.evidence_refs else "false",
            unchecked_conflict="unknown" if unresolved else "false",
            retrieval_needed="true" if retrieval else "false",
            replan_needed="unknown",
            plan_current="unknown" if state.current_plan else "false",
            verification_pending="unknown",
            completion_candidate="unknown",
        )


@dataclass(frozen=True)
class RouterDecision:
    action: RouterAction
    reason: Reason


def choose_action(
    state: IncidentState,
    facts: RoutingFacts,
    policy: AdaptivePolicy,
    *,
    agent_calls: int,
    steps: int,
) -> RouterDecision:
    """Report order; a6 is only a candidate and cannot authorize acceptance."""
    facts = RoutingFacts.model_validate(facts)
    policy = AdaptivePolicy.model_validate(policy)
    verify_state_binding(facts.basis, state)
    if (facts.derivation_id, facts.derivation_version) != (
        policy.derivation_id,
        policy.derivation_version,
    ):
        raise ValueError("routing derivation differs from installed policy")
    if type(agent_calls) is not int or type(steps) is not int or min(agent_calls, steps) < 0:
        raise ValueError("routing execution counts must be nonnegative integers")
    if agent_calls >= policy.max_agent_calls:
        return RouterDecision("a7", "agent_call_limit")
    if steps >= policy.max_steps:
        return RouterDecision("a7", "step_limit")
    if facts.handoff_required == "true":
        return RouterDecision("a7", "human_authority")
    if facts.sources_exhausted == "true":
        return RouterDecision("a7", "sources_exhausted")
    retrieval_limit = state.routing_metadata.retrieval_count >= policy.max_retrievals
    replan_limit = state.routing_metadata.replan_count >= policy.max_replans
    if facts.retrieval_needed == "true" and retrieval_limit:
        return RouterDecision("a7", "retrieval_limit")
    if facts.replan_needed == "true" and replan_limit:
        return RouterDecision("a7", "replan_limit")
    if (
        facts.handoff_required == "unknown"
        or facts.sources_exhausted == "unknown"
        or (facts.retrieval_needed == "unknown" and retrieval_limit)
        or (facts.replan_needed == "unknown" and replan_limit)
    ):
        return RouterDecision("a7", "unknown")
    if facts.new_evidence == "true":
        return RouterDecision("a1", "new_evidence")
    if facts.new_evidence == "unknown":
        return RouterDecision("a7", "unknown")
    if facts.unchecked_conflict == "true":
        return RouterDecision("a2", "unchecked_conflict")
    if facts.unchecked_conflict == "unknown":
        return RouterDecision("a7", "unknown")
    if facts.retrieval_needed == "true":
        return RouterDecision("a3", "retrieval_needed")
    if facts.retrieval_needed == "unknown" or facts.replan_needed == "unknown":
        return RouterDecision("a7", "unknown")
    if facts.replan_needed == "true":
        return RouterDecision("a4", "replan_needed")
    if facts.plan_current == "false":
        return RouterDecision("a4", "plan_needed")
    if facts.plan_current == "unknown":
        return RouterDecision("a7", "unknown")
    if facts.verification_pending == "true":
        return RouterDecision("a5", "verification_needed")
    if facts.verification_pending == "unknown":
        return RouterDecision("a7", "unknown")
    if facts.completion_candidate == "true":
        return RouterDecision("a6", "completion_candidate")
    if facts.completion_candidate == "unknown":
        return RouterDecision("a7", "unknown")
    return RouterDecision("a7", "blocked")
