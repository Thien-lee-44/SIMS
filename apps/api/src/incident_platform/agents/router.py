"""Choose workflow steps from facts about the current incident state."""

from dataclasses import dataclass
from typing import Final, Literal, Protocol, get_args

from incident_platform.agents.role_ids import (
    ROLE_EVIDENCE_CHECKING,
    ROLE_PLANNING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
    RoleId,
)
from incident_platform.agents.route_choices import (
    ROUTE_ASSESS,
    ROUTE_CHECK_EVIDENCE,
    ROUTE_CONSIDER_FINISH,
    ROUTE_HANDOFF,
    ROUTE_PLAN,
    ROUTE_READ_SOURCES,
    ROUTE_VERIFY,
)
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.digital_twin.result_status import MAP_RESOLVED
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.output.full_model import FullRecord
from incident_platform.state.binding import StateBinding, bind_incident_state, verify_state_binding
from incident_platform.state.model import CONFLICT_OPEN, IncidentState

STATE_FACT_RULES = "read_incident_state"
PLAN_CHECK_FACT_RULES = "check_plan_and_sources"
TEST_RUN_FACT_RULES = "read_state_and_test_run"

ROUTE_FACT_TRUE: Final = "true"
ROUTE_FACT_FALSE: Final = "false"
ROUTE_FACT_UNKNOWN: Final = "unknown"


Truth = Literal["true", "false", "unknown"]
RouterAction = Literal["a1", "a2", "a3", "a4", "a5", "a6", "a7"]
_ROLES_FOR_ROUTE: dict[RouterAction, RoleId] = {
    ROUTE_ASSESS: ROLE_SITUATION_ASSESSMENT,
    ROUTE_CHECK_EVIDENCE: ROLE_EVIDENCE_CHECKING,
    ROUTE_READ_SOURCES: ROLE_SOP_CONTEXT_RETRIEVAL,
    ROUTE_PLAN: ROLE_PLANNING,
    ROUTE_VERIFY: ROLE_VERIFICATION,
}
ROUTE_REASON_UNKNOWN: Final = "unknown"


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


def role_for_route(action: RouterAction) -> RoleId | None:
    """Final decisions go through acceptance or handoff without starting a role."""
    return _ROLES_FOR_ROUTE.get(action)


RoutingPolicyId = Literal["pick_next_step_from_state"]
PICK_NEXT_STEP_FROM_STATE: Final = get_args(RoutingPolicyId)[0]


class AdaptivePolicy(RoleExecutionPolicy):
    policy_id: RoutingPolicyId

    fact_rules: StableId
    unknown_policy: Literal["handoff_proposal"]
    max_retrievals: NonNegativeInt
    max_replans: NonNegativeInt
    max_agent_calls: PositiveInt
    max_steps: PositiveInt


ROUTE_FACTS_FROM_STATE: Final = "incident_state"


class RoutingFacts(FullRecord):
    """Record what the routing rules read about one incident state."""

    basis: StateBinding
    fact_rules: StableId
    source: Literal["incident_state", "incident_state_and_test_run"]
    handoff_required: Truth
    sources_exhausted: Truth
    new_evidence: Truth
    unchecked_conflict: Truth
    retrieval_needed: Truth
    replan_needed: Truth
    plan_current: Truth
    waiting_for_verification: Truth
    completion_candidate: Truth


class RoutingRules(Protocol):
    """Independently installed application policy; model output cannot install it."""

    def facts_from_state(self, state: IncidentState) -> RoutingFacts: ...


class FindRoutingFactsInState:
    """Keep facts unknown when the current state cannot answer them."""

    def facts_from_state(self, state: IncidentState) -> RoutingFacts:
        unresolved = any(item.status == CONFLICT_OPEN for item in state.conflicts)
        retrieval = (
            bool(state.mandatory_missing_information)
            or any(step.applicability == SOP_APPLICABILITY_UNKNOWN for step in state.sop_applicability)
            or any(item.resolution_status != MAP_RESOLVED for item in state.digital_twin_context_refs)
        )
        return RoutingFacts(
            basis=bind_incident_state(state),
            fact_rules=STATE_FACT_RULES,
            source=ROUTE_FACTS_FROM_STATE,
            handoff_required=ROUTE_FACT_UNKNOWN,
            sources_exhausted=ROUTE_FACT_UNKNOWN,
            new_evidence=ROUTE_FACT_UNKNOWN if state.evidence_refs else ROUTE_FACT_FALSE,
            unchecked_conflict=ROUTE_FACT_UNKNOWN if unresolved else ROUTE_FACT_FALSE,
            retrieval_needed=ROUTE_FACT_TRUE if retrieval else ROUTE_FACT_FALSE,
            replan_needed=ROUTE_FACT_UNKNOWN,
            plan_current=ROUTE_FACT_UNKNOWN if state.current_plan else ROUTE_FACT_FALSE,
            waiting_for_verification=ROUTE_FACT_UNKNOWN,
            completion_candidate=ROUTE_FACT_UNKNOWN,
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
    if facts.fact_rules != policy.fact_rules:
        raise ValueError("The routing facts do not match the installed rules.")
    if type(agent_calls) is not int or type(steps) is not int or min(agent_calls, steps) < 0:
        raise ValueError("routing execution counts must be nonnegative integers")
    if agent_calls >= policy.max_agent_calls:
        return RouterDecision(ROUTE_HANDOFF, "agent_call_limit")
    if steps >= policy.max_steps:
        return RouterDecision(ROUTE_HANDOFF, "step_limit")
    if facts.handoff_required == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_HANDOFF, "human_authority")
    if facts.sources_exhausted == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_HANDOFF, "sources_exhausted")
    retrieval_limit = state.routing_metadata.retrieval_count >= policy.max_retrievals
    replan_limit = state.routing_metadata.replan_count >= policy.max_replans
    if facts.retrieval_needed == ROUTE_FACT_TRUE and retrieval_limit:
        return RouterDecision(ROUTE_HANDOFF, "retrieval_limit")
    if facts.replan_needed == ROUTE_FACT_TRUE and replan_limit:
        return RouterDecision(ROUTE_HANDOFF, "replan_limit")
    if (
        facts.handoff_required == ROUTE_FACT_UNKNOWN
        or facts.sources_exhausted == ROUTE_FACT_UNKNOWN
        or (facts.retrieval_needed == ROUTE_FACT_UNKNOWN and retrieval_limit)
        or (facts.replan_needed == ROUTE_FACT_UNKNOWN and replan_limit)
    ):
        return RouterDecision(ROUTE_HANDOFF, ROUTE_REASON_UNKNOWN)
    if facts.new_evidence == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_ASSESS, "new_evidence")
    if facts.new_evidence == ROUTE_FACT_UNKNOWN:
        return RouterDecision(ROUTE_HANDOFF, ROUTE_REASON_UNKNOWN)
    if facts.unchecked_conflict == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_CHECK_EVIDENCE, "unchecked_conflict")
    if facts.unchecked_conflict == ROUTE_FACT_UNKNOWN:
        return RouterDecision(ROUTE_HANDOFF, ROUTE_REASON_UNKNOWN)
    if facts.retrieval_needed == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_READ_SOURCES, "retrieval_needed")
    if facts.retrieval_needed == ROUTE_FACT_UNKNOWN or facts.replan_needed == ROUTE_FACT_UNKNOWN:
        return RouterDecision(ROUTE_HANDOFF, ROUTE_REASON_UNKNOWN)
    if facts.replan_needed == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_PLAN, "replan_needed")
    if facts.plan_current == ROUTE_FACT_FALSE:
        return RouterDecision(ROUTE_PLAN, "plan_needed")
    if facts.plan_current == ROUTE_FACT_UNKNOWN:
        return RouterDecision(ROUTE_HANDOFF, ROUTE_REASON_UNKNOWN)
    if facts.waiting_for_verification == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_VERIFY, "verification_needed")
    if facts.waiting_for_verification == ROUTE_FACT_UNKNOWN:
        return RouterDecision(ROUTE_HANDOFF, ROUTE_REASON_UNKNOWN)
    if facts.completion_candidate == ROUTE_FACT_TRUE:
        return RouterDecision(ROUTE_CONSIDER_FINISH, "completion_candidate")
    if facts.completion_candidate == ROUTE_FACT_UNKNOWN:
        return RouterDecision(ROUTE_HANDOFF, ROUTE_REASON_UNKNOWN)
    return RouterDecision(ROUTE_HANDOFF, "blocked")
