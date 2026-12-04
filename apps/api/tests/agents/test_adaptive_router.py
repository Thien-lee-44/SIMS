"""Check role selection, rule order, and stops for uncertain incident facts."""

from copy import deepcopy
from itertools import combinations
from typing import Any  # Tests supply both valid and invalid routing data.

import pytest
from incident_state_test_data import initial_state
from output_test_data import make_test_output
from pydantic import ValidationError

from incident_platform.agents.draft_state_routing import CheckRoutingFromState
from incident_platform.agents.role_ids import (
    ROLE_EVIDENCE_CHECKING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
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
from incident_platform.agents.router import (
    PICK_NEXT_STEP_FROM_STATE,
    ROUTE_FACT_FALSE,
    ROUTE_FACT_TRUE,
    ROUTE_FACT_UNKNOWN,
    AdaptivePolicy,
    FindRoutingFactsInState,
    RouterAction,
    RoutingFacts,
    choose_action,
    role_for_route,
)
from incident_platform.state import parse_incident_state
from incident_platform.state.binding import StateBindingValidationError, bind_incident_state
from incident_platform.state.model import IncidentState

TEST_FACT_RULES = "read_sample_facts"


def policy(**changes: Any) -> AdaptivePolicy:
    return AdaptivePolicy.model_validate(
        {
            "policy_id": PICK_NEXT_STEP_FROM_STATE,

            "fact_rules": TEST_FACT_RULES,
            "unknown_policy": "handoff_proposal",
            "max_retrievals": 3,
            "max_replans": 3,
            "max_agent_calls": 12,
            "max_steps": 10,
            "max_rounds_per_role": 3,
            "max_tool_rounds": 1,
            "max_proposals_per_response": 4,
            **changes,
        }
    )


def facts(state: IncidentState, **changes: Any) -> RoutingFacts:
    return RoutingFacts.model_validate(
        {
            "basis": bind_incident_state(state),
            "fact_rules": TEST_FACT_RULES,
            "source": "incident_state",
            "handoff_required": ROUTE_FACT_FALSE,
            "sources_exhausted": ROUTE_FACT_FALSE,
            "new_evidence": ROUTE_FACT_FALSE,
            "unchecked_conflict": ROUTE_FACT_FALSE,
            "retrieval_needed": ROUTE_FACT_FALSE,
            "replan_needed": ROUTE_FACT_FALSE,
            "plan_current": ROUTE_FACT_TRUE,
            "waiting_for_verification": ROUTE_FACT_FALSE,
            "completion_candidate": ROUTE_FACT_TRUE,
            **changes,
        }
    )


@pytest.mark.parametrize(
    ("values", "action", "reason", "role"),
    [
        ({"handoff_required": ROUTE_FACT_TRUE}, ROUTE_HANDOFF, "human_authority", None),
        ({"sources_exhausted": ROUTE_FACT_TRUE}, ROUTE_HANDOFF, "sources_exhausted", None),
        ({"new_evidence": ROUTE_FACT_TRUE}, ROUTE_ASSESS, "new_evidence", ROLE_SITUATION_ASSESSMENT),
        ({"unchecked_conflict": ROUTE_FACT_TRUE}, ROUTE_CHECK_EVIDENCE, "unchecked_conflict", ROLE_EVIDENCE_CHECKING),
        ({"retrieval_needed": ROUTE_FACT_TRUE}, ROUTE_READ_SOURCES, "retrieval_needed", ROLE_SOP_CONTEXT_RETRIEVAL),
        ({"plan_current": ROUTE_FACT_FALSE}, ROUTE_PLAN, "plan_needed", "planning"),
        ({"replan_needed": ROUTE_FACT_TRUE}, ROUTE_PLAN, "replan_needed", "planning"),
        ({"waiting_for_verification": ROUTE_FACT_TRUE}, ROUTE_VERIFY, "verification_needed", "verification"),
        ({}, ROUTE_CONSIDER_FINISH, "completion_candidate", None),
        ({"completion_candidate": ROUTE_FACT_FALSE}, ROUTE_HANDOFF, "blocked", None),
    ],
)
def test_routing_facts_choose_a_role_or_stop(
    values: dict[str, str], action: RouterAction, reason: str, role: RoleId | None,
) -> None:
    state = parse_incident_state(make_test_output().state)
    decision = choose_action(state, facts(state, **values), policy(), agent_calls=0, steps=0)
    assert (decision.action, decision.reason) == (action, reason)
    assert role_for_route(decision.action) == role


@pytest.mark.parametrize(
    "field",
    [
        "handoff_required",
        "sources_exhausted",
        "new_evidence",
        "unchecked_conflict",
        "retrieval_needed",
        "replan_needed",
        "plan_current",
        "waiting_for_verification",
        "completion_candidate",
    ],
)
def test_unknown_never_becomes_false_or_success(field: str) -> None:
    state = parse_incident_state(make_test_output().state)
    decision = choose_action(
        state, facts(state, **{field: "unknown"}), policy(), agent_calls=0, steps=0
    )
    assert (decision.action, decision.reason) == (ROUTE_HANDOFF, "unknown")


@pytest.mark.parametrize(
    "earlier,later",
    [
        ("handoff_required", "new_evidence"),
        ("sources_exhausted", "new_evidence"),
        ("new_evidence", "unchecked_conflict"),
        ("new_evidence", "retrieval_needed"),
        ("unchecked_conflict", "retrieval_needed"),
        ("retrieval_needed", "replan_needed"),
        ("replan_needed", "waiting_for_verification"),
        ("waiting_for_verification", "completion_candidate"),
    ],
)
def test_router_keeps_the_higher_priority_action_when_two_rules_match(earlier: str, later: str) -> None:
    state = parse_incident_state(make_test_output().state)
    first = choose_action(
        state, facts(state, **{earlier: "true"}), policy(), agent_calls=0, steps=0
    )
    both = choose_action(
        state, facts(state, **{earlier: "true", later: "true"}), policy(), agent_calls=0, steps=0
    )
    assert both == first


@pytest.mark.parametrize(
    "counter,needed,reason",
    [
        ("retrieval_count", "retrieval_needed", "retrieval_limit"),
        ("replan_count", "replan_needed", "replan_limit"),
    ],
)
def test_each_limit_stops_the_branch_that_uses_it(
    counter: str, needed: str, reason: str
) -> None:
    raw = deepcopy(make_test_output().state)
    raw["routing_metadata"][counter] = 3
    raw["state_version"] = 1
    state = parse_incident_state(raw)
    result = choose_action(
        state,
        facts(state, **{needed: "true", "new_evidence": ROUTE_FACT_TRUE}),
        policy(),
        agent_calls=0,
        steps=0,
    )
    assert result.reason == reason
    irrelevant = choose_action(
        state, facts(state, new_evidence=ROUTE_FACT_TRUE), policy(), agent_calls=0, steps=0
    )
    assert irrelevant.action == ROUTE_ASSESS
    unknown = choose_action(
        state, facts(state, **{needed: "unknown"}), policy(), agent_calls=0, steps=0
    )
    assert unknown.reason == "unknown"
    other = "replan_needed" if needed == "retrieval_needed" else "retrieval_needed"
    assert choose_action(
        state, facts(state, **{other: "true"}), policy(), agent_calls=0, steps=0
    ).action in (ROUTE_READ_SOURCES, ROUTE_PLAN)


@pytest.mark.parametrize(
    "calls,steps,reason",
    [(12, 0, "agent_call_limit"), (0, 10, "step_limit"), (13, 11, "agent_call_limit")],
)
def test_router_blocks_agent_calls_when_call_or_step_limits_are_reached(calls: int, steps: int, reason: str) -> None:
    state = parse_incident_state(make_test_output().state)
    assert (
        choose_action(state, facts(state), policy(), agent_calls=calls, steps=steps).reason
        == reason
    )


def test_router_rejects_changed_identity_and_state_links() -> None:
    state = parse_incident_state(make_test_output().state)
    stale = facts(state).model_dump()
    stale["basis"]["state_version"] += 1
    with pytest.raises(StateBindingValidationError):
        choose_action(state, RoutingFacts.model_validate(stale), policy(), agent_calls=0, steps=0)
    with pytest.raises(ValueError, match="routing facts do not match the installed rules"):
        choose_action(
            state, facts(state, fact_rules="read_other_facts"), policy(), agent_calls=0, steps=0
        )
    for calls, steps in [(-1, 0), (True, 0), (0, -1), (0, False)]:
        with pytest.raises(ValueError, match="counts"):
            choose_action(state, facts(state), policy(), agent_calls=calls, steps=steps)
    for field in (
        "max_retrievals",
        "max_replans",
        "max_agent_calls",
        "max_steps",
        "unknown_policy",
    ):
        raw = policy().model_dump()
        raw.pop(field)
        with pytest.raises(ValidationError):
            AdaptivePolicy.model_validate(raw)
    with pytest.raises(ValidationError):
        facts(state, new_evidence=False)


def test_missing_state_facts_stay_unknown() -> None:
    routing_rules = FindRoutingFactsInState()
    empty = routing_rules.facts_from_state(initial_state())
    assert empty.new_evidence == ROUTE_FACT_FALSE and empty.plan_current == ROUTE_FACT_FALSE
    populated = parse_incident_state(make_test_output().state)
    observed = routing_rules.facts_from_state(populated)
    assert observed.new_evidence == ROUTE_FACT_UNKNOWN and observed.handoff_required == ROUTE_FACT_UNKNOWN
    assert observed.sources_exhausted == ROUTE_FACT_UNKNOWN and observed.replan_needed == ROUTE_FACT_UNKNOWN
    selected = policy(fact_rules=observed.fact_rules)
    assert choose_action(populated, observed, selected, agent_calls=0, steps=0).reason == "unknown"


# These tests set two routing signals at a time and check which one picks the next step.
_TRIAL_SIGNALS: tuple[tuple[str, str], ...] = (
    ("handoff_required", "true"),
    ("sources_exhausted", "true"),
    ("new_evidence", "true"),
    ("unchecked_conflict", "true"),
    ("retrieval_needed", "true"),
    ("replan_needed", "true"),
    ("plan_current", "false"),
    ("waiting_for_verification", "true"),
    ("completion_candidate", "true"),
)


@pytest.mark.parametrize(
    ("higher", "lower"),
    list(combinations(_TRIAL_SIGNALS, 2)),
)
def test_all_pairwise_report_trial_conflicts_respect_existing_precedence(
    higher: tuple[str, str], lower: tuple[str, str]
) -> None:
    state = parse_incident_state(make_test_output().state)
    highest = choose_action(
        state, facts(state, **{higher[0]: higher[1]}), policy(), agent_calls=0, steps=0
    )
    combined = choose_action(
        state, facts(state, **dict((higher, lower))), policy(), agent_calls=0, steps=0
    )
    repeated = choose_action(
        parse_incident_state(state.model_dump(mode="json")),
        facts(state, **dict((higher, lower))),
        policy(),
        agent_calls=0,
        steps=0,
    )
    assert combined == highest == repeated


@pytest.mark.parametrize(
    ("higher", "lower"),
    list(combinations(_TRIAL_SIGNALS, 2)),
)
def test_trial_unknown_higher_priority_never_promotes_lower_action(
    higher: tuple[str, str], lower: tuple[str, str]
) -> None:
    """Synthetic fail-closed tri-state coverage; not approved routing semantics."""
    state = parse_incident_state(make_test_output().state)
    selected = facts(
        state,
        **{higher[0]: "unknown", lower[0]: lower[1]},
    )
    first = choose_action(
        state, selected, policy(), agent_calls=0, steps=0
    )
    repeated = choose_action(
        parse_incident_state(state.model_dump(mode="json")),
        selected,
        policy(),
        agent_calls=0,
        steps=0,
    )
    assert first == repeated
    # A confirmed source exhaustion is itself a safety stop, even when the
    # earlier authority marker remains unknown.
    expected_reason = (
        "sources_exhausted"
        if higher[0] == "handoff_required" and lower[0] == "sources_exhausted"
        else "unknown"
    )
    assert (first.action, first.reason) == (ROUTE_HANDOFF, expected_reason)


def test_trial_precedence_with_both_exhausted_counters_and_human_handoff() -> None:
    raw = deepcopy(make_test_output().state)
    raw["routing_metadata"]["retrieval_count"] = 3
    raw["routing_metadata"]["replan_count"] = 3
    raw["state_version"] += 1
    state = parse_incident_state(raw)
    routing = policy()

    def select(**changed: str) -> str:
        return choose_action(
            state,
            facts(state, **changed),
            routing,
            agent_calls=0,
            steps=0,
        ).reason

    assert select(retrieval_needed=ROUTE_FACT_TRUE, replan_needed=ROUTE_FACT_TRUE) == "retrieval_limit"
    assert select(replan_needed=ROUTE_FACT_TRUE) == "replan_limit"
    assert select(
        handoff_required=ROUTE_FACT_TRUE, retrieval_needed=ROUTE_FACT_TRUE, replan_needed=ROUTE_FACT_TRUE
    ) == "human_authority"
    assert select(
        sources_exhausted=ROUTE_FACT_TRUE, retrieval_needed=ROUTE_FACT_TRUE, replan_needed=ROUTE_FACT_TRUE
    ) == "sources_exhausted"
    assert select(new_evidence=ROUTE_FACT_TRUE) == "new_evidence"
    assert choose_action(
        state,
        facts(state, handoff_required=ROUTE_FACT_TRUE, retrieval_needed=ROUTE_FACT_TRUE),
        routing,
        agent_calls=routing.max_agent_calls,
        steps=routing.max_steps,
    ).reason == "agent_call_limit"


def test_router_keeps_unknown_source_status_and_requests_handoff() -> None:
    state = parse_incident_state(make_test_output().state)
    routing_rules = CheckRoutingFromState()
    routing_facts = routing_rules.facts_from_state(state)
    assert routing_facts.basis == bind_incident_state(state)
    assert routing_facts.handoff_required == ROUTE_FACT_UNKNOWN
    assert routing_facts.sources_exhausted == ROUTE_FACT_UNKNOWN
    assert routing_facts.new_evidence == (ROUTE_FACT_UNKNOWN if state.evidence_refs else ROUTE_FACT_FALSE)
    installed = policy(fact_rules=routing_rules.fact_rules)
    assert choose_action(
        state, routing_facts, installed, agent_calls=0, steps=0
    ).action == ROUTE_HANDOFF
