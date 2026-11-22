"""Synthetic report section 3.7 policy proofs; no empirical routing validation."""

from copy import deepcopy
from itertools import combinations
from typing import Any  # Adversarial and parameterized nested application fixtures.

import pytest
from full_output_fixtures import fixture
from pydantic import ValidationError
from state_fixtures import initial_state

from incident_platform.agents.draft_state_routing import DraftCanonicalRoutingDeriver
from incident_platform.agents.router import (
    AdaptivePolicy,
    RoutingFacts,
    StateV1RoutingDeriver,
    choose_action,
)
from incident_platform.state import parse_incident_state
from incident_platform.state.binding import StateBindingValidationError, bind_incident_state
from incident_platform.state.model import IncidentState


def policy(**changes: Any) -> AdaptivePolicy:
    return AdaptivePolicy.model_validate(
        {
            "policy_id": "b4-experimental-state-router",
            "policy_version": "report-3.7-trial-r1",
            "derivation_id": "synthetic-state-policy",
            "derivation_version": "synthetic-r1",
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
            "derivation_id": "synthetic-state-policy",
            "derivation_version": "synthetic-r1",
            "provenance": "deterministic-current-state",
            "source": "incident_state",
            "handoff_required": "false",
            "sources_exhausted": "false",
            "new_evidence": "false",
            "unchecked_conflict": "false",
            "retrieval_needed": "false",
            "replan_needed": "false",
            "plan_current": "true",
            "verification_pending": "false",
            "completion_candidate": "true",
            **changes,
        }
    )


@pytest.mark.parametrize(
    ("values", "action", "reason"),
    [
        ({"handoff_required": "true"}, "a7", "human_authority"),
        ({"sources_exhausted": "true"}, "a7", "sources_exhausted"),
        ({"new_evidence": "true"}, "a1", "new_evidence"),
        ({"unchecked_conflict": "true"}, "a2", "unchecked_conflict"),
        ({"retrieval_needed": "true"}, "a3", "retrieval_needed"),
        ({"plan_current": "false"}, "a4", "plan_needed"),
        ({"replan_needed": "true"}, "a4", "replan_needed"),
        ({"verification_pending": "true"}, "a5", "verification_needed"),
        ({}, "a6", "completion_candidate"),
        ({"completion_candidate": "false"}, "a7", "blocked"),
    ],
)
def test_all_seven_actions(values: dict[str, str], action: str, reason: str) -> None:
    state = parse_incident_state(fixture().state)
    decision = choose_action(state, facts(state, **values), policy(), agent_calls=0, steps=0)
    assert (decision.action, decision.reason) == (action, reason)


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
        "verification_pending",
        "completion_candidate",
    ],
)
def test_unknown_never_becomes_false_or_success(field: str) -> None:
    state = parse_incident_state(fixture().state)
    decision = choose_action(
        state, facts(state, **{field: "unknown"}), policy(), agent_calls=0, steps=0
    )
    assert (decision.action, decision.reason) == ("a7", "unknown")


@pytest.mark.parametrize(
    "earlier,later",
    [
        ("handoff_required", "new_evidence"),
        ("sources_exhausted", "new_evidence"),
        ("new_evidence", "unchecked_conflict"),
        ("new_evidence", "retrieval_needed"),
        ("unchecked_conflict", "retrieval_needed"),
        ("retrieval_needed", "replan_needed"),
        ("replan_needed", "verification_pending"),
        ("verification_pending", "completion_candidate"),
    ],
)
def test_report_precedence(earlier: str, later: str) -> None:
    state = parse_incident_state(fixture().state)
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
def test_independent_bounds_only_stop_the_needed_branch(
    counter: str, needed: str, reason: str
) -> None:
    raw = deepcopy(fixture().state)
    raw["routing_metadata"][counter] = 3
    raw["state_version"] = 1
    state = parse_incident_state(raw)
    bounded = choose_action(
        state,
        facts(state, **{needed: "true", "new_evidence": "true"}),
        policy(),
        agent_calls=0,
        steps=0,
    )
    assert bounded.reason == reason
    irrelevant = choose_action(
        state, facts(state, new_evidence="true"), policy(), agent_calls=0, steps=0
    )
    assert irrelevant.action == "a1"
    unknown = choose_action(
        state, facts(state, **{needed: "unknown"}), policy(), agent_calls=0, steps=0
    )
    assert unknown.reason == "unknown"
    other = "replan_needed" if needed == "retrieval_needed" else "retrieval_needed"
    assert choose_action(
        state, facts(state, **{other: "true"}), policy(), agent_calls=0, steps=0
    ).action in ("a3", "a4")


@pytest.mark.parametrize(
    "calls,steps,reason",
    [(12, 0, "agent_call_limit"), (0, 10, "step_limit"), (13, 11, "agent_call_limit")],
)
def test_global_admission_bounds(calls: int, steps: int, reason: str) -> None:
    state = parse_incident_state(fixture().state)
    assert (
        choose_action(state, facts(state), policy(), agent_calls=calls, steps=steps).reason
        == reason
    )


def test_identity_and_bound_inputs_fail_closed() -> None:
    state = parse_incident_state(fixture().state)
    stale = facts(state).model_dump()
    stale["basis"]["state_version"] += 1
    with pytest.raises(StateBindingValidationError):
        choose_action(state, RoutingFacts.model_validate(stale), policy(), agent_calls=0, steps=0)
    with pytest.raises(ValueError, match="derivation"):
        choose_action(
            state, facts(state, derivation_version="another"), policy(), agent_calls=0, steps=0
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


def test_state1_missing_markers_stay_explicitly_unknown() -> None:
    deriver = StateV1RoutingDeriver()
    empty = deriver.derive(initial_state())
    assert empty.new_evidence == "false" and empty.plan_current == "false"
    populated = parse_incident_state(fixture().state)
    observed = deriver.derive(populated)
    assert observed.new_evidence == "unknown" and observed.handoff_required == "unknown"
    assert observed.sources_exhausted == "unknown" and observed.replan_needed == "unknown"
    selected = policy(
        derivation_id=observed.derivation_id, derivation_version=observed.derivation_version
    )
    assert choose_action(populated, observed, selected, agent_calls=0, steps=0).reason == "unknown"


# The next matrix describes the existing *synthetic* report-3.7-trial-r1 code.
# It is not the evidence-backed or owner-approved B4-01 routing signal table.
_TRIAL_SIGNALS: tuple[tuple[str, str], ...] = (
    ("handoff_required", "true"),
    ("sources_exhausted", "true"),
    ("new_evidence", "true"),
    ("unchecked_conflict", "true"),
    ("retrieval_needed", "true"),
    ("replan_needed", "true"),
    ("plan_current", "false"),
    ("verification_pending", "true"),
    ("completion_candidate", "true"),
)


@pytest.mark.parametrize(
    ("higher", "lower"),
    list(combinations(_TRIAL_SIGNALS, 2)),
)
def test_all_pairwise_report_trial_conflicts_respect_existing_precedence(
    higher: tuple[str, str], lower: tuple[str, str]
) -> None:
    state = parse_incident_state(fixture().state)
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
    state = parse_incident_state(fixture().state)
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
    assert (first.action, first.reason) == ("a7", expected_reason)


def test_trial_precedence_with_both_exhausted_counters_and_human_handoff() -> None:
    raw = deepcopy(fixture().state)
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

    assert select(retrieval_needed="true", replan_needed="true") == "retrieval_limit"
    assert select(replan_needed="true") == "replan_limit"
    assert select(
        handoff_required="true", retrieval_needed="true", replan_needed="true"
    ) == "human_authority"
    assert select(
        sources_exhausted="true", retrieval_needed="true", replan_needed="true"
    ) == "sources_exhausted"
    assert select(new_evidence="true") == "new_evidence"
    assert choose_action(
        state,
        facts(state, handoff_required="true", retrieval_needed="true"),
        routing,
        agent_calls=routing.max_agent_calls,
        steps=routing.max_steps,
    ).reason == "agent_call_limit"


def test_draft_canonical_router_never_invents_authority_or_exhaustion() -> None:
    """#127 candidate facts cannot authorize a1-a6 without actual owner evidence."""
    state = parse_incident_state(fixture().state)
    deriver = DraftCanonicalRoutingDeriver()
    derived = deriver.derive(state)
    assert derived.basis == bind_incident_state(state)
    assert derived.handoff_required == "unknown"
    assert derived.sources_exhausted == "unknown"
    assert derived.new_evidence == ("unknown" if state.evidence_refs else "false")
    installed = policy(
        derivation_id=deriver.derivation_id,
        derivation_version=deriver.derivation_version,
    )
    assert choose_action(
        state, derived, installed, agent_calls=0, steps=0
    ).action == "a7"
