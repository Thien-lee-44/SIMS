from json import dumps

import pytest

from incident_platform.agents.router import (
    PICK_NEXT_STEP_FROM_STATE,
    ROUTE_FACT_FALSE,
    ROUTE_FACT_TRUE,
    ROUTE_FACT_UNKNOWN,
    STATE_FACT_RULES,
    AdaptivePolicy,
    RoutingFacts,
)
from incident_platform.contracts.reply_check_codes import MODEL_PLANNING_OUTPUT_INVALID
from incident_platform.persistence.adaptive.routing_progress import (
    RouteProgress,
    failure_location,
    record_route_progress,
    write_route_progress,
)
from incident_platform.persistence.roles.source_role_records import ObservedRouting
from incident_platform.state.binding import StateBinding


def test_route_log_hides_private_ids_and_handles_a_broken_receiver(
    caplog: pytest.LogCaptureFixture,
) -> None:
    private = "PRIVATE-MUST-NOT-BE-EMITTED"
    facts = RoutingFacts.model_construct(
        basis=StateBinding.model_construct(
            state_version=7, run_id=private, incident_id=private,
            state_hash=private, evidence_refs=(private,),
        ),
        fact_rules=private,
        handoff_required=ROUTE_FACT_UNKNOWN,
        sources_exhausted=ROUTE_FACT_UNKNOWN,
        new_evidence=ROUTE_FACT_TRUE,
        unchecked_conflict=ROUTE_FACT_FALSE,
        retrieval_needed=ROUTE_FACT_FALSE,
        replan_needed=ROUTE_FACT_UNKNOWN,
        plan_current=ROUTE_FACT_FALSE,
        waiting_for_verification=ROUTE_FACT_UNKNOWN,
        completion_candidate=ROUTE_FACT_UNKNOWN,
    )
    route = ObservedRouting.model_construct(facts=facts, action="a7", reason="unknown", agent_calls=0, steps=2)
    policy = AdaptivePolicy.model_construct(
        policy_id=PICK_NEXT_STEP_FROM_STATE,
    )
    seen: list[RouteProgress] = []
    with record_route_progress(seen.append):
        write_route_progress(route, policy, 5)
    write_route_progress(route, policy, 999)
    assert len(seen) == 1
    data = seen[0]
    assert private not in dumps(data)
    assert data["accepted_evidence_count"] == 5 and data["state_version"] == 7
    assert data["fact_rules"] is None
    assert data["action"] == "a7" and data["reason_codes"] == ["unknown"]
    assert data["adapter_model_calls_at_route"] == 0 and data["step"] == 2
    assert data["unknown_predicates"][:2] == ["handoff_required", "sources_exhausted"]
    assert data["predicates"]["new_evidence"] == "true"

    checked = route.model_copy(update={"facts": facts.model_copy(update={"fact_rules": STATE_FACT_RULES})})
    with record_route_progress(seen.append):
        write_route_progress(checked, policy, 5)
    assert seen[1]["fact_rules"] == STATE_FACT_RULES

    def broken_receiver(_: RouteProgress) -> None:
        raise RuntimeError(private)

    with record_route_progress(broken_receiver):
        write_route_progress(route, policy, 5)
    assert "route_observer_failed" in caplog.text
    assert private not in caplog.text


def test_failure_location_lists_the_component_without_private_details() -> None:
    details = {"stage": "reasoning", "code": "ORIGINAL_INFERENCE_TIMEOUT", "error": "private"}
    assert failure_location(details, adapter_invoked=True) == {
        "phase": "reasoning", "component": "provider_or_adapter",
    }
    assert failure_location(details, adapter_invoked=False) == {
        "phase": "reasoning", "component": "inference_admission",
    }
    assert failure_location(
        {"stage": "verification", "code": MODEL_PLANNING_OUTPUT_INVALID}, adapter_invoked=True,
    ) == {"phase": "verification", "component": "parser"}
    assert failure_location({"stage": "private", "code": "private"}, adapter_invoked=True) == {
        "phase": None, "component": "unclassified",
    }
