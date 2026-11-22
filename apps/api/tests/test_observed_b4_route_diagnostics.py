from json import dumps

from incident_platform.agents.router import AdaptivePolicy, RoutingFacts
from incident_platform.persistence.observed_role_records import ObservedRouting
from incident_platform.persistence.observed_route_diagnostics import (
    RouteDiagnostic,
    capture_route_diagnostics,
    failure_location,
    publish_route_diagnostic,
)
from incident_platform.state.binding import StateBinding


def test_route_diagnostic_redacts_owned_identities_and_unknown_deriver() -> None:
    private = "PRIVATE-MUST-NOT-BE-EMITTED"
    facts = RoutingFacts.model_construct(
        basis=StateBinding.model_construct(
            state_version=7, run_id=private, incident_id=private,
            state_hash=private, evidence_refs=(private,),
        ),
        derivation_id=private,
        derivation_version=private,
        handoff_required="unknown",
        sources_exhausted="unknown",
        new_evidence="true",
        unchecked_conflict="false",
        retrieval_needed="false",
        replan_needed="unknown",
        plan_current="false",
        verification_pending="unknown",
        completion_candidate="unknown",
    )
    route = ObservedRouting.model_construct(facts=facts, action="a7", reason="unknown", agent_calls=0, steps=2)
    policy = AdaptivePolicy.model_construct(
        policy_id="b4-experimental-state-router", policy_version="report-3.7-trial-r1",
    )
    seen: list[RouteDiagnostic] = []
    with capture_route_diagnostics(seen.append):
        publish_route_diagnostic(route, policy, 5)
    publish_route_diagnostic(route, policy, 999)
    assert len(seen) == 1
    data = seen[0]
    assert private not in dumps(data)
    assert data["accepted_evidence_count"] == 5 and data["state_version"] == 7
    assert data["deriver_id"] is None and data["deriver_version"] is None
    assert data["action"] == "a7" and data["reason_codes"] == ["unknown"]
    assert data["adapter_model_calls_at_route"] == 0 and data["step"] == 2
    assert data["unknown_predicates"][:2] == ["handoff_required", "sources_exhausted"]
    assert data["predicates"]["new_evidence"] == "true"


def test_failure_location_observes_boundaries_without_exposing_private_details() -> None:
    details = {"stage": "reasoning", "code": "ORIGINAL_INFERENCE_TIMEOUT", "error": "private"}
    assert failure_location(details, adapter_invoked=True) == {
        "phase": "reasoning", "boundary": "provider_or_adapter",
    }
    assert failure_location(details, adapter_invoked=False) == {
        "phase": "reasoning", "boundary": "inference_admission",
    }
    assert failure_location(
        {"stage": "verification", "code": "MODEL_PLANNING_OUTPUT_INVALID"}, adapter_invoked=True,
    ) == {"phase": "verification", "boundary": "parser"}
    assert failure_location({"stage": "private", "code": "private"}, adapter_invoked=True) == {
        "phase": None, "boundary": "unclassified",
    }
