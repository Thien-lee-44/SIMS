import json
from types import SimpleNamespace

import pytest

from incident_platform.buildings.analysis.request_context import role_response_basis
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.inference.model import Message


def binding(version):
    return {"schema_id": "incident_state", "run_id": "run_a", "incident_id": "incident_a",
            "state_version": version, "state_hash": {"value": hash_bytes(str(version).encode()),
            "hash_algorithm": SHA256_ALGORITHM, "json_format": JSON_FORMAT_RFC8785}}


def test_role_basis_uses_current_role_input_without_acceptance_wrapper():
    current = binding(7)
    messages = (Message(role="user", content=json.dumps({
        "role_input": {"basis": current},
        "acceptance_context": {"basis": {"kind": "state", "state": current}},
    })),)
    result = role_response_basis(messages, SimpleNamespace(run_id="run_a", incident_id="incident_a", state_version=7))
    assert result == current and "kind" not in result and "state" not in result


def test_role_basis_rejects_a_stale_state_version():
    messages = (Message(role="user", content=json.dumps({"role_input": {"basis": binding(3)}})),)
    with pytest.raises(ValueError, match="current request"):
        role_response_basis(messages, SimpleNamespace(run_id="run_a", incident_id="incident_a", state_version=7))

def test_role_payload_and_claim_checks_must_stay_outside_proposals():
    from pydantic import ValidationError

    from incident_platform.agents.roles import RoleProfile, RoleReplyKind
    from incident_platform.agents.source_role_response import load_source_role_response

    response = {
        "schema_id": RoleReplyKind.WITH_SOURCE_IDS,
        "role_id": "situation_assessment",
        "role_profile": RoleProfile.FIXED_WITH_SOURCE_TOOLS,
        "basis": binding(7), "reason": "No incident state change is needed.",
        "proposals": [], "payload": None, "claim_checks": [],
    }
    checked = load_source_role_response(json.dumps(response))
    assert checked.proposals == () and checked.payload is None and checked.claim_checks == ()
    misplaced = dict(response)
    misplaced["proposals"] = [{
        "payload": misplaced.pop("payload"),
        "claim_checks": misplaced.pop("claim_checks"),
    }]
    with pytest.raises(ValidationError) as error:
        load_source_role_response(json.dumps(misplaced))
    locations = {tuple(item["loc"]) for item in error.value.errors()}
    assert locations == {
        ("payload",), ("claim_checks",),
        ("proposals", 0, "delta"), ("proposals", 0, "gate"),
        ("proposals", 0, "payload"), ("proposals", 0, "claim_checks"),
    }


def test_verification_schema_requires_source_choices_and_keeps_exact_basis():
    from incident_platform.agents.role_ids import ROLE_VERIFICATION
    from incident_platform.buildings.analysis.environment_setup import building_response_schema
    from incident_platform.inference.model import RunContext

    current = binding(7)
    request = SimpleNamespace(
        context=RunContext(run_id="run_a", incident_id="incident_a", trace_id="trace",
                           state_version=7, role=ROLE_VERIFICATION),
        messages=(
            Message(role="user", content=json.dumps({"role_input": {"basis": current}})),
            Message(role="user", content=json.dumps({"checked_claim_sources": {
                "comparison": [{"source_id": "source_1", "evidence_id": "measured"}],
                "summary": [{"source_id": "source_2", "evidence_id": "measured"}],
            }})),
        ),
    )
    schema = building_response_schema(request)
    assert schema["properties"]["basis"]["properties"]["state_hash"]["properties"]["value"]["enum"] == [current["state_hash"]["value"]]
    assert schema["$defs"]["ClaimSourceCheck"]["properties"]["source_ids"]["items"]["enum"] == ["source_1", "source_2"]
    assert "measured" not in schema["$defs"]["ClaimSourceCheck"]["properties"]["source_ids"]["items"]["enum"]


def test_assigned_hash_constraint_does_not_accept_malformed_response():
    from pydantic import ValidationError

    from incident_platform.agents.source_role_response import load_source_role_response

    current = binding(7)
    current["state_hash"]["value"] += "ab"
    response = {
        "schema_id": "role_reply_with_source_ids", "role_id": "evidence_checking",
        "role_profile": "fixed_roles_with_source_tools", "basis": current,
        "reason": "Check the supplied readings.", "proposals": [], "payload": None, "claim_checks": [],
    }
    with pytest.raises(ValidationError):
        load_source_role_response(json.dumps(response))


@pytest.mark.parametrize("stale", [False, True])
def test_planning_schema_only_offers_registered_context_ids(stale):
    from output_test_data import CurrentEvaluations, make_test_output
    from test_shared_output_acceptance import raw_setup
    from test_sop_use_of_digital_twin import Environment

    from incident_platform.buildings.analysis.environment_setup import building_response_schema
    from incident_platform.inference.model import RunContext
    from incident_platform.output.check_output_references import CommonSources
    from incident_platform.output.payload_scope import check_payload_scope
    from incident_platform.output.reference_output_context import CommonOutputContext
    from incident_platform.state.loader import parse_incident_state

    value = make_test_output()
    environment = Environment()
    reference = environment.context(value.state)
    _, _, raw_context, _, _ = raw_setup()
    context = CommonOutputContext(schema_id="output_context",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested", "dt_contexts"}),
        dt_contexts=(reference,), bundle=raw_context.bundle)
    scope = check_payload_scope(context, CommonSources(
        state_sources=value.sources, state_evaluation_reader=CurrentEvaluations(value),
        state_context=environment.service), parse_incident_state(value.state))
    current = scope.context.basis.state.model_dump(mode="json")
    if stale:
        current["state_version"] += 1
    request = SimpleNamespace(
        context=RunContext(run_id=current["run_id"], incident_id=current["incident_id"],
            trace_id="trace", state_version=current["state_version"], role="planning"),
        messages=(Message(role="user", content=json.dumps({"role_input": {"basis": current}})),
            Message(role="user", content=json.dumps({"payload_scope": scope.model_dump(mode="json")}))),
    )
    if stale:
        with pytest.raises(ValueError, match="planning source scope"):
            building_response_schema(request)
    else:
        schema = building_response_schema(request)
        choices = schema["$defs"]["PayloadDtCitation"]["properties"]["context_id"]["enum"]
        assert choices == [reference.context_id]
        assert reference.context_id + "extra" not in choices
        citation = schema["$defs"]["PayloadSopCitation"]["properties"]
        evaluations = citation["evaluation_id"]["enum"]
        assert evaluations == sorted({step.evaluation.evaluation_id for step in scope.sop_steps})
        assert citation["step_id"]["enum"] == sorted({step.step_ref.step_id for step in scope.sop_steps})
        assert evaluations and all(value[:-1] not in evaluations for value in evaluations)
