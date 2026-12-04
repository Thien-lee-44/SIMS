"""Check citation hints from the structured reply contract."""
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_run_output_source_checks import setup
from workflow_plan_setup import ROOT

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SITUATION_ASSESSMENT
from incident_platform.contracts.baselines import B2, B3, B4
from incident_platform.contracts.source_operations import CHECK_SOP
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.comparison_profile import (
    load_profile,
    make_responses_defaults_template,
    with_b1_raw_sop_reference,
    with_b2_checked_evidence,
    with_nested_citations,
    with_sop_reuse_without_dt,
)
from incident_platform.experiments.runs.model_requests import (
    _b3_citation_shape,
    _planning_output_schema,
    _state_sop_output_schema,
    build_reasoning_request,
)
from incident_platform.inference.model import RunContext
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.output_with_source_findings import parse_observed_output
from incident_platform.tools.source_contracts import CaseSourceToolObservation, SourceToolDataKind


def test_planning_reply_requires_citation_arrays():
    valid, *_ = setup(raw=False)
    parse_observed_output(deepcopy(valid))
    key_list = _b3_citation_shape()["required_claim_array_keys"]
    assert key_list == ["evidence_refs", "sop_refs", "digital_twin_refs"]
    claim = valid["assessment"]["claims"][0]
    del claim["digital_twin_refs"]
    with pytest.raises(StructuredOutputValidationError):
        parse_observed_output(valid)


async def test_planning_uses_checked_sources_and_only_enabled_hints(monkeypatch):
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    base = make_responses_defaults_template(
        ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
        complete_citation_arrays=True, strict_output_and_sop_selection=True,
    )
    old = with_b2_checked_evidence(with_b1_raw_sop_reference(base))
    with pytest.raises(ValueError, match="before the nested citation"):
        with_sop_reuse_without_dt(with_nested_citations(old))
    new = with_nested_citations(with_sop_reuse_without_dt(old))
    assert new.common_factors.transport.tool_choice_policy == "source-limits-with-sop-reuse"
    assert old.suite_id != new.suite_id and load_profile(new.model_dump_json(), ROOT) == new
    plan_without_nested_citations, _ = planner.build_observed_plans(ROOT, old)
    selected, _ = planner.build_observed_plans(ROOT, new)

    _, context, case_sources, state = setup(raw=False)
    reference = context.sop_evaluations[0]
    evaluation = await case_sources.verify_evaluation(reference)
    receipt = CaseSourceToolObservation(
        schema_id=SourceToolDataKind.CASE_READ,
        resource_id="sop-main", operation=CHECK_SOP, artifact=evaluation,
    )
    run_context = RunContext(run_id=state.run_id, incident_id=state.incident_id,
                             trace_id="citation-check-trace", state_version=state.state_version, role=None)
    calls = SimpleNamespace(prefix=(), tools=(), require_current_sources=Mock())
    sources = SimpleNamespace(
        basis=context.basis, context=run_context, evidence_sources=(),
        verify_basis=AsyncMock(return_value=()), verified_state=AsyncMock(return_value=state),
        delivered_receipt_ids=("delivered-sop",), verify_receipt=AsyncMock(
            return_value=SimpleNamespace(observation=receipt),
        ),
        evaluations=(reference,), verify_evaluation=AsyncMock(return_value=evaluation),
        source_profile=SimpleNamespace(sop=(), digital_twin=()),
    )

    def pick(arm, baseline):
        return next(x for x in arm.configs if x.configuration == baseline)

    async def material(config, role=None):
        request, _ = await build_reasoning_request(config, sources=sources, calls=calls,
            call_id="citation-check-call", role=role, round_index=1, tool_rounds=1)
        return request.messages[0].content, json.loads(request.messages[1].content)

    prior_b2, next_b2 = pick(plan_without_nested_citations, B2), pick(selected, B2)
    previous_system, previous_body = await material(prior_b2)
    current_system, current_body = await material(next_b2)
    assert previous_system == current_system
    assert previous_body["output_schema"] == _planning_output_schema()
    schema = current_body.pop("output_schema")
    assert "select the exact evaluation object" in current_body.pop("state_sop_reference_guidance")
    previous_body.pop("output_schema")
    assert current_body == previous_body
    assert schema == _state_sop_output_schema((reference,))
    assert _state_sop_output_schema(()) == _planning_output_schema()
    assert schema["$defs"]["AllowedStateSopCheck"]["enum"] == [reference.model_dump(mode="json")]
    assert schema["$defs"]["AllowedStateSopCheck"]["$ref"] == "#/$defs/StateCaseEvaluationRef"
    sources.delivered_receipt_ids = ()
    with pytest.raises(ValueError, match="exact verified delivered"):
        await material(next_b2)
    sources.delivered_receipt_ids = ("delivered-sop",)

    for baseline, role_id in ((B3, "planning"), (B3, ROLE_SITUATION_ASSESSMENT), (B4, "planning")):
        a, b = pick(plan_without_nested_citations, baseline), pick(selected, baseline)
        roles = a.configuration_specific.roles
        role = next((r for r in roles if r.role_id == role_id), roles[0])
        assert a.configuration_specific == b.configuration_specific
        old_system, old_body = await material(a, role=role)
        new_system, new_body = await material(b, role=role)
        assert old_system == new_system
        assert new_body.pop("planning_citation_shape", None) == (
            _b3_citation_shape() if baseline == B3 and role.role_id == ROLE_PLANNING else None
        )
        assert old_body == new_body
