"""Offline check of versioned nested citation hints, not output repair."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from observed_native_fixtures import ROOT
from test_observed_output import setup

from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_profile import (
    load_profile, openai_defaults_template, with_b1_raw_sop_reference,
    with_b2_canonical_evidence, with_nested_citation_projection, with_sop_reuse_without_dt,
)
from incident_platform.experiments.observed_requests import (
    _b3_citation_shape, _owned_state_sop_output_schema, _planning_output_schema,
    reasoning_request,
)
from incident_platform.experiments.source_tool_model import SourceToolObservationV2
from incident_platform.inference.model import RunContext
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.observed_model import parse_observed_output


def test_b3_keys_remain_strict_no_missing_array_default():
    valid, *_ = setup(raw=False)
    parse_observed_output(deepcopy(valid))
    key_list = _b3_citation_shape()["required_claim_array_keys"]
    assert key_list == ["evidence_refs", "sop_refs", "digital_twin_refs"]
    claim = valid["assessment"]["claims"][0]
    del claim["digital_twin_refs"]
    with pytest.raises(StructuredOutputValidationError):
        parse_observed_output(valid)


async def test_b2_pins_whole_verified_objects_and_b3_hints_only_opted_planning(monkeypatch):
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    base = openai_defaults_template(
        ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
        complete_citation_arrays=True, strict_output_and_sop_selection=True,
    )
    old = with_b2_canonical_evidence(with_b1_raw_sop_reference(base))
    with pytest.raises(ValueError, match="before the nested citation"):
        with_sop_reuse_without_dt(with_nested_citation_projection(old))
    new = with_nested_citation_projection(with_sop_reuse_without_dt(old))
    assert new.common_factors.transport.tool_choice_policy == "bounded-source-tools-reuse-sop-off-r2"
    assert old.suite_id != new.suite_id and load_profile(new.model_dump_json(), ROOT) == new
    legacy, _ = planner.build_observed_plans(ROOT, old)
    selected, _ = planner.build_observed_plans(ROOT, new)

    _, context, owner, state = setup(raw=False)
    reference = context.sop_evaluations[0]
    evaluation = await owner.verify_evaluation(reference)
    receipt = SourceToolObservationV2(
        schema_id="source_tool_observation", schema_version="2.0.0",
        resource_id="sop-main", operation="sop_evaluate", artifact=evaluation,
    )
    run_context = RunContext(run_id=state.run_id, incident_id=state.incident_id,
                             trace_id="offline-cites-trace", state_version=state.state_version, role=None)
    calls = SimpleNamespace(prefix=(), tools=(), require_source_owner=Mock())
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
        request, _ = await reasoning_request(config, sources=sources, calls=calls,
            call_id="offline-cites-call", role=role, round_index=1, tool_rounds=1)
        return request.messages[0].content, json.loads(request.messages[1].content)

    prior_b2, next_b2 = pick(legacy, "B2"), pick(selected, "B2")
    previous_system, previous_body = await material(prior_b2)
    current_system, current_body = await material(next_b2)
    assert previous_system == current_system
    assert previous_body["output_schema"] == _planning_output_schema()
    schema = current_body.pop("output_schema")
    assert current_body.pop("state_sop_reference_projection")["version"] == "nested-citations-r1"
    previous_body.pop("output_schema")
    assert current_body == previous_body
    assert schema == _owned_state_sop_output_schema((reference,))
    assert _owned_state_sop_output_schema(()) == _planning_output_schema()
    assert schema["$defs"]["OwnedStateSopEvaluationRef"]["enum"] == [reference.model_dump(mode="json")]
    assert schema["$defs"]["OwnedStateSopEvaluationRef"]["$ref"] == "#/$defs/EvaluationRefV2"
    sources.delivered_receipt_ids = ()
    with pytest.raises(ValueError, match="exact verified delivered"):
        await material(next_b2)
    sources.delivered_receipt_ids = ("delivered-sop",)

    for baseline, role_id in (("B3", "planning"), ("B3", "diagnosis"), ("B4", "planning")):
        a, b = pick(legacy, baseline), pick(selected, baseline)
        roles = a.configuration_specific.roles
        role = next((r for r in roles if r.role_id == role_id), roles[0])
        assert a.configuration_specific == b.configuration_specific
        old_system, old_body = await material(a, role=role)
        new_system, new_body = await material(b, role=role)
        assert old_system == new_system
        assert new_body.pop("planning_citation_shape", None) == (
            _b3_citation_shape() if baseline == "B3" and role.role_id == "planning" else None
        )
        assert old_body == new_body
