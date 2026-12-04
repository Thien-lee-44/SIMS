"""Check when a run can reuse a procedure result without Digital Twin data."""

import json
from copy import deepcopy

import pytest
from test_inference_port import make_request
from test_run_output_source_checks import setup
from workflow_plan_setup import ROOT

from incident_platform.contracts.source_operations import CHECK_SOP
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.comparison_profile import (
    load_profile,
    make_responses_defaults_template,
    with_sop_reuse_without_dt,
)
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_SOURCE_CALL_LIMIT_POLICY,
    OPENAI_SOURCE_LIMITS_WITH_SOP_REUSE,
)
from incident_platform.experiments.runs.model_requests import source_tools_exhausted
from incident_platform.inference.model import Message
from incident_platform.tools.source_contracts import (
    CASE_SOURCE_TOOL_DECLARATIONS,
    CaseSourceToolObservation,
    SourceToolDataKind,
)


@pytest.mark.parametrize("raw", (True, False))
async def test_only_delivered_current_sop_with_no_dt_allows_early_finish(raw):
    _, context, case_sources, _ = setup(raw=raw)
    artifact = await case_sources.verify_evaluation(context.sop_evaluations[0])
    receipt = CaseSourceToolObservation(
        schema_id=SourceToolDataKind.CASE_READ, resource_id="sop-main",
        operation=CHECK_SOP, artifact=artifact,
    ).model_dump(mode="json")
    material = {
        "input_kind": "model_source_inputs",
        "source_resources": {"sop": ["sop-main"], "dt": []},
        "tool_rounds": 1, "prior_tool_results": [None],
        "source_observations": [receipt],
        "basis": context.basis.model_dump(mode="json"),
    }
    request = make_request(tools=CASE_SOURCE_TOOL_DECLARATIONS)

    def exhausted(payload, *, reuse=True):
        checked = request.model_copy(update={"messages": (
            Message(role="system", content="Fixture"), Message(role="user", content=json.dumps(payload))
        )})
        return source_tools_exhausted(checked, max_tool_rounds=3, max_tool_attempts=3,
                                      reuse_sop_without_dt=reuse)

    assert exhausted(material)
    assert not exhausted(material, reuse=False)
    assert not exhausted(material | {"source_observations": []})  # Attempted/missing, not delivered.
    missing_call = receipt | {"operation": "sop_missing"}
    assert not exhausted(material | {"source_observations": [missing_call]})
    assert not exhausted(material | {"source_resources": {"sop": ["sop-main"], "dt": ["dt-1"]}})
    assert not exhausted(material | {"source_resources": {"sop": ["sop-main", "sop-2"], "dt": []}})
    changed = deepcopy(material)
    changed["basis"]["scope" if raw else "state"] = {}
    assert not exhausted(changed)
    assert exhausted(material | {"tool_rounds": 3, "prior_tool_results": [None] * 3}, reuse=False)


def test_sop_reuse_changes_transport_but_keeps_the_prompt_and_tool_list(monkeypatch):
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    old = make_responses_defaults_template(ROOT, "gpt-6-luna")
    new = with_sop_reuse_without_dt(old)
    assert old.suite_id != new.suite_id
    assert load_profile(old.model_dump_json(), ROOT) == old
    assert load_profile(new.model_dump_json(), ROOT) == new
    assert old.common_factors.transport.tool_choice_policy == OPENAI_SOURCE_CALL_LIMIT_POLICY
    assert new.common_factors.transport.tool_choice_policy == OPENAI_SOURCE_LIMITS_WITH_SOP_REUSE
    for first, after in zip(planner.build_observed_plans(ROOT, old),
                            planner.build_observed_plans(ROOT, new), strict=True):
        for original, prospective in zip(first.configs, after.configs, strict=True):
            assert prospective.configuration_specific == original.configuration_specific
            assert prospective.common_factors.resources == original.common_factors.resources
            assert prospective.common_factors.acceptance == original.common_factors.acceptance
            assert original.dt_condition == prospective.dt_condition
