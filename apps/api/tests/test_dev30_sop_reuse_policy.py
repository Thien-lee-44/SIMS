"""Offline checks for the frozen no-DT SOP reuse wire decision."""

from copy import deepcopy
import json

import pytest
from observed_native_fixtures import ROOT
from test_inference_port import make_request
from test_observed_output import setup

from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_profile import (
    load_profile, openai_defaults_template, with_sop_reuse_without_dt,
)
from incident_platform.experiments.observed_requests import source_tools_exhausted
from incident_platform.experiments.observed_transport import (
    OPENAI_BOUNDED_TOOLS_POLICY, OPENAI_BOUNDED_TOOLS_REUSE_SOP_POLICY,
)
from incident_platform.experiments.source_tool_model import SOURCE_TOOL_DECLARATIONS_V2, SourceToolObservationV2
from incident_platform.inference.model import Message


@pytest.mark.parametrize("raw", (True, False))
async def test_only_delivered_current_sop_with_no_dt_allows_early_terminal(raw):
    _, context, owner, _ = setup(raw=raw)
    artifact = await owner.verify_evaluation(context.sop_evaluations[0])
    receipt = SourceToolObservationV2(
        schema_id="source_tool_observation", schema_version="2.0.0", resource_id="sop-main",
        operation="sop_evaluate", artifact=artifact,
    ).model_dump(mode="json")
    material = {
        "projection_version": "shared-observed-projections-r1",
        "source_resources": {"sop": ["sop-main"], "dt": []},
        "tool_rounds": 1, "prior_tool_results": [None],
        "source_observations": [receipt],
        "basis": context.basis.model_dump(mode="json"),
    }
    request = make_request(tools=SOURCE_TOOL_DECLARATIONS_V2)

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


def test_sop_reuse_is_new_frozen_transport_and_keeps_old_prompt_and_logical_tools(monkeypatch):
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    old = openai_defaults_template(ROOT, "gpt-6-luna")
    new = with_sop_reuse_without_dt(old)
    assert old.suite_id != new.suite_id
    assert load_profile(old.model_dump_json(), ROOT) == old
    assert load_profile(new.model_dump_json(), ROOT) == new
    assert old.common_factors.transport.tool_choice_policy == OPENAI_BOUNDED_TOOLS_POLICY
    assert new.common_factors.transport.tool_choice_policy == OPENAI_BOUNDED_TOOLS_REUSE_SOP_POLICY
    for first, after in zip(planner.build_observed_plans(ROOT, old),
                            planner.build_observed_plans(ROOT, new), strict=True):
        for original, prospective in zip(first.configs, after.configs, strict=True):
            assert prospective.configuration_specific == original.configuration_specific
            assert prospective.common_factors.resources == original.common_factors.resources
            assert prospective.common_factors.acceptance == original.common_factors.acceptance
            assert original.dt_condition == prospective.dt_condition
