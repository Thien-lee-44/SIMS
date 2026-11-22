"""A3 must not spend both fixed tool rounds on DT when no deferral is available."""

import json

import pytest
from test_inference_port import make_request

from incident_platform.experiments.b4_deferred_sop import FIELD, VERSION
from incident_platform.experiments.observed_requests import (
    OBSERVED_PROJECTION_VERSION,
    reserved_b4_a3_sop_tools,
    source_tools_exhausted,
)
from incident_platform.inference.model import ToolDeclaration


@pytest.mark.parametrize(
    ("rounds", "prior", "role", "observations", "deferrals", "inventory", "expected"),
    [
        (0, 0, "sop_context_retrieval", [], [], ["sop-main"], False),
        (1, 1, "sop_context_retrieval", [], [], ["sop-main"], True),
        (0, 3, "sop_context_retrieval", [], [], ["sop-main"], True),
        (2, 2, "sop_context_retrieval", [], [], ["sop-main"], False),
        (1, 1, "sop_context_retrieval", [], ["dt-l1", "dt-l2"], ["sop-main"], False),
        (1, 1, "sop_context_retrieval", [], ["dt-l1", "dt-l1"], ["sop-main"], True),
        (1, 1, "sop_context_retrieval", [{"operation": "sop_evaluate"}], [], ["sop-main"], False),
        (1, 1, "sop_context_retrieval", [], [], [], False),
        (1, 1, "planning", [], [], ["sop-main"], False),
    ],
)
def test_existing_final_tool_round_reserves_only_deliverable_sop(
    rounds, prior, role, observations, deferrals, inventory, expected,
):
    request = make_request(provider="openai", seed=None)
    material = {
        "projection_version": OBSERVED_PROJECTION_VERSION,
        "tool_rounds": rounds,
        "prior_tool_results": [{}] * prior,
        "source_observations": observations,
        "source_resources": {"dt": ["dt-l1", "dt-l2"], "sop": inventory},
    }
    if deferrals:
        material[FIELD] = {"version": VERSION, "resources": deferrals}
    request = request.model_copy(update={
        "context": request.context.model_copy(update={"role": role}),
        "messages": (request.messages[0], request.messages[1].model_copy(update={"content": json.dumps(material)})),
        "allowed_tools": (ToolDeclaration(name="source.sop.evaluate", version="2.0.0"),),
    })
    limits = {"max_tool_rounds": 2, "max_tool_attempts": 4}
    assert reserved_b4_a3_sop_tools(request, **limits) == (
        frozenset({"source.sop.evaluate"}) if expected else frozenset()
    )
    assert source_tools_exhausted(request, **limits) == (rounds == 2)
