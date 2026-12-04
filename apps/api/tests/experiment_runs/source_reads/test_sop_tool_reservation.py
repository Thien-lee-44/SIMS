"""A3 must not spend both fixed tool rounds on DT when no deferral is available."""

import json

import pytest
from test_inference_port import make_request

from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.contracts.source_operations import CHECK_SOP, SOP_CHECK_TOOL
from incident_platform.experiments.runs.b4_wait_for_context import FIELD, VERSION
from incident_platform.experiments.runs.model_requests import (
    MODEL_SOURCE_INPUT_KIND,
    reserved_b4_a3_sop_tools,
    source_tools_exhausted,
)
from incident_platform.inference.model import SourceToolKind, ToolDeclaration


@pytest.mark.parametrize(
    ("rounds", "prior", "role", "observations", "deferrals", "inventory", "expected"),
    [
        (0, 0, ROLE_SOP_CONTEXT_RETRIEVAL, [], [], ["sop-main"], False),
        (1, 1, ROLE_SOP_CONTEXT_RETRIEVAL, [], [], ["sop-main"], True),
        (0, 3, ROLE_SOP_CONTEXT_RETRIEVAL, [], [], ["sop-main"], True),
        (2, 2, ROLE_SOP_CONTEXT_RETRIEVAL, [], [], ["sop-main"], False),
        (1, 1, ROLE_SOP_CONTEXT_RETRIEVAL, [], ["dt-l1", "dt-l2"], ["sop-main"], False),
        (1, 1, ROLE_SOP_CONTEXT_RETRIEVAL, [], ["dt-l1", "dt-l1"], ["sop-main"], True),
        (1, 1, ROLE_SOP_CONTEXT_RETRIEVAL, [{"operation": CHECK_SOP}], [], ["sop-main"], False),
        (1, 1, ROLE_SOP_CONTEXT_RETRIEVAL, [], [], [], False),
        (1, 1, "planning", [], [], ["sop-main"], False),
    ],
)
def test_existing_final_tool_round_reserves_only_deliverable_sop(
    rounds, prior, role, observations, deferrals, inventory, expected,
):
    request = make_request(provider="openai", seed=None)
    material = {
        "input_kind": MODEL_SOURCE_INPUT_KIND,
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
        "allowed_tools": (ToolDeclaration(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.CASE),),
    })
    limits = {"max_tool_rounds": 2, "max_tool_attempts": 4}
    assert reserved_b4_a3_sop_tools(request, **limits) == (
        frozenset({SOP_CHECK_TOOL}) if expected else frozenset()
    )
    assert source_tools_exhausted(request, **limits) == (rounds == 2)


def test_tool_budget_checks_the_kind_of_saved_input() -> None:
    request = make_request(provider="openai", seed=None)
    material = {"input_kind": "tool_result", "tool_rounds": 2, "prior_tool_results": [{}, {}]}
    request = request.model_copy(update={
        "messages": (request.messages[0], request.messages[1].model_copy(update={"content": json.dumps(material)})),
        "allowed_tools": (ToolDeclaration(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.CASE),),
    })
    with pytest.raises(ValueError, match="saved reasoning input"):
        source_tools_exhausted(request, max_tool_rounds=2, max_tool_attempts=4)
