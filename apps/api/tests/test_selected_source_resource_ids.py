"""Source-resource scoping tests; independent of expected outcome and model prompts."""
from itertools import product

import pytest

from incident_platform.inference.source_transport_policy import constrain_source_resource_ids

BASE = [
    {"name": "tool_0", "parametersJsonSchema": {"type": "object",
        "properties": {"resource_id": {"type": "string"}}, "required": ["resource_id"]}},
    {"name": "tool_1", "parametersJsonSchema": {"type": "object",
        "properties": {"resource_id": {"type": "string"}}, "required": ["resource_id"]}},
]
IDS = {"tool_0": ("source.dt.retrieve", "1.0.0"),
       "tool_1": ("source.sop.evaluate", "1.0.0")}


@pytest.mark.parametrize("variant,config,arm", product(
    ("clean", "missing", "conflicting"), ("B1", "B2", "B3", "B4"),
    ("with_dt", "without_dt"),
))
def test_selected_source_tool_schema_for_all_24_arms(variant, config, arm):
    resources = {"dt": ["dt-location"] if arm == "with_dt" else [], "sop": ["sop-main"]}
    role = None if config in ("B1", "B2") else "sop_context_retrieval"
    document = ({"reasoning_input": {"source_resources": resources}}
                if role is None else {"source_resources": resources})
    out = constrain_source_resource_ids(document=document, role=role, functions=BASE, aliases=IDS)
    expected = {"tool_1": ["sop-main"]}
    if arm == "with_dt":
        expected["tool_0"] = ["dt-location"]
    assert {v["name"]: v["parametersJsonSchema"]["properties"]["resource_id"]["enum"]
            for v in out} == expected


def test_sop_id_cannot_be_supplied_to_dt_function():
    doc = {"source_resources": {"dt": ["dt-location"], "sop": ["sop-main"]}}
    out = constrain_source_resource_ids(document=doc, role="sop_context_retrieval",
                                        functions=BASE, aliases=IDS)
    assert "sop-main" not in out[0]["parametersJsonSchema"]["properties"]["resource_id"]["enum"]
    assert BASE[0]["parametersJsonSchema"]["properties"]["resource_id"] == {"type": "string"}


@pytest.mark.parametrize("bad", [
    None, "dt-location", [""], ["dt-a", "dt-a"], ["dt-a"] * 9, [123], [], [{"id": "dt-a"}],
])
def test_invalid_dt_scope_never_expands_tool_authority(bad):
    doc = {"source_resources": {"dt": bad, "sop": ["sop-main"]}}
    out = constrain_source_resource_ids(document=doc, role="sop_context_retrieval",
                                        functions=BASE, aliases=IDS)
    assert [x["name"] for x in out] == ["tool_1"]


def test_preexisting_restrictions_cannot_be_widened():
    doc = {"source_resources": {"dt": ["dt-location"], "sop": ["sop-main"]}}
    narrower = [{"name": "tool_0", "parametersJsonSchema": {"type": "object",
        "properties": {"resource_id": {"type": "string", "enum": ["other"]}},
        "required": ["resource_id"]}}]
    assert constrain_source_resource_ids(document=doc, role="sop_context_retrieval",
                                          functions=narrower, aliases=IDS) == []


def test_missing_resource_parameter_fails_closed():
    doc = {"source_resources": {"dt": ["dt-location"], "sop": ["sop-main"]}}
    unsafe = [{"name": "tool_0", "parametersJsonSchema":
               {"properties": {"resource_id": {"type": "string"}}}}]
    assert constrain_source_resource_ids(document=doc, role="sop_context_retrieval",
                                          functions=unsafe, aliases=IDS) == []
