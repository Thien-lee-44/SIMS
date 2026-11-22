"""Original B1/B2 episode source attempts cannot be re-dispatched by the model."""
import itertools
import json

import pytest

from incident_platform.inference.source_transport_policy import (
    constrain_source_resource_ids,
    exposed_tools,
)

TOOLS = (("source.dt.retrieve", "1.0.0"), ("source.sop.evaluate", "1.0.0"),
         ("source.sop.missing", "1.0.0"))
ALIASES = {f"tool_{i}": ident for i, ident in enumerate(sorted(TOOLS))}
FUNCTIONS = [
    {"name": alias, "parametersJsonSchema": {"type": "object",
        "properties": {"resource_id": {"type": "string"}}, "required": ["resource_id"]}}
    for alias in ALIASES
]


def document(*, with_dt: bool, events: list[dict] | None = None) -> dict:
    return {"reasoning_input": {"source_resources": {
        "dt": ["dt-location"] if with_dt else [], "sop": ["sop-main"]}},
        "within_run_tool_transcript": list(events or []),
        "available_sop_steps": [],
        "current_source_scope": {"digital_twin_contexts": []}}


def attempted(name: str, resource: str, error: str | None = None) -> dict:
    return {
        "tool": {"name": name, "arguments_json": json.dumps({"resource_id": resource})},
        "error_code": error,
        "application_update": {"after": {"state_version": 5}},
    }


@pytest.mark.parametrize("variant,configuration,arm", itertools.product(
    ("clean", "missing", "conflicting"), ("B1", "B2", "B3", "B4"),
    ("with_dt", "without_dt")))
def test_initial_24_arm_source_selection_has_no_scenario_dependency(
    variant, configuration, arm,
):
    if configuration in ("B1", "B2"):
        doc = document(with_dt=arm == "with_dt")
        result = exposed_tools(document=doc, role=None, allowed_tools=TOOLS)
        assert result.force_alias == ("tool_0" if arm == "with_dt" else "tool_1")


def test_exact_same_sop_id_attempt_does_not_repeat_after_state_version_bump():
    doc = document(with_dt=False, events=[attempted("source.sop.evaluate", "sop-main")])
    exposure = exposed_tools(document=doc, role=None, allowed_tools=TOOLS)
    assert "tool_1" not in exposure.aliases
    functions = constrain_source_resource_ids(document=doc, role=None, functions=FUNCTIONS,
                                               aliases=ALIASES)
    assert "tool_1" not in [value["name"] for value in functions]


def test_dt_then_sop_returns_to_model_without_repeating_prior_read():
    doc = document(with_dt=True, events=[attempted("source.dt.retrieve", "dt-location")])
    assert exposed_tools(document=doc, role=None, allowed_tools=TOOLS).force_alias == "tool_1"
    doc["within_run_tool_transcript"].append(attempted("source.sop.evaluate", "sop-main"))
    result = exposed_tools(document=doc, role=None, allowed_tools=TOOLS)
    assert result.force_alias is None
    assert "tool_0" not in result.aliases and "tool_1" not in result.aliases


def test_multiple_sop_source_ids_remain_independently_selectable():
    doc = document(with_dt=False, events=[attempted("source.sop.evaluate", "sop-a")])
    doc["reasoning_input"]["source_resources"]["sop"] = ["sop-a", "sop-b"]
    functions = constrain_source_resource_ids(document=doc, role=None, functions=FUNCTIONS,
                                               aliases=ALIASES)
    sop = next(f for f in functions if f["name"] == "tool_1")
    assert sop["parametersJsonSchema"]["properties"]["resource_id"]["enum"] == ["sop-b"]


def test_denied_source_is_not_automatically_retried():
    doc = document(with_dt=False, events=[attempted("source.sop.evaluate", "sop-main", "DENIED")])
    assert "tool_1" not in exposed_tools(document=doc, role=None, allowed_tools=TOOLS).aliases


def test_application_update_without_source_tool_is_not_misread():
    doc = document(with_dt=True, events=[{"application_update": {"after": {"state_version": 5}}}])
    assert exposed_tools(document=doc, role=None, allowed_tools=TOOLS).force_alias == "tool_0"


def test_malformed_attempt_fails_closed():
    doc = document(with_dt=True, events=[{"tool": {
        "name": "source.dt.retrieve", "arguments_json": "{invalid"}}])
    assert "tool_0" not in exposed_tools(document=doc, role=None, allowed_tools=TOOLS).aliases
