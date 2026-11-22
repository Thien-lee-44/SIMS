"""Transport admission tests; no live provider or application source authority."""

from itertools import product

import pytest

from incident_platform.inference.source_transport_policy import exposed_tools

TOOLS = (("source.dt.retrieve", "1.0.0"), ("source.sop.evaluate", "1.0.0"),
         ("source.sop.missing", "1.0.0"))


def _doc(*, role: str | None, dt: bool, consumed: int = 0,
         max_rounds: int = 8, eval_state: int | None = None,
         state: int = 2, contexts: list | None = None) -> dict:
    if role is None:
        return {"current_source_scope": {"scope_version": "current-source-scope-r1", "digital_twin_contexts": []},
                "within_run_tool_transcript": [], "available_sop_steps": []}
    result = {
        "owned_role_budget": {"remaining_model_calls": 16,
                              "maximum_tool_rounds": max_rounds,
                              "consumed_tool_rounds": consumed},
        "source_resources": {"sop": ["sop-main"], "dt": ["dt-location"] if dt else []},
        "source_material": {
            "selection": {"state": {"state_version": state}},
            "contexts": [] if contexts is None else contexts,
            "sops": [{"sop_id": "generic-sop", "sop_data_version": "r1"}],
            "evaluations": [] if eval_state is None else [{
                "input": {"state": {"state_version": eval_state},
                          "sop_sources": [{"sop_id": "generic-sop", "sop_data_version": "r1"}]},
            }],
        },
    }
    return result


@pytest.mark.parametrize("variant,config,arm", product(
    ("clean", "missing", "conflicting"), ("B1", "B2", "B3", "B4"),
    ("with_dt", "without_dt")))
def test_24_pair_matrix_does_not_inspect_scenario_label(variant: str, config: str, arm: str) -> None:
    role = None if config in ("B1", "B2") else "sop_context_retrieval"
    doc = _doc(role=role, dt=arm == "with_dt")
    if config == "B3":
        doc.pop("owned_role_budget")  # legacy B3 has no exact per-role budget
    if role is None:
        doc["reasoning_input"] = {"source_resources": {"dt": ["dt-location"] if arm == "with_dt" else [], "sop": ["sop-main"]}}
    exposure = exposed_tools(document=doc, role=role, allowed_tools=TOOLS)
    if config == "B3":
        assert exposure.force_alias is None
    else:
        assert exposure.force_alias == ("tool_0" if arm == "with_dt" else "tool_1")
    assert all(alias in ("tool_0", "tool_1", "tool_2") for alias in exposure.aliases)


@pytest.mark.parametrize("arm", (False, True))
def test_after_current_sop_evaluation_only_missing_dt_can_be_fetched(arm: bool) -> None:
    doc = _doc(role="sop_context_retrieval", dt=arm, consumed=1, eval_state=2)
    exposure = exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS)
    assert exposure.aliases == ()
    assert exposure.force_alias is None


def test_retrieved_dt_does_not_trigger_repeat() -> None:
    doc = _doc(role="sop_context_retrieval", dt=True, consumed=2, eval_state=2,
               contexts=[{"context_id": "observed-context"}])
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS).aliases == ()


def test_no_duplicate_dt_retries_after_empty_response() -> None:
    doc = _doc(role="sop_context_retrieval", dt=True, consumed=2, eval_state=2)
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS).aliases == ()


@pytest.mark.parametrize("role", ("planning", "evidence_checking", "situation_assessment"))
def test_no_tool_authority_for_roles_with_zero_tool_budget(role: str) -> None:
    doc = _doc(role=role, dt=True, max_rounds=0)
    assert exposed_tools(document=doc, role=role, allowed_tools=TOOLS).aliases == ()


def test_no_retry_of_denied_source_tool() -> None:
    doc = _doc(role="sop_context_retrieval", dt=True)
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS,
                         has_source_denial=True).aliases == ()


@pytest.mark.parametrize("override", [
    {"consumed_tool_rounds": 8}, {"maximum_tool_rounds": 0},
    {"remaining_model_calls": 0}, {"maximum_tool_rounds": "8"},
    {"consumed_tool_rounds": -1}, {"consumed_tool_rounds": True},
])
def test_invalid_or_exhausted_budgets_fail_closed(override: dict) -> None:
    doc = _doc(role="sop_context_retrieval", dt=True)
    doc["owned_role_budget"].update(override)
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS).aliases == ()


def test_stale_sop_evaluation_never_counts_as_current() -> None:
    doc = _doc(role="sop_context_retrieval", dt=False, consumed=1,
               eval_state=1, state=2)
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS).aliases == ()


def test_no_allowed_tool_never_constructs_tool_alias() -> None:
    doc = _doc(role="sop_context_retrieval", dt=True)
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=()).aliases == ()


def test_unexpected_sop_identity_requires_new_evaluation() -> None:
    doc = _doc(role="sop_context_retrieval", dt=False, consumed=1, eval_state=2)
    doc["source_material"]["sops"].append({"sop_id": "another-sop", "sop_data_version": "r1"})
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS).aliases == ()


def test_single_agent_dt_arm_does_not_fetch_dt_after_sop_out_of_order() -> None:
    doc = _doc(role=None, dt=True)
    doc["reasoning_input"] = {"source_resources": {"dt": ["dt-location"], "sop": ["sop-main"]}}
    doc["within_run_tool_transcript"] = [{
        "tool": {"name": "source.sop.evaluate", "arguments_json": '{"resource_id":"sop-main"}'},
        "result": {"artifact": {"schema_id": "sop_evaluation"}}, "error_code": None,
    }]
    exposure = exposed_tools(document=doc, role=None, allowed_tools=TOOLS)
    assert exposure.force_alias is None  # SOP already evaluated; do not post-hoc retrofit DT.


def test_single_agent_no_dt_repeat_after_attempt() -> None:
    doc = _doc(role=None, dt=True)
    doc["reasoning_input"] = {"source_resources": {"dt": ["dt-location"], "sop": ["sop-main"]}}
    doc["within_run_tool_transcript"] = [
        {"tool": {"name": "source.sop.evaluate"}, "result": {"artifact": {}}, "error_code": None},
        {"tool": {"name": "source.dt.retrieve", "arguments_json": '{"resource_id":"dt-location"}'},
         "error_code": "DENIED"},
    ]
    assert exposed_tools(document=doc, role=None, allowed_tools=TOOLS).force_alias is None


def test_single_agent_does_not_force_dt_without_successful_sop() -> None:
    doc = _doc(role=None, dt=True)
    doc["reasoning_input"] = {"source_resources": {"dt": ["dt-location"]}}
    doc["within_run_tool_transcript"] = [{"tool": {"name": "source.sop.evaluate"},
                                            "error_code": "PERMISSION_DENIED", "result": None}]
    assert exposed_tools(document=doc, role=None, allowed_tools=TOOLS).force_alias is None


def test_b4_sop_evaluation_waits_for_first_dt_attempt() -> None:
    doc = _doc(role="sop_context_retrieval", dt=True, consumed=1)
    exposure = exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS)
    assert exposure.aliases == ("tool_1",)
    assert exposure.force_alias == "tool_1"


def test_b4_without_dt_evaluates_sop_first() -> None:
    doc = _doc(role="sop_context_retrieval", dt=False, consumed=0)
    exposure = exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS)
    assert exposure.aliases == ("tool_1",)
    assert exposure.force_alias == "tool_1"


def test_b1_b2_read_dt_before_sop_even_if_irrelevant() -> None:
    doc = _doc(role=None, dt=True)
    doc["reasoning_input"] = {"source_resources": {"dt": ["dt-location"], "sop": ["sop-main"]}}
    assert exposed_tools(document=doc, role=None, allowed_tools=TOOLS).force_alias == "tool_0"
    doc["within_run_tool_transcript"] = [{"tool": {"name": "source.dt.retrieve",
        "arguments_json": '{"resource_id":"dt-location"}'}, "result": {"context": {}}, "error_code": None}]
    assert exposed_tools(document=doc, role=None, allowed_tools=TOOLS).force_alias == "tool_1"


def test_sop_evaluation_without_current_dt_context_is_not_complete() -> None:
    doc = _doc(role="sop_context_retrieval", dt=True, consumed=2, eval_state=2,
               contexts=[{"context_id": "context-current"}])
    assert exposed_tools(document=doc, role="sop_context_retrieval", allowed_tools=TOOLS).aliases == ()
    # Already used the authorized attempts: must not falsely claim coverage
    # or retry an evaluator with no round budget remaining.
    from incident_platform.inference.source_transport_policy import _complete_current_sop
    assert not _complete_current_sop(doc)
    doc["source_material"]["evaluations"][0]["input"]["dt_contexts"] = [{"context_id": "context-current"}]
    assert _complete_current_sop(doc)
