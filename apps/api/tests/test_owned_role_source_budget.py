"""B3 and B4 owned source-budget tests; never inspect scenario labels."""
import pytest
from incident_platform.persistence.owned_role_source_budget import project_role_source_budget as project


@pytest.mark.parametrize("role_id", ("situation_assessment", "evidence_checking", "planning", "verification"))
def test_b3_non_retrieval_roles_expose_no_tools(role_id: str) -> None:
    actual = project(role_id=role_id, max_agent_calls=16, provider_calls=2,
                     max_tool_rounds=8, consumed_tool_rounds=0, retrieval_only=True)
    assert actual == {"remaining_model_calls": 14, "maximum_tool_rounds": 0,
                      "consumed_tool_rounds": 0}


def test_b3_retrieval_uses_actual_owned_round_counter() -> None:
    actual = project(role_id="sop_context_retrieval", max_agent_calls=16,
                     provider_calls=4, max_tool_rounds=8, consumed_tool_rounds=1,
                     retrieval_only=True)
    assert actual == {"remaining_model_calls": 12, "maximum_tool_rounds": 8,
                      "consumed_tool_rounds": 1}


def test_b4_preserves_parent_capped_budget() -> None:
    actual = project(role_id="planning", max_agent_calls=12,
                     provider_calls=2, max_tool_rounds=0, consumed_tool_rounds=0,
                     retrieval_only=False)
    assert actual["maximum_tool_rounds"] == 0


@pytest.mark.parametrize("changes", (
    {"max_agent_calls": 0},
    {"provider_calls": 16},
    {"consumed_tool_rounds": 9},
    {"max_tool_rounds": -1},
    {"provider_calls": True},
    {"consumed_tool_rounds": 1},
))
def test_fails_closed_on_invalid_or_unowned_source_rounds(changes: dict) -> None:
    options = dict(role_id="planning", max_agent_calls=16, provider_calls=0,
                   max_tool_rounds=8, consumed_tool_rounds=0, retrieval_only=True)
    options.update(changes)
    with pytest.raises(ValueError):
        project(**options)
