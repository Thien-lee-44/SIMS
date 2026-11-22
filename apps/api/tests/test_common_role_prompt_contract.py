"""Regression checks for output3 role response instructions (offline only)."""

from incident_platform.agents.common_roles import common_roles


def test_common_roles_request_complete_json_without_invented_state() -> None:
    roles = common_roles()
    assert len(roles) == 5
    for role in roles:
        instructions = role.instructions
        assert "single JSON object without Markdown fences" in instructions
        assert "Return every required response field" in instructions
        assert "Never invent State changes" in instructions
        assert "proposals=[]" in instructions
        assert "Preserve unknown or contradictory source facts" in instructions


def test_common_roles_keep_verification_and_planning_separate() -> None:
    roles = {role.role_id: role for role in common_roles()}
    assert "Only planning may emit an incident_semantic_payload" in roles["planning"].instructions
    assert "Only verification may emit judgments" in roles["verification"].instructions
    assert "Use proposals=[] and payload=null" in roles["verification"].instructions


def test_source_grounded_decision_guidance_does_not_overgrant_authority() -> None:
    roles = common_roles()
    for role in roles:
        assert "A later human review of a non-operational draft" in role.instructions
        assert "When mandatory evidence is absent or contradictory" in role.instructions
        assert "reserve human_handoff for an actual operator decision" in role.instructions
        assert "Never treat a draft recommendation as equipment actuation" in role.instructions
