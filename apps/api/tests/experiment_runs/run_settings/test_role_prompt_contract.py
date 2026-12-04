"""Check reply instructions for each role."""

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.roles import role_definition
from incident_platform.agents.source_roles import build_source_roles
from incident_platform.output.model import OutputKind


def test_common_roles_request_complete_json_without_invented_state() -> None:
    roles = build_source_roles()
    assert len(roles) == 5
    for role in roles:
        instructions = role.instructions
        assert "single JSON object without Markdown fences" in instructions
        assert "Return every required response field" in instructions
        assert "Never invent State changes" in instructions
        assert "proposals=[]" in instructions
        assert "Keep unknown or contradictory source facts" in instructions


def test_common_roles_keep_verification_and_planning_separate() -> None:
    roles = {role.role_id: role for role in build_source_roles()}
    assert "Only planning may send an incident_semantic_payload in payload." in roles[ROLE_PLANNING].instructions
    assert "Only verification may emit claim checks" in roles[ROLE_VERIFICATION].instructions
    assert "Use proposals=[] and payload=null" in roles[ROLE_VERIFICATION].instructions


def test_source_grounded_decision_guidance_does_not_overgrant_authority() -> None:
    roles = build_source_roles()
    for role in roles:
        assert "A later human review of a non-operational draft" in role.instructions
        assert "When mandatory evidence is absent or contradictory" in role.instructions
        assert "reserve human_handoff for an actual operator decision" in role.instructions
        assert "Never treat a draft recommendation as equipment actuation" in role.instructions


def test_planning_uses_the_supplied_state_to_plan_or_return_output() -> None:
    instructions = role_definition("planning").instructions
    assert "Propose an ordered plan using the incident state supplied for this call." in instructions
    assert "A recommendation proposed in the incident state must stay uncertain." in instructions
    assert (
        f"Return a {OutputKind.STATE} output only when the same reply proposes no state changes."
        in instructions
    )
    assert "The output must refer to that exact incident state." in instructions
