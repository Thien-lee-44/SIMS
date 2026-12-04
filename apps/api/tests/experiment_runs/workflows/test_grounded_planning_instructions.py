"""Check that each planning choice uses the expected instructions."""

import pytest
from workflow_plan_setup import ROOT

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.agents.role_settings import get_role_settings
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.comparison_profile import (
    OPENAI_EXPLICIT_CITATION_ARRAYS_PROMPT,
    OPENAI_GROUNDED_PLANNING_PROMPT,
    OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT,
    load_profile,
    make_responses_defaults_template,
)
from incident_platform.experiments.inputs.settings import (
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
)
from incident_platform.output.model import OutputKind
from incident_platform.persistence.roles.source_role_records import (
    COPY_SOURCE_FINDINGS,
    COPY_STATE_MANDATORY_INFORMATION,
    EVIDENCE_GROUNDED_HANDOFF_GUIDANCE,
    EXACT_JSON_OBJECT_KEYS_GUIDANCE,
    EXACT_SOP_RESOURCE_GUIDANCE,
    EXPLICIT_CITATION_ARRAYS_GUIDANCE,
    GROUNDED_PLANNING_GUIDANCE,
    PLANNING_CITATION_ARRAYS_PROMPT,
    PLANNING_COPY_FINDINGS_PROMPT,
    PLANNING_HANDOFF_RULES,
    PLANNING_LOCATION_CITATION_PROMPT,
    PLANNING_STRICT_REPLY_PROMPT,
    SOP_RESOURCE_ID_PROMPT,
    is_installed_observed_role_profile,
    observed_roles,
    roles_for_saved_settings,
)


def test_planning_keeps_source_findings_and_state_needs_in_both_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    template = make_responses_defaults_template(ROOT, "gpt-6-luna")
    assert template.planning_instruction_set == PLANNING_COPY_FINDINGS_PROMPT
    on, off = planner.build_observed_plans(ROOT, template)
    previous_roles = tuple(get_role_settings(role) for role in observed_roles(require_state_binding=True))
    roles_with_required_state = tuple(get_role_settings(role) for role in observed_roles(require_state_binding=True, require_final_output=True))
    assert is_installed_observed_role_profile(roles_with_required_state)
    assert COPY_SOURCE_FINDINGS in template.single_agent_instructions
    assert COPY_STATE_MANDATORY_INFORMATION not in template.single_agent_instructions
    variants = []
    for arm in (on, off):
        b3 = next(config for config in arm.configs if config.configuration == B3)
        assert isinstance(b3.configuration_specific, ObservedRoleConfiguration)
        roles = b3.configuration_specific.roles
        assert is_installed_observed_role_profile(roles)
        assert tuple(get_role_settings(role) for role in roles_for_saved_settings(roles)) == roles
        for current, previous in zip(roles, previous_roles, strict=True):
            if current.role_id != ROLE_PLANNING:
                assert current == previous
                continue
            planning_role = next(role for role in roles_with_required_state if role.role_id == ROLE_PLANNING)
            assert COPY_STATE_MANDATORY_INFORMATION not in planning_role.instructions
            assert current.instructions == (
                planning_role.instructions + COPY_SOURCE_FINDINGS + COPY_STATE_MANDATORY_INFORMATION
            )
            assert current.prompt.instruction_set == PLANNING_COPY_FINDINGS_PROMPT
            assert current.version == previous.version
            assert current.allowed_operations == previous.allowed_operations
            assert current.allowed_tools == previous.allowed_tools
            assert "proposals=[]" in previous.instructions and "proposals=[]" not in current.instructions
            assert "with at least one supported proposal" in current.instructions
            assert f"must emit one {OutputKind.WITH_SOURCE_FINDINGS}" in current.instructions
            assert "not an empty role_response" in current.instructions
        variants.append(roles)
    assert variants[0] == variants[1]
    assert is_installed_observed_role_profile(previous_roles)


def test_grounded_single_agent_profile_is_opt_in_and_paired(monkeypatch: pytest.MonkeyPatch) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    original = make_responses_defaults_template(ROOT, "gpt-6-luna")
    selected = make_responses_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True)
    assert original.single_agent_prompt.instruction_set == "copy-source-findings"
    assert selected.single_agent_prompt.instruction_set == OPENAI_GROUNDED_PLANNING_PROMPT
    assert original.suite_id != selected.suite_id
    assert original.dt_on_batch_id != selected.dt_on_batch_id
    assert original.dt_off_batch_id != selected.dt_off_batch_id
    assert load_profile(selected.model_dump_json(), ROOT) == selected
    assert original.common_factors == selected.common_factors
    assert original.planning_instruction_set == selected.planning_instruction_set == PLANNING_COPY_FINDINGS_PROMPT
    assert original.fixed_policy == selected.fixed_policy
    assert original.adaptive_policy == selected.adaptive_policy
    assert selected.single_agent_instructions.startswith(original.single_agent_instructions)

    on, off = planner.build_observed_plans(ROOT, selected)
    for arm in (on, off):
        for baseline in (B1, B2):
            config = next(c for c in arm.configs if c.configuration == baseline)
            single = config.configuration_specific
            assert isinstance(single, ObservedSingleConfiguration)
            assert single.prompt == selected.single_agent_prompt
            assert single.instructions == selected.single_agent_instructions
    instructions = selected.single_agent_instructions
    assert "Digital Twin result supplied to the role" in instructions
    assert "visible entity and relation IDs" in instructions
    assert "verified mapping is not confirmation" in instructions
    assert "state the concrete verification needed" in instructions
    assert "leave outcome.operator_decision_requested null" in instructions
    assert "authorized operator must make" in instructions


def test_grounded_planning_changes_only_the_opt_in_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    original = make_responses_defaults_template(ROOT, "gpt-6-luna")
    selected = make_responses_defaults_template(ROOT, "gpt-6-luna", grounded_role_planning=True)
    assert original.planning_instruction_set == PLANNING_COPY_FINDINGS_PROMPT
    assert selected.planning_instruction_set == PLANNING_LOCATION_CITATION_PROMPT
    assert selected.suite_id != original.suite_id
    assert selected.common_factors == original.common_factors
    assert selected.single_agent_prompt == original.single_agent_prompt
    assert selected.single_agent_instructions == original.single_agent_instructions
    assert load_profile(selected.model_dump_json(), ROOT) == selected
    with pytest.raises(ValueError, match="B4 case checks use the standard planning rules"):
        planner.select_b4_check_cases(selected)

    roles_with_source_findings = tuple(get_role_settings(role) for role in observed_roles(require_state_binding=True, copy_source_findings=True))
    variants = []
    for arm in planner.build_observed_plans(ROOT, selected):
        b3 = next(c for c in arm.configs if c.configuration == B3).configuration_specific
        b4 = next(c for c in arm.configs if c.configuration == B4).configuration_specific
        assert isinstance(b3, ObservedRoleConfiguration)
        assert isinstance(b4, ObservedRoleConfiguration)
        # No independent B4 profile change; an unused planned arm stays paired with B3.
        assert b3.roles == b4.roles
        assert is_installed_observed_role_profile(b3.roles)
        assert tuple(get_role_settings(role) for role in roles_for_saved_settings(b3.roles)) == b3.roles
        for current, previous in zip(b3.roles, roles_with_source_findings, strict=True):
            if current.role_id != ROLE_PLANNING:
                assert current == previous
            else:
                assert current.instructions == previous.instructions + GROUNDED_PLANNING_GUIDANCE
                assert current.prompt.instruction_set == PLANNING_LOCATION_CITATION_PROMPT
                assert current.allowed_tools == previous.allowed_tools
                assert current.allowed_operations == previous.allowed_operations
        variants.append(b3.roles)
    assert variants[0] == variants[1]


def test_planner_uses_the_instructions_for_citation_lists() -> None:
    grounded = make_responses_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True)
    selected = make_responses_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
                                        complete_citation_arrays=True)
    assert grounded.single_agent_prompt.instruction_set == OPENAI_GROUNDED_PLANNING_PROMPT
    assert grounded.planning_instruction_set == PLANNING_LOCATION_CITATION_PROMPT
    assert selected.single_agent_prompt.instruction_set == OPENAI_EXPLICIT_CITATION_ARRAYS_PROMPT
    assert selected.planning_instruction_set == PLANNING_CITATION_ARRAYS_PROMPT
    assert selected.suite_id != grounded.suite_id
    assert selected.common_factors == grounded.common_factors
    appendix = EXPLICIT_CITATION_ARRAYS_GUIDANCE + EVIDENCE_GROUNDED_HANDOFF_GUIDANCE
    assert selected.single_agent_instructions == grounded.single_agent_instructions + appendix
    assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in grounded.single_agent_instructions
    assert load_profile(selected.model_dump_json(), ROOT) == selected
    old = observed_roles(require_state_binding=True, require_location_sources=True)
    new = observed_roles(require_state_binding=True, require_citation_arrays=True)
    for previous, current in zip(old, new, strict=True):
        if previous.role_id == ROLE_PLANNING:
            assert current.instructions == previous.instructions + appendix
            assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in previous.instructions
            assert current.allowed_tools == previous.allowed_tools
            assert current.allowed_operations == previous.allowed_operations
        else:
            assert current == previous
            assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in current.instructions
    role_settings = tuple(get_role_settings(role) for role in new)
    assert is_installed_observed_role_profile(role_settings)
    assert tuple(get_role_settings(role) for role in roles_for_saved_settings(role_settings)) == role_settings


@pytest.mark.parametrize(("direction", "guard"), (
    ("Use request_information when obtainable facts alone can safely unblock progress.",
     "unknown or unevaluated authority, and graph topology alone do not establish urgency"),
    ("use human_handoff. Name the decision the operator must make",
     "delivered evidence and the applicable SOP establish a time-sensitive unresolved safety issue"),
))
def test_handoff_rules_cover_both_decisions_supported_by_evidence(direction: str, guard: str) -> None:
    assert direction in EVIDENCE_GROUNDED_HANDOFF_GUIDANCE
    assert guard in EVIDENCE_GROUNDED_HANDOFF_GUIDANCE
    assert "keep the specific missing facts as checks" in EVIDENCE_GROUNDED_HANDOFF_GUIDANCE


def test_output_schema_rejects_missing_dt_citation_array_but_accepts_empty() -> None:
    from test_run_output_source_checks import setup

    from incident_platform.experiments.runs.plan_errors import planning_parse_rejection
    from incident_platform.output.loader import StructuredOutputValidationError
    from incident_platform.output.output_with_source_findings import (
        ObservedStructuredOutput,
        parse_observed_output,
    )

    candidate, _, _, _ = setup(raw=False)
    assert "digital_twin_refs" in ObservedStructuredOutput.model_json_schema()["$defs"]["ObservedClaim"]["required"]
    claim = candidate["assessment"]["claims"][0]
    del claim["digital_twin_refs"]
    with pytest.raises(StructuredOutputValidationError) as rejected:
        parse_observed_output(candidate)
    assert planning_parse_rejection(rejected.value) == {
        "reason": "schema_missing_field", "path": ["assessment", "claims", "<index>", "digital_twin_refs"],
    }
    claim["digital_twin_refs"] = []
    assert parse_observed_output(candidate).assessment.claims[0].digital_twin_refs == ()


def test_opt_in_changes_output_and_sop_rules_without_changing_prior_settings() -> None:
    planning_settings = make_responses_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
                                   complete_citation_arrays=True)
    selected = make_responses_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
                                        complete_citation_arrays=True, strict_output_and_sop_selection=True)
    appendix = EXACT_JSON_OBJECT_KEYS_GUIDANCE + EXACT_SOP_RESOURCE_GUIDANCE
    assert planning_settings.single_agent_prompt.instruction_set == OPENAI_EXPLICIT_CITATION_ARRAYS_PROMPT
    assert planning_settings.planning_instruction_set == PLANNING_CITATION_ARRAYS_PROMPT
    assert selected.single_agent_prompt.instruction_set == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT
    assert selected.planning_instruction_set == PLANNING_STRICT_REPLY_PROMPT
    assert selected.suite_id != planning_settings.suite_id
    assert selected.common_factors == planning_settings.common_factors
    assert selected.single_agent_instructions == planning_settings.single_agent_instructions + appendix
    assert load_profile(selected.model_dump_json(), ROOT) == selected

    old = observed_roles(require_state_binding=True, require_citation_arrays=True)
    new = observed_roles(require_state_binding=True, check_reply_and_sop_id=True)
    for previous, current in zip(old, new, strict=True):
        assert current.allowed_tools == previous.allowed_tools
        assert current.allowed_operations == previous.allowed_operations
        if current.role_id == ROLE_PLANNING:
            assert current.prompt.instruction_set == PLANNING_STRICT_REPLY_PROMPT
            assert current.instructions == (
                previous.instructions.replace(
                    "lack of evidence requires clarification.", "do not propose unsupported actions.",
                ).replace(
                    "If the available evidence really requires clarification, finish with "
                    "recommended_decision=request_information and outcome.status=information_required, "
                    "keeping the supplied unresolved observations and their references.", "",
                ).replace(EVIDENCE_GROUNDED_HANDOFF_GUIDANCE, "")
                + PLANNING_HANDOFF_RULES + appendix
            )
        elif current.role_id == ROLE_SOP_CONTEXT_RETRIEVAL:
            assert current.prompt.instruction_set == SOP_RESOURCE_ID_PROMPT
            assert current.instructions == previous.instructions + EXACT_SOP_RESOURCE_GUIDANCE
        else:
            assert current == previous
    role_settings = tuple(get_role_settings(role) for role in new)
    assert is_installed_observed_role_profile(role_settings)
    assert tuple(get_role_settings(role) for role in roles_for_saved_settings(role_settings)) == role_settings


def test_planner_asks_for_review_before_more_facts_when_required() -> None:
    plans = [
        next(role for role in observed_roles(require_state_binding=True, **revision) if role.role_id == ROLE_PLANNING)
        for revision in ({"require_citation_arrays": True}, {"check_reply_and_sop_id": True})
    ]
    old, new = plans
    assert "lack of evidence requires clarification." in old.instructions
    assert "If the available evidence really requires clarification" in old.instructions
    assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE in old.instructions
    assert "lack of evidence requires clarification." not in new.instructions
    assert "If the available evidence really requires clarification" not in new.instructions
    assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in new.instructions
    policy = PLANNING_HANDOFF_RULES
    assert new.instructions.count(policy) == 1
    assert policy.index("independent review need is supported") < policy.index("Otherwise, use request_information")
    assert "specific obtainable facts alone can safely unblock progress" in policy
    assert "without an authorized decision" in policy
    assert "This requests review, not action or approval" in policy
    assert "never infer urgency, authority, or permission from missing facts, unknown authority, or topology alone" in policy
    assert new.allowed_operations == old.allowed_operations
    assert new.allowed_tools == old.allowed_tools
    assert new.state_fields == old.state_fields
