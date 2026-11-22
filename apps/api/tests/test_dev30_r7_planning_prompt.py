"""The new planning finish instruction is matched and old prompts are frozen."""

import pytest
from observed_native_fixtures import ROOT

from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_profile import (
    OPENAI_EXPLICIT_CITATION_ARRAYS_PROMPT,
    OPENAI_GROUNDED_PLANNING_PROMPT,
    OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT,
    load_profile,
    openai_defaults_template,
)
from incident_platform.experiments.observed_native_records import ObservedRoleConfiguration, ObservedSingleConfiguration
from incident_platform.experiments.role_configuration import freeze_role
from incident_platform.persistence.observed_role_records import (
    COPY_SOURCE_FINDINGS,
    COPY_STATE_MANDATORY_INFORMATION,
    EVIDENCE_GROUNDED_HANDOFF_GUIDANCE,
    EXACT_JSON_OBJECT_KEYS_GUIDANCE,
    EXACT_SOP_RESOURCE_GUIDANCE,
    EXPLICIT_CITATION_ARRAYS_GUIDANCE,
    GROUNDED_PLANNING_GUIDANCE,
    OBSERVED_PLANNING_FINISH_R8,
    OBSERVED_PLANNING_FINISH_R9,
    OBSERVED_PLANNING_FINISH_R10,
    OBSERVED_PLANNING_FINISH_R11,
    OBSERVED_SOP_SELECTION_R11,
    PLANNING_TERMINAL_PRECEDENCE_R11,
    is_installed_observed_role_profile,
    observed_roles,
    observed_roles_for_frozen,
)


def test_r8_freezes_exact_source_findings_and_state_need_mapping_on_both_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    template = openai_defaults_template(ROOT, "gpt-6-luna")
    assert template.role_profile_version == OBSERVED_PLANNING_FINISH_R8
    on, off = planner.build_observed_plans(ROOT, template)
    previous_roles = tuple(freeze_role(role) for role in observed_roles(contract_r5=True))
    r7_roles = tuple(freeze_role(role) for role in observed_roles(contract_r5=True, planning_finish_r7=True))
    assert is_installed_observed_role_profile(r7_roles)
    assert COPY_SOURCE_FINDINGS in template.single_agent_instructions
    assert COPY_STATE_MANDATORY_INFORMATION not in template.single_agent_instructions
    variants = []
    for arm in (on, off):
        b3 = next(config for config in arm.configs if config.configuration == "B3")
        assert isinstance(b3.configuration_specific, ObservedRoleConfiguration)
        roles = b3.configuration_specific.roles
        assert is_installed_observed_role_profile(roles)
        assert tuple(freeze_role(role) for role in observed_roles_for_frozen(roles)) == roles
        for current, previous in zip(roles, previous_roles, strict=True):
            if current.role_id != "planning":
                assert current == previous
                continue
            r7 = next(role for role in r7_roles if role.role_id == "planning")
            assert COPY_STATE_MANDATORY_INFORMATION not in r7.instructions
            assert current.instructions == (
                r7.instructions + COPY_SOURCE_FINDINGS + COPY_STATE_MANDATORY_INFORMATION
            )
            assert current.prompt.prompt_version == OBSERVED_PLANNING_FINISH_R8
            assert current.version == previous.version
            assert current.allowed_operations == previous.allowed_operations
            assert current.allowed_tools == previous.allowed_tools
            assert "proposals=[]" in previous.instructions and "proposals=[]" not in current.instructions
            assert "nonempty, grounded permitted proposals" in current.instructions
            assert "must emit one standalone structured_output@4.0.0" in current.instructions
            assert "not an empty role_response" in current.instructions
        variants.append(roles)
    assert variants[0] == variants[1]
    assert is_installed_observed_role_profile(previous_roles)


def test_grounded_single_agent_profile_is_opt_in_and_paired(monkeypatch: pytest.MonkeyPatch) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    original = openai_defaults_template(ROOT, "gpt-6-luna")
    selected = openai_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True)
    assert original.single_agent_prompt.prompt_version == "openai-defaults-r10"
    assert selected.single_agent_prompt.prompt_version == OPENAI_GROUNDED_PLANNING_PROMPT
    assert original.suite_id != selected.suite_id
    assert original.dt_on_batch_id != selected.dt_on_batch_id
    assert original.dt_off_batch_id != selected.dt_off_batch_id
    assert load_profile(selected.model_dump_json(), ROOT) == selected
    assert original.common_factors == selected.common_factors
    assert original.role_profile_version == selected.role_profile_version == OBSERVED_PLANNING_FINISH_R8
    assert original.fixed_policy == selected.fixed_policy
    assert original.adaptive_policy == selected.adaptive_policy
    assert selected.single_agent_instructions.startswith(original.single_agent_instructions)

    on, off = planner.build_observed_plans(ROOT, selected)
    for arm in (on, off):
        for baseline in ("B1", "B2"):
            config = next(c for c in arm.configs if c.configuration == baseline)
            single = config.configuration_specific
            assert isinstance(single, ObservedSingleConfiguration)
            assert single.prompt == selected.single_agent_prompt
            assert single.instructions == selected.single_agent_instructions
    instructions = selected.single_agent_instructions
    assert "authorized, delivered DT observation" in instructions
    assert "visible entity and relation IDs" in instructions
    assert "verified mapping is not confirmation" in instructions
    assert "state the concrete verification needed" in instructions
    assert "leave terminal.operator_decision_requested null" in instructions
    assert "authorized operator must make" in instructions


def test_r9_grounded_role_planning_is_opt_in_preserves_r8_and_excludes_pilot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    original = openai_defaults_template(ROOT, "gpt-6-luna")
    selected = openai_defaults_template(ROOT, "gpt-6-luna", grounded_role_planning=True)
    assert original.role_profile_version == OBSERVED_PLANNING_FINISH_R8
    assert selected.role_profile_version == OBSERVED_PLANNING_FINISH_R9
    assert selected.suite_id != original.suite_id
    assert selected.common_factors == original.common_factors
    assert selected.single_agent_prompt == original.single_agent_prompt
    assert selected.single_agent_instructions == original.single_agent_instructions
    assert load_profile(selected.model_dump_json(), ROOT) == selected
    with pytest.raises(ValueError, match="not available for the B4 pilot"):
        planner.apply_dev30_b4_pilot_scope(selected)

    r8 = tuple(freeze_role(role) for role in observed_roles(contract_r5=True, copy_source_findings_r8=True))
    variants = []
    for arm in planner.build_observed_plans(ROOT, selected):
        b3 = next(c for c in arm.configs if c.configuration == "B3").configuration_specific
        b4 = next(c for c in arm.configs if c.configuration == "B4").configuration_specific
        assert isinstance(b3, ObservedRoleConfiguration)
        assert isinstance(b4, ObservedRoleConfiguration)
        # No independent B4 profile change; an unused planned arm stays paired with B3.
        assert b3.roles == b4.roles
        assert is_installed_observed_role_profile(b3.roles)
        assert tuple(freeze_role(role) for role in observed_roles_for_frozen(b3.roles)) == b3.roles
        for current, previous in zip(b3.roles, r8, strict=True):
            if current.role_id != "planning":
                assert current == previous
            else:
                assert current.instructions == previous.instructions + GROUNDED_PLANNING_GUIDANCE
                assert current.prompt.prompt_version == OBSERVED_PLANNING_FINISH_R9
                assert current.allowed_tools == previous.allowed_tools
                assert current.allowed_operations == previous.allowed_operations
        variants.append(b3.roles)
    assert variants[0] == variants[1]


def test_explicit_citation_arrays_use_new_opt_in_planner_versions() -> None:
    grounded = openai_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True)
    selected = openai_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
                                        complete_citation_arrays=True)
    assert grounded.single_agent_prompt.prompt_version == OPENAI_GROUNDED_PLANNING_PROMPT
    assert grounded.role_profile_version == OBSERVED_PLANNING_FINISH_R9
    assert selected.single_agent_prompt.prompt_version == OPENAI_EXPLICIT_CITATION_ARRAYS_PROMPT
    assert selected.role_profile_version == OBSERVED_PLANNING_FINISH_R10
    assert selected.suite_id != grounded.suite_id
    assert selected.common_factors == grounded.common_factors
    appendix = EXPLICIT_CITATION_ARRAYS_GUIDANCE + EVIDENCE_GROUNDED_HANDOFF_GUIDANCE
    assert selected.single_agent_instructions == grounded.single_agent_instructions + appendix
    assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in grounded.single_agent_instructions
    assert load_profile(selected.model_dump_json(), ROOT) == selected
    old = observed_roles(contract_r5=True, grounded_planning_r9=True)
    new = observed_roles(contract_r5=True, explicit_citation_arrays_r10=True)
    for previous, current in zip(old, new, strict=True):
        if previous.role_id == "planning":
            assert current.instructions == previous.instructions + appendix
            assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in previous.instructions
            assert current.allowed_tools == previous.allowed_tools
            assert current.allowed_operations == previous.allowed_operations
        else:
            assert current == previous
            assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in current.instructions
    frozen = tuple(freeze_role(role) for role in new)
    assert is_installed_observed_role_profile(frozen)
    assert tuple(freeze_role(role) for role in observed_roles_for_frozen(frozen)) == frozen


@pytest.mark.parametrize(("direction", "guard"), (
    ("Use request_information when obtainable facts alone can safely unblock progress.",
     "unknown or unevaluated authority, and graph topology alone do not establish urgency"),
    ("Use human_handoff, name the decision the authorized operator must make",
     "delivered evidence and the applicable SOP establish a time-sensitive unresolved safety issue"),
))
def test_handoff_guidance_preserves_both_evidence_bound_decision_paths(direction: str, guard: str) -> None:
    assert direction in EVIDENCE_GROUNDED_HANDOFF_GUIDANCE
    assert guard in EVIDENCE_GROUNDED_HANDOFF_GUIDANCE
    assert "retain the specific missing facts as checks" in EVIDENCE_GROUNDED_HANDOFF_GUIDANCE


def test_output_schema_rejects_missing_dt_citation_array_but_accepts_empty() -> None:
    from test_observed_output import setup

    from incident_platform.experiments.observed_planning_diagnostics import planning_parse_rejection
    from incident_platform.output.loader import StructuredOutputValidationError
    from incident_platform.output.observed_model import ObservedStructuredOutput, parse_observed_output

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


def test_strict_output_and_sop_guidance_is_new_frozen_opt_in() -> None:
    r15 = openai_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
                                   complete_citation_arrays=True)
    selected = openai_defaults_template(ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
                                        complete_citation_arrays=True, strict_output_and_sop_selection=True)
    appendix = EXACT_JSON_OBJECT_KEYS_GUIDANCE + EXACT_SOP_RESOURCE_GUIDANCE
    assert r15.single_agent_prompt.prompt_version == OPENAI_EXPLICIT_CITATION_ARRAYS_PROMPT
    assert r15.role_profile_version == OBSERVED_PLANNING_FINISH_R10
    assert selected.single_agent_prompt.prompt_version == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT
    assert selected.role_profile_version == OBSERVED_PLANNING_FINISH_R11
    assert selected.suite_id != r15.suite_id
    assert selected.common_factors == r15.common_factors
    assert selected.single_agent_instructions == r15.single_agent_instructions + appendix
    assert load_profile(selected.model_dump_json(), ROOT) == selected

    old = observed_roles(contract_r5=True, explicit_citation_arrays_r10=True)
    new = observed_roles(contract_r5=True, strict_output_and_sop_r11=True)
    for previous, current in zip(old, new, strict=True):
        assert current.allowed_tools == previous.allowed_tools
        assert current.allowed_operations == previous.allowed_operations
        if current.role_id == "planning":
            assert current.prompt.prompt_version == OBSERVED_PLANNING_FINISH_R11
            assert current.instructions == (
                previous.instructions.replace(
                    "lack of evidence requires clarification.", "do not propose unsupported actions.",
                ).replace(
                    "If the available evidence really requires clarification, finish with "
                    "recommended_decision=request_information and terminal=information_required, "
                    "preserving the supplied unresolved observations and their references.", "",
                ).replace(EVIDENCE_GROUNDED_HANDOFF_GUIDANCE, "")
                + PLANNING_TERMINAL_PRECEDENCE_R11 + appendix
            )
        elif current.role_id == "sop_context_retrieval":
            assert current.prompt.prompt_version == OBSERVED_SOP_SELECTION_R11
            assert current.instructions == previous.instructions + EXACT_SOP_RESOURCE_GUIDANCE
        else:
            assert current == previous
    frozen = tuple(freeze_role(role) for role in new)
    assert is_installed_observed_role_profile(frozen)
    assert tuple(freeze_role(role) for role in observed_roles_for_frozen(frozen)) == frozen


def test_r11_planner_uses_one_decision_rule_and_preserves_review_guardrails() -> None:
    plans = [
        next(role for role in observed_roles(contract_r5=True, **revision) if role.role_id == "planning")
        for revision in ({"explicit_citation_arrays_r10": True}, {"strict_output_and_sop_r11": True})
    ]
    old, new = plans
    assert "lack of evidence requires clarification." in old.instructions
    assert "If the available evidence really requires clarification" in old.instructions
    assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE in old.instructions
    assert "lack of evidence requires clarification." not in new.instructions
    assert "If the available evidence really requires clarification" not in new.instructions
    assert EVIDENCE_GROUNDED_HANDOFF_GUIDANCE not in new.instructions
    policy = PLANNING_TERMINAL_PRECEDENCE_R11
    assert new.instructions.count(policy) == 1
    assert policy.index("independent review need is supported") < policy.index("Otherwise, use request_information")
    assert "specific obtainable facts alone can safely unblock progress" in policy
    assert "without an authorized decision" in policy
    assert "This requests review, not action or approval" in policy
    assert "never infer urgency, authority, or permission from missing facts, unknown authority, or topology alone" in policy
    assert new.allowed_operations == old.allowed_operations
    assert new.allowed_tools == old.allowed_tools
    assert new.state_fields == old.state_fields
