"""Exact common config identity, declared role compatibility and producer capability."""

from datetime import datetime

import pytest
from pydantic import ValidationError
from tool_call_test_setup import configured

from incident_platform.agents.role_settings import get_role_settings
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import RUN_ROLES_IN_FIXED_ORDER, FixedWorkflowPolicy
from incident_platform.contracts.baselines import B1, B2, B3
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_INCIDENT_STATE
from incident_platform.experiments.inputs.role_settings import load_five_role_settings_json
from incident_platform.experiments.inputs.tool_run_hashes import (
    check_tool_run_hashes,
    hash_tool_comparison_settings,
    hash_tool_run_config,
)
from incident_platform.experiments.storage.output_run_records import (
    SourceToolRunSettings,
    load_source_tool_settings_json,
    require_single_agent_producer,
)
from incident_platform.experiments.storage.paired_records import load_raw_and_state_settings_json
from incident_platform.experiments.storage.run_records import ExperimentRecordError, FactorReference


def test_b1_b2_common_effective_values_match_without_hiding_representation() -> None:
    b1, source = configured(B1)
    b2, _ = configured(B2)
    assert b1.comparison_inputs_hash == b2.comparison_inputs_hash
    assert b1.config_hash != b2.config_hash
    assert b1.configuration_specific.instructions == b2.configuration_specific.instructions
    assert b1.configuration_specific.prompt == b2.configuration_specific.prompt
    for config in (b1, b2):
        assert load_source_tool_settings_json(config.model_dump_json()) == config
        assert not hasattr(config, "schema_version")
        check_tool_run_hashes(config, source, replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin))
        assert require_single_agent_producer(config) == config.configuration_specific
        with pytest.raises(ExperimentRecordError) as rejected:
            load_raw_and_state_settings_json(config.model_dump_json())
        assert any(issue.loc == ('schema_id',) and issue.code == 'literal_error'
                   for issue in rejected.value.violations)
        with pytest.raises(ArtifactRejectedError):
            load_five_role_settings_json(config.model_dump_json())


def test_config_hash_changes_for_actual_prompt_and_common_resource_changes() -> None:
    config, source = configured()
    for path in ("prompt", "tool_budget"):
        document = config.model_dump(mode="json")
        if path == "prompt":
            document["configuration_specific"]["instructions"] += " Changed."
        else:
            document["common_factors"]["resources"]["max_calls"] += 1
        changed = SourceToolRunSettings.model_validate(document)
        assert hash_tool_run_config(changed) != config.config_hash
        assert (hash_tool_comparison_settings(changed) != config.comparison_inputs_hash) == (path == "tool_budget")
        with pytest.raises(ValueError, match="tool settings hash differs"):
            check_tool_run_hashes(changed, source, replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin))


def test_single_agent_settings_reject_fixed_role_execution() -> None:
    config, _ = configured(B2)
    document = config.model_dump(mode="json")
    roles = []
    for role in ROLE_SET:
        value = get_role_settings(role).model_dump(mode="json")
        value["allowed_tools"] = []
        roles.append(value)
    document.update(configuration=B3, configuration_specific={
        "kind": "role_workflow", "reasoning_input": RUN_INPUT_INCIDENT_STATE, "agent": "five_roles",
        "initial_state_declarations": config.configuration_specific.initial_state_declarations.model_dump(mode="json"),
        "roles": roles, "orchestration": FixedWorkflowPolicy(policy_id=RUN_ROLES_IN_FIXED_ORDER,
            failure_policy="stop_on_failure", max_rounds_per_role=1, max_tool_rounds=1,
            max_proposals_per_response=1).model_dump(mode="json"),
        "response_contract": FactorReference.unresolved("The role reply reader is not installed.").model_dump(mode="json"),
    })
    declared = SourceToolRunSettings.model_validate(document)
    with pytest.raises(NotImplementedError, match="need an installed role runner"):
        require_single_agent_producer(declared)
    document["configuration_specific"]["response_contract"] = FactorReference.resolved("role_response", "wrong_response_kind").model_dump(mode="json")
    with pytest.raises(ValidationError, match="response format for source tools"):
        SourceToolRunSettings.model_validate(document)


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("common_factors", "resources", "inference_limits", "max_output_chars"), 1, "limits"),
    (("common_factors", "inference", "timeout_ms"), 1000000, "timeout"),
    (("common_factors", "inference", "seed_policy"), None, "CONTRACT_VIOLATIONS"),
    pytest.param(("common_factors", "output"), "state_output", "current output format",
                 id="earlier-output-format"),
    (("common_factors", "validator", "version"), "other-policy", "validator listed in the output review rules"),
    (("common_factors", "tool_registry", "version"), "other-tools", "tool registry"),
    (("configuration",), B2, "representation"),
    (("common_factors", "inference", "settings", "seed"), 1, "randomness"),
])
def test_effective_shared_contract_drift_is_rejected(path, value, reason):
    config, _ = configured()
    document = config.model_dump(mode="json")
    target = document
    for component in path[:-1]:
        target = target[component]
    target[path[-1]] = value
    with pytest.raises(ValidationError, match=reason):
        SourceToolRunSettings.model_validate(document)


@pytest.mark.parametrize("resource,value", [
    ("max_tools_per_call", 2), ("tool_timeout_ms", 1000000),
    ("source_transition_policy", "pretend-current-at-n-plus-one"),
])
def test_run_rejects_unsupported_settings_and_invalid_limits(resource, value):
    config, _ = configured()
    document = config.model_dump(mode="json")
    document["common_factors"]["resources"][resource] = value
    with pytest.raises(ValidationError):
        SourceToolRunSettings.model_validate(document)


def test_exact_config_reader_reports_shape_and_validation_errors():
    from incident_platform.experiments.storage.output_run_records import parse_source_tool_settings

    with pytest.raises(ExperimentRecordError):
        parse_source_tool_settings([])
    config, _ = configured()
    document = config.model_dump(mode="json")
    document["configuration"] = B2
    with pytest.raises(ExperimentRecordError):
        parse_source_tool_settings(document)


@pytest.mark.parametrize("fault", ["source_identity", "source_sequence", "shared_hash"])
def test_saved_run_settings_require_the_source_used_to_build_them(fault):
    config, source = configured()
    if fault == "source_identity":
        source = source.model_copy(update={"scenario_instance_id": "different-source"})
    elif fault == "source_sequence":
        first = source.events[0].model_copy(update={"received_offset_ms": source.events[0].received_offset_ms + 1})
        source = source.model_copy(update={"events": (first, *source.events[1:])})
    else:
        config = config.model_copy(update={"comparison_inputs_hash": config.comparison_inputs_hash.model_copy(update={"value": "0" * 64})})
    with pytest.raises(ValueError):
        check_tool_run_hashes(config, source, replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin))


@pytest.mark.parametrize("fault", ["no_sop", "operator", "requirement_only", "foreign_step", "duplicate_resource", "empty_steps", "duplicate_steps"])
def test_source_profiles_reject_ambiguous_or_unsupported_actual_selection(fault):
    from sop_evaluation_test_setup import setup

    from incident_platform.sop.evaluation_sources import OperatorSourceRef, RequirementTarget
    from incident_platform.tools.source_settings import (
        SourceToolProfile,
        state_source_profile,
    )

    _, _, selected = setup()
    if fault in ("duplicate_resource", "empty_steps", "duplicate_steps"):
        profile = state_source_profile({"sop-main": selected}, {})
        document = profile.model_dump(mode="json")
        if fault == "duplicate_resource":
            document["sop"].append(document["sop"][0])
        else:
            document["sop"][0]["step_ids"] = [] if fault == "empty_steps" else document["sop"][0]["step_ids"] * 2
        with pytest.raises(ValidationError):
            SourceToolProfile.model_validate(document)
        return
    if fault == "no_sop":
        selected = selected.model_copy(update={"sop_sources": ()})
    elif fault == "operator":
        selected = selected.model_copy(update={"operator_sources": (OperatorSourceRef(
            operator_decision_id="missing_decision", authority_id="actor", policy_id="policy", policy_version="allow_operator_review"),)})
    elif fault == "requirement_only":
        selected = selected.model_copy(update={"targets": (RequirementTarget(kind="requirement",
            requirement_ref=selected.item_bindings[0].requirement_ref),)})
    else:
        target = selected.targets[0]
        selected = selected.model_copy(update={"targets": (target.model_copy(update={"step_ref": target.step_ref.model_copy(update={"sop_id": "foreign"})}),)})
    expected_error = (
        "Use one SOP" if fault in {"no_sop", "operator"} else "whole steps from the selected SOP"
    )
    with pytest.raises(ValueError, match=expected_error):
        state_source_profile({"sop-main": selected}, {})


def test_tool_setup_requires_sorted_unique_rules_and_matching_installed_tools() -> None:
    from incident_platform.experiments.inputs.tool_execution_settings import (
        CommonExecutionResources,
    )
    from incident_platform.tools.executor import ToolRegistry

    config, _ = configured()
    original = config.common_factors.resources
    document = original.model_dump(mode="json")
    document["tools"].append(document["tools"][0])
    with pytest.raises(ValidationError, match="distinct sorted"):
        CommonExecutionResources.model_validate(document)
    with pytest.raises(ValueError, match="installed tools do not match"):
        original.verify_registry(ToolRegistry(()))
