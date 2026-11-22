"""Exact common config identity, declared role compatibility and producer capability."""

from datetime import datetime

import pytest
from pydantic import ValidationError
from tool_execution_fixtures import configured

from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.experiments.fixed_role_config import load_experiment_config_v4_json
from incident_platform.experiments.output_config_identity import (
    config_hash_v5,
    shared_hash_v5,
    verify_identities_v5,
)
from incident_platform.experiments.output_execution_records import (
    ExperimentConfigV5,
    load_experiment_config_v5_json,
    require_single_agent_producer,
)
from incident_platform.experiments.paired_records import load_experiment_config_v3_json
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.role_configuration import freeze_role


def test_b1_b2_common_effective_values_match_without_hiding_representation() -> None:
    b1, source = configured("B1")
    b2, _ = configured("B2")
    assert b1.shared_factors_fingerprint == b2.shared_factors_fingerprint
    assert b1.config_hash != b2.config_hash
    assert b1.configuration_specific.instructions == b2.configuration_specific.instructions
    assert b1.configuration_specific.prompt == b2.configuration_specific.prompt
    for config in (b1, b2):
        assert load_experiment_config_v5_json(config.model_dump_json()) == config
        verify_identities_v5(config, source, replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin))
        assert require_single_agent_producer(config) == config.configuration_specific
        for old in (load_experiment_config_v3_json, load_experiment_config_v4_json):
            with pytest.raises(EnvelopeError):
                old(config.model_dump_json())


def test_config_hash_changes_for_actual_prompt_and_common_resource_changes() -> None:
    config, source = configured()
    for path in ("prompt", "tool_budget"):
        document = config.model_dump(mode="json")
        if path == "prompt":
            document["configuration_specific"]["instructions"] += " Changed."
        else:
            document["common_factors"]["resources"]["max_calls"] += 1
        changed = ExperimentConfigV5.model_validate(document)
        assert config_hash_v5(changed) != config.config_hash
        assert (shared_hash_v5(changed) != config.shared_factors_fingerprint) == (path == "tool_budget")
        with pytest.raises(ValueError, match="effective identity"):
            verify_identities_v5(changed, source, replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin))


def test_declared_roles_never_claim_a_live_output3_role_adapter_or_legacy_response() -> None:
    config, _ = configured("B2")
    document = config.model_dump(mode="json")
    roles = []
    for role in ROLE_SET:
        value = freeze_role(role).model_dump(mode="json")
        value["allowed_tools"] = []
        roles.append(value)
    document.update(configuration="B3", configuration_specific={
        "kind": "role_workflow", "reasoning_input": "canonical_incident_state", "agent": "five_roles",
        "initial_state_declarations": config.configuration_specific.initial_state_declarations.model_dump(mode="json"),
        "roles": roles, "orchestration": FixedWorkflowPolicy(policy_id="b3-fixed-five-role", policy_version="fixed-workflow-r1",
            failure_policy="stop_on_failure", max_rounds_per_role=1, max_tool_rounds=1,
            max_proposals_per_response=1).model_dump(mode="json"),
        "response_contract": FactorReference.unresolved("output3 role codec not installed").model_dump(mode="json"),
    })
    declared = ExperimentConfigV5.model_validate(document)
    with pytest.raises(NotImplementedError, match="not implemented"):
        require_single_agent_producer(declared)
    document["configuration_specific"]["response_contract"] = FactorReference.resolved("role_response", "1.0.0").model_dump(mode="json")
    with pytest.raises(ValidationError, match="legacy output2"):
        ExperimentConfigV5.model_validate(document)


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("common_factors", "resources", "inference_limits", "max_output_chars"), 1, "limits"),
    (("common_factors", "inference", "timeout_ms"), 1000000, "timeout"),
    (("common_factors", "inference", "seed_policy"), None, "CONTRACT_VIOLATIONS"),
    (("common_factors", "output", "version"), "2.0.0", "output3"),
    (("common_factors", "validator", "version"), "other-policy", "policy2"),
    (("common_factors", "tool_registry", "version"), "other-tools", "tool registry"),
    (("configuration",), "B2", "representation"),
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
        ExperimentConfigV5.model_validate(document)


@pytest.mark.parametrize("resource,value", [
    ("max_tools_per_call", 2), ("tool_timeout_ms", 1000000),
    ("source_transition_policy", "pretend-current-at-n-plus-one"),
])
def test_producer_resources_reject_unsupported_or_unbounded_modes(resource, value):
    config, _ = configured()
    document = config.model_dump(mode="json")
    document["common_factors"]["resources"][resource] = value
    with pytest.raises(ValidationError):
        ExperimentConfigV5.model_validate(document)


def test_exact_config_reader_reports_shape_and_validation_errors():
    from incident_platform.experiments.output_execution_records import parse_experiment_config_v5
    from incident_platform.experiments.records import ExperimentRecordError

    with pytest.raises(ExperimentRecordError):
        parse_experiment_config_v5([])
    config, _ = configured()
    document = config.model_dump(mode="json")
    document["configuration"] = "B2"
    with pytest.raises(ExperimentRecordError):
        parse_experiment_config_v5(document)


@pytest.mark.parametrize("fault", ["source_identity", "source_sequence", "shared_hash"])
def test_frozen_effective_identities_require_actual_selected_source(fault):
    config, source = configured()
    if fault == "source_identity":
        source = source.model_copy(update={"scenario_instance_id": "different-source"})
    elif fault == "source_sequence":
        first = source.events[0].model_copy(update={"received_offset_ms": source.events[0].received_offset_ms + 1})
        source = source.model_copy(update={"events": (first, *source.events[1:])})
    else:
        config = config.model_copy(update={"shared_factors_fingerprint": config.shared_factors_fingerprint.model_copy(update={"value": "0" * 64})})
    with pytest.raises(ValueError):
        verify_identities_v5(config, source, replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin))


@pytest.mark.parametrize("fault", ["no_sop", "operator", "requirement_only", "foreign_step", "duplicate_resource", "empty_steps", "duplicate_steps"])
def test_source_profiles_reject_ambiguous_or_unsupported_actual_selection(fault):
    from sop_engine_fixtures import setup

    from incident_platform.experiments.source_tool_profile import (
        SourceToolProfile,
        state_source_profile,
    )
    from incident_platform.sop.evaluation_sources import OperatorSourceRef, RequirementTarget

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
            operator_decision_id="not-owned", authority_id="actor", policy_id="policy", policy_version="r1"),)})
    elif fault == "requirement_only":
        selected = selected.model_copy(update={"targets": (RequirementTarget(kind="requirement",
            requirement_ref=selected.item_bindings[0].requirement_ref),)})
    else:
        target = selected.targets[0]
        selected = selected.model_copy(update={"targets": (target.model_copy(update={"step_ref": target.step_ref.model_copy(update={"sop_id": "foreign"})}),)})
    with pytest.raises(ValueError, match="common source resource"):
        state_source_profile({"sop-main": selected}, {})


def test_frozen_tools_require_ordered_unique_contracts_and_actual_installed_registry():
    from incident_platform.experiments.tool_resources import CommonExecutionResources
    from incident_platform.tools.executor import ToolRegistry

    config, _ = configured()
    original = config.common_factors.resources
    document = original.model_dump(mode="json")
    document["tools"].append(document["tools"][0])
    with pytest.raises(ValidationError, match="distinct sorted"):
        CommonExecutionResources.model_validate(document)
    with pytest.raises(ValueError, match="installed tools differ"):
        original.verify_registry(ToolRegistry(()))
