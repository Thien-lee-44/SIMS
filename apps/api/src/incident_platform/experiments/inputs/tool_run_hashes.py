"""Check the hashes of the source tool settings."""

from datetime import datetime

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.experiment_hashes import (
    TOOL_RUN_HASH_RULE,
    TOOL_RUN_SHARED_HASH_RULE,
    ToolRunConfigHash,
    ToolRunSharedSettingsHash,
)
from incident_platform.experiments.inputs.hash_fields import (
    select_comparison_fields,
    select_saved_run_fields,
)
from incident_platform.experiments.inputs.input_hashes import (
    check_and_encode_hash_input,
    hash_event_sequence,
    verify_replay_origin,
)
from incident_platform.experiments.inputs.paired_hashes import check_raw_and_state_hashes
from incident_platform.experiments.inputs.reasoning_input import (
    RUN_INPUT_INCIDENT_STATE,
    RUN_INPUT_RAW_EVIDENCE,
)
from incident_platform.experiments.inputs.tool_execution_settings import (
    SingleAgentResources,
    single_agent_tool_factor,
)
from incident_platform.experiments.storage.output_run_records import (
    TOOL_RUN_SETTINGS,
    SourceToolRunSettings,
    parse_source_tool_settings,
)
from incident_platform.experiments.storage.paired_records import (
    B2ConfigurationSpecific,
    RawAndStateRunSettings,
)
from incident_platform.experiments.storage.run_records import FactorReference, MissingHash
from incident_platform.output.model import OutputKind
from incident_platform.output.reference_output_context import (
    CommonAcceptancePolicy,
    common_policy_hash,
)
from incident_platform.scenario.model import ScenarioDefinition


def hash_tool_run_config(config: SourceToolRunSettings) -> ToolRunConfigHash:
    checked = parse_source_tool_settings(config).model_dump(mode="json")
    return ToolRunConfigHash(
        status="computed",
        value=hash_json(select_saved_run_fields(checked), encode=check_and_encode_hash_input),
        hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
        hash_fields=TOOL_RUN_HASH_RULE,
    )


def hash_tool_comparison_settings(config: SourceToolRunSettings) -> ToolRunSharedSettingsHash:
    checked = parse_source_tool_settings(config)
    fields = select_comparison_fields(
        checked.common_factors.model_dump(mode="json"),
        checked.scenario.model_dump(mode="json"),
        checked.randomness.seed_policy,
    )
    return ToolRunSharedSettingsHash(
        status="computed",
        value=hash_json(fields, encode=check_and_encode_hash_input), hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785, hash_fields=TOOL_RUN_SHARED_HASH_RULE,
    )


def check_tool_run_hashes(
    config: SourceToolRunSettings, scenario: ScenarioDefinition, *, replay_origin: object,
) -> SourceToolRunSettings:
    checked = parse_source_tool_settings(config)
    for key in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, key) != getattr(scenario, key):
            raise ValueError("source tool settings name a different case")
    if checked.scenario.event_sequence_identity != hash_event_sequence(scenario):
        raise ValueError("source tool settings differ from the saved events")
    if checked.config_hash != hash_tool_run_config(checked):
        raise ValueError("source tool settings hash differs from the expected hash")
    if checked.comparison_inputs_hash != hash_tool_comparison_settings(checked):
        raise ValueError("The hash of the comparison settings differs from the expected hash.")
    verify_replay_origin(checked.common_factors.replay, scenario, replay_origin)
    return checked


def build_tool_run_config(
    base: RawAndStateRunSettings, scenario: ScenarioDefinition, *,
    resources: SingleAgentResources, acceptance: CommonAcceptancePolicy,
) -> SourceToolRunSettings:
    """Build tool settings from a prior plan checked against its source."""
    check_raw_and_state_hashes(
        base, scenario, replay_origin=datetime.fromisoformat(base.common_factors.replay.replay_origin)
    )
    document = base.model_dump(mode="json", exclude_unset=True)
    common = document["common_factors"]
    common["inference"]["seed_policy"] = base.randomness.seed_policy
    common.update(
        resources=resources.model_dump(mode="json", exclude={"prompt", "instructions"}), acceptance=acceptance.model_dump(mode="json"),
        tool_registry=single_agent_tool_factor(resources).model_dump(mode="json"),
        output=OutputKind.WITH_CONTEXT,
        validator=FactorReference.resolved(
            "common-output-acceptance", common_policy_hash(acceptance)
        ).model_dump(mode="json"),
    )
    specific: dict[str, JsonValue] = {
        "kind": "raw_single_agent", "prompt": resources.prompt.model_dump(mode="json"),
        "instructions": resources.instructions,
        "reasoning_input": RUN_INPUT_RAW_EVIDENCE, "agent": "single-agent-tools",
        "orchestration": "tool_loop_with_call_limits",
    }
    if isinstance(base.configuration_specific, B2ConfigurationSpecific):
        specific.update(
            kind="state_single_agent", reasoning_input=RUN_INPUT_INCIDENT_STATE,
            initial_state_declarations=base.configuration_specific.initial_state_declarations.model_dump(mode="json"),
        )
    document.update(
        schema_id=TOOL_RUN_SETTINGS, configuration_specific=specific,
        config_hash=MissingHash.unavailable("configuration construction").model_dump(mode="json"),
        comparison_inputs_hash=MissingHash.unavailable("configuration construction").model_dump(mode="json"),
    )
    checked = parse_source_tool_settings(document)
    document.update(config_hash=hash_tool_run_config(checked).model_dump(mode="json"),
                    comparison_inputs_hash=hash_tool_comparison_settings(checked).model_dump(mode="json"))
    return check_tool_run_hashes(
        parse_source_tool_settings(document), scenario,
        replay_origin=datetime.fromisoformat(checked.common_factors.replay.replay_origin),
    )
