"""Recompute config5 identities from frozen effective inputs, never execution claims."""

from datetime import datetime
from hashlib import sha256

from pydantic import JsonValue

from incident_platform.experiments.identities import (
    _canonical,
    hash_event_sequence,
    verify_replay_origin,
)
from incident_platform.experiments.output_config_hash import ConfigHashV5, SharedHashV5
from incident_platform.experiments.output_execution_records import (
    ExperimentConfigV5,
    parse_experiment_config_v5,
)
from incident_platform.experiments.paired_identities import verify_identities_v3
from incident_platform.experiments.paired_records import B2ConfigurationSpecific, ExperimentConfigV3
from incident_platform.experiments.records import DerivedIdentity, FactorReference
from incident_platform.experiments.tool_resources import (
    SingleAgentResources,
    single_agent_tool_factor,
)
from incident_platform.output.common_context import CommonAcceptancePolicy, common_policy_version
from incident_platform.scenario.model import ScenarioDefinition


def config_hash_v5(config: ExperimentConfigV5) -> ConfigHashV5:
    checked = parse_experiment_config_v5(config).model_dump(mode="json")
    projection = {key: checked[key] for key in (
        "common_factors", "scenario", "configuration", "configuration_specific", "randomness",
    )}
    return ConfigHashV5(
        status="computed", value=sha256(_canonical(projection)).hexdigest(),
        hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="experiment-config-r5",
    )


def shared_hash_v5(config: ExperimentConfigV5) -> SharedHashV5:
    checked = parse_experiment_config_v5(config)
    common = checked.common_factors.model_dump(mode="json")
    common["inference"]["seed_policy"] = checked.randomness.seed_policy
    return SharedHashV5(
        status="computed", value=sha256(_canonical({
            "common_factors": common, "scenario": checked.scenario.model_dump(mode="json"),
        })).hexdigest(), hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1", projection_id="shared-factors-r4",
    )


def verify_identities_v5(
    config: ExperimentConfigV5, scenario: ScenarioDefinition, *, replay_origin: object,
) -> ExperimentConfigV5:
    checked = parse_experiment_config_v5(config)
    for key in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, key) != getattr(scenario, key):
            raise ValueError("config5 scenario identity differs from selected source")
    if checked.scenario.event_sequence_identity != hash_event_sequence(scenario):
        raise ValueError("config5 differs from the actual event source")
    if checked.config_hash != config_hash_v5(checked):
        raise ValueError("config5 full effective identity mismatch")
    if checked.shared_factors_fingerprint != shared_hash_v5(checked):
        raise ValueError("config5 common factors identity mismatch")
    verify_replay_origin(checked.common_factors.replay, scenario, replay_origin)
    return checked


def configure_tools_v5(
    base: ExperimentConfigV3, scenario: ScenarioDefinition, *,
    resources: SingleAgentResources, acceptance: CommonAcceptancePolicy,
) -> ExperimentConfigV5:
    """Freeze new input; never relabel a prior execution as output3/tool-enabled."""
    verify_identities_v3(
        base, scenario, replay_origin=datetime.fromisoformat(base.common_factors.replay.replay_origin)
    )
    document = base.model_dump(mode="json", exclude_unset=True)
    common = document["common_factors"]
    common["inference"]["seed_policy"] = base.randomness.seed_policy
    common.update(
        resources=resources.model_dump(mode="json", exclude={"prompt", "instructions"}), acceptance=acceptance.model_dump(mode="json"),
        tool_registry=single_agent_tool_factor(resources).model_dump(mode="json"),
        output=FactorReference.resolved("structured_output", "3.0.0").model_dump(mode="json"),
        validator=FactorReference.resolved(
            "common-output-acceptance", common_policy_version(acceptance)
        ).model_dump(mode="json"),
    )
    specific: dict[str, JsonValue] = {
        "kind": "raw_single_agent", "prompt": resources.prompt.model_dump(mode="json"),
        "instructions": resources.instructions,
        "reasoning_input": "raw_evidence", "agent": "single-agent-tools",
        "orchestration": "bounded_tool_loop",
    }
    if isinstance(base.configuration_specific, B2ConfigurationSpecific):
        specific.update(
            kind="state_single_agent", reasoning_input="canonical_incident_state",
            initial_state_declarations=base.configuration_specific.initial_state_declarations.model_dump(mode="json"),
        )
    document.update(
        schema_version="5.0.0", configuration_specific=specific,
        config_hash=DerivedIdentity.unavailable("configuration construction").model_dump(mode="json"),
        shared_factors_fingerprint=DerivedIdentity.unavailable("configuration construction").model_dump(mode="json"),
    )
    checked = parse_experiment_config_v5(document)
    document.update(config_hash=config_hash_v5(checked).model_dump(mode="json"),
                    shared_factors_fingerprint=shared_hash_v5(checked).model_dump(mode="json"))
    return verify_identities_v5(
        parse_experiment_config_v5(document), scenario,
        replay_origin=datetime.fromisoformat(checked.common_factors.replay.replay_origin),
    )
