"""Exact effective config and shared-factor projections for neutral benchmark adoption."""

from hashlib import sha256

from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    parse_experiment_config_v6,
)
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6, SharedHashV6
from incident_platform.experiments.identities import (
    _canonical,
    hash_event_sequence,
    verify_replay_origin,
)
from incident_platform.scenario.model import ScenarioDefinition


def config_hash_v6(config: ExperimentConfigV6) -> ConfigHashV6:
    checked = parse_experiment_config_v6(config).model_dump(mode="json")
    return ConfigHashV6(status="computed", value=sha256(_canonical({key: checked[key] for key in (
        "common_factors", "scenario", "configuration", "configuration_specific", "randomness",
    )})).hexdigest(), hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="experiment-config-r6")


def shared_hash_v6(config: ExperimentConfigV6) -> SharedHashV6:
    checked = parse_experiment_config_v6(config)
    common = checked.common_factors.model_dump(mode="json")
    common["inference"]["seed_policy"] = checked.randomness.seed_policy
    return SharedHashV6(status="computed", value=sha256(_canonical({
        "common_factors": common, "scenario": checked.scenario.model_dump(mode="json"),
    })).hexdigest(), hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="shared-factors-r5")


def verify_identities_v6(config: ExperimentConfigV6, scenario: ScenarioDefinition, *,
                         replay_origin: object) -> ExperimentConfigV6:
    checked = parse_experiment_config_v6(config)
    for key in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, key) != getattr(scenario, key):
            raise ValueError("config6 scenario differs from independently selected source")
    if checked.scenario.event_sequence_identity != hash_event_sequence(scenario):
        raise ValueError("config6 actual source events differ")
    if checked.config_hash != config_hash_v6(checked) or checked.shared_factors_fingerprint != shared_hash_v6(checked):
        raise ValueError("config6 full effective identities differ")
    verify_replay_origin(checked.common_factors.replay, scenario, replay_origin)
    return checked
