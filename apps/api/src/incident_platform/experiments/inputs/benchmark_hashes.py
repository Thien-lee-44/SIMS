"""Check benchmark settings against the selected case and input hashes."""

from incident_platform.common.content_hash import hash_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.experiment_hashes import (
    BENCHMARK_RUN_HASH_RULE,
    BENCHMARK_SHARED_HASH_RULE,
    BenchmarkConfigHash,
    BenchmarkSharedSettingsHash,
)
from incident_platform.experiments.inputs.benchmark_settings import (
    ModelBenchmarkRunSettings,
    parse_model_benchmark_settings,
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
from incident_platform.scenario.model import ScenarioDefinition


def hash_benchmark_config(config: ModelBenchmarkRunSettings) -> BenchmarkConfigHash:
    checked = parse_model_benchmark_settings(config).model_dump(mode="json")
    return BenchmarkConfigHash(
        status="computed",
        value=hash_json(select_saved_run_fields(checked), encode=check_and_encode_hash_input),
        hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
        hash_fields=BENCHMARK_RUN_HASH_RULE,
    )


def hash_benchmark_comparison_settings(config: ModelBenchmarkRunSettings) -> BenchmarkSharedSettingsHash:
    checked = parse_model_benchmark_settings(config)
    fields = select_comparison_fields(
        checked.common_factors.model_dump(mode="json"),
        checked.scenario.model_dump(mode="json"),
        checked.randomness.seed_policy,
    )
    return BenchmarkSharedSettingsHash(
        status="computed",
        value=hash_json(fields, encode=check_and_encode_hash_input),
        hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
        hash_fields=BENCHMARK_SHARED_HASH_RULE,
    )


def check_benchmark_hashes(config: ModelBenchmarkRunSettings, scenario: ScenarioDefinition, *,
                         replay_origin: object) -> ModelBenchmarkRunSettings:
    checked = parse_model_benchmark_settings(config)
    for key in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, key) != getattr(scenario, key):
            raise ValueError("benchmark settings name a different case")
    if checked.scenario.event_sequence_identity != hash_event_sequence(scenario):
        raise ValueError("benchmark settings disagree with the source events")
    if (
        checked.config_hash != hash_benchmark_config(checked)
        or checked.comparison_inputs_hash != hash_benchmark_comparison_settings(checked)
    ):
        raise ValueError("benchmark hashes differ from the expected hashes")
    verify_replay_origin(checked.common_factors.replay, scenario, replay_origin)
    return checked
