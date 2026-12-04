"""Build the raw and state comparison settings and check their source hashes."""

from datetime import datetime

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.errors import ContractViolation
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_SHARED_SETTINGS_HASH_RULE,
    ComputedIdentity,
    EvidenceRunSettings,
    dump_evidence_run_settings,
)
from incident_platform.experiments.inputs.input_hashes import (
    RUN_INPUT_IDENTITY_MISMATCH,
    ExperimentIdentityError,
    _copy_checked_scenario,
    encode_saved_comparison_fields,
    encode_saved_run_hash_input,
    hash_event_sequence,
    input_mismatch_note,
    make_saved_run_hash,
    verify_experiment_identities,
    verify_replay_origin,
)
from incident_platform.experiments.runs.evidence_batch import PlannedInstance, _config_id
from incident_platform.experiments.storage.paired_records import (
    RAW_AND_STATE_CONFIG_HASH_RULE,
    RAW_AND_STATE_RUN_SETTINGS_KIND,
    B2ConfigurationSpecific,
    PairedRunSettings,
    RawAndStateConfigHash,
    RawAndStateRunSettings,
    dump_raw_and_state_settings,
    parse_raw_and_state_settings,
)
from incident_platform.experiments.storage.run_records import SCENARIO_FACTOR_MISMATCH, MissingHash
from incident_platform.scenario.model import ScenarioDefinition


def hash_raw_and_state_config(config: RawAndStateRunSettings) -> RawAndStateConfigHash:
    return RawAndStateConfigHash(
        status="computed",
        value=hash_bytes(encode_saved_run_hash_input(config)),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
        hash_fields=RAW_AND_STATE_CONFIG_HASH_RULE,
    )


def _linked(
    config: RawAndStateRunSettings, scenario: ScenarioDefinition
) -> tuple[RawAndStateRunSettings, ScenarioDefinition]:
    checked = parse_raw_and_state_settings(dump_raw_and_state_settings(config))
    source = _copy_checked_scenario(scenario)
    for field in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, field) != getattr(source, field):
            raise _reject(SCENARIO_FACTOR_MISMATCH, field)
    if checked.scenario.event_sequence_identity != hash_event_sequence(source):
        raise _reject(RUN_INPUT_IDENTITY_MISMATCH, "event_sequence_identity")
    return checked, source


def check_raw_and_state_hashes(
    config: RawAndStateRunSettings, scenario: ScenarioDefinition, *, replay_origin: object
) -> RawAndStateConfigHash:
    checked, source = _linked(config, scenario)
    config_hash = checked.config_hash
    if (
        not isinstance(config_hash, RawAndStateConfigHash)
        or config_hash != hash_raw_and_state_config(checked)
    ):
        raise _reject(RUN_INPUT_IDENTITY_MISMATCH, "config_hash")
    if checked.comparison_inputs_hash != make_saved_run_hash(
        encode_saved_comparison_fields(checked), EVIDENCE_SHARED_SETTINGS_HASH_RULE
    ):
        raise _reject(RUN_INPUT_IDENTITY_MISMATCH, "comparison_inputs_hash")
    verify_replay_origin(checked.common_factors.replay, source, replay_origin)
    return config_hash


def build_raw_or_state_config(
    config: EvidenceRunSettings,
    scenario: ScenarioDefinition,
    configuration_specific: PairedRunSettings,
) -> RawAndStateRunSettings:
    """Build settings for one baseline from the checked case settings."""
    verify_experiment_identities(
        config,
        scenario,
        replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin),
    )
    document = dump_evidence_run_settings(config)
    configuration = B2 if isinstance(configuration_specific, B2ConfigurationSpecific) else B1
    document.update(
        {
            "schema_id": RAW_AND_STATE_RUN_SETTINGS_KIND,
            "batch_kind": "workflow_check",
            "configuration": configuration,
            "configuration_specific": configuration_specific.model_dump(
                mode="json", exclude_unset=True
            ),
            "config_id": raw_or_state_config_id(
                PlannedInstance(
                    scenario_id=config.scenario.scenario_id,
                    scenario_input_id=config.scenario.scenario_input_id,
                    evidence_variant=config.scenario.evidence_variant,
                ), config.repetition_index, configuration,
            ),
            "config_hash": MissingHash.unavailable(
                "configuration construction in progress"
            ).model_dump(),
        }
    )
    staged = parse_raw_and_state_settings(document)
    document["config_hash"] = hash_raw_and_state_config(staged).model_dump(mode="json")
    return parse_raw_and_state_settings(document)


def hash_input_comparison_settings(config: RawAndStateRunSettings, scenario: ScenarioDefinition) -> ComputedIdentity:
    checked, _ = _linked(config, scenario)
    return make_saved_run_hash(encode_saved_comparison_fields(checked), EVIDENCE_SHARED_SETTINGS_HASH_RULE)


def _reject(code: str, field: str) -> ExperimentIdentityError:
    message = (
        "The case settings do not match the original scenario."
        if code == SCENARIO_FACTOR_MISMATCH else input_mismatch_note(field)
    )
    return ExperimentIdentityError((ContractViolation(code, (field,), message),))


def raw_or_state_config_id(cell: PlannedInstance, repetition: int, configuration: str) -> str:
    return "cfg-" + hash_bytes(f"{_config_id(cell, repetition)}/{configuration}".encode())[:40]
