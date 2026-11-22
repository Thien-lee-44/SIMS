"""Explicit v2-to-v3 configuration production and source-verified v3 identities."""

from datetime import datetime
from hashlib import sha256

from incident_platform.contracts.errors import ContractViolation
from incident_platform.experiments.batch import PlannedInstance, _config_id
from incident_platform.experiments.identities import (
    ExperimentIdentityError,
    _config_bytes,
    _hash,
    _scenario_snapshot,
    _shared_bytes,
    hash_event_sequence,
    verify_experiment_identities,
    verify_replay_origin,
)
from incident_platform.experiments.paired_records import (
    EXPERIMENT_CONFIG_V3_PROJECTION_ID,
    B2ConfigurationSpecific,
    ConfigHashV3,
    ExperimentConfigV3,
    SpecificV3,
    dump_experiment_config_v3,
    parse_experiment_config_v3,
)
from incident_platform.experiments.pilot_records import (
    SHARED_FACTORS_PROJECTION_ID,
    ComputedIdentity,
    ExperimentConfigV2,
    dump_experiment_config_v2,
)
from incident_platform.experiments.records import DerivedIdentity
from incident_platform.scenario.model import ScenarioDefinition


def _config_hash(config: ExperimentConfigV3) -> ConfigHashV3:
    return ConfigHashV3(
        status="computed",
        value=sha256(_config_bytes(config)).hexdigest(),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id=EXPERIMENT_CONFIG_V3_PROJECTION_ID,
    )


def _linked(
    config: ExperimentConfigV3, scenario: ScenarioDefinition
) -> tuple[ExperimentConfigV3, ScenarioDefinition]:
    checked = parse_experiment_config_v3(dump_experiment_config_v3(config))
    source = _scenario_snapshot(scenario)
    for field in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, field) != getattr(source, field):
            raise _reject("SCENARIO_FACTOR_MISMATCH", field)
    if checked.scenario.event_sequence_identity != hash_event_sequence(source):
        raise _reject("IDENTITY_MISMATCH", "event_sequence_identity")
    return checked, source


def verify_identities_v3(
    config: ExperimentConfigV3, scenario: ScenarioDefinition, *, replay_origin: object
) -> None:
    checked, source = _linked(config, scenario)
    if checked.config_hash != _config_hash(checked):
        raise _reject("IDENTITY_MISMATCH", "config_hash")
    if checked.shared_factors_fingerprint != _hash(
        _shared_bytes(checked), SHARED_FACTORS_PROJECTION_ID
    ):
        raise _reject("IDENTITY_MISMATCH", "shared_factors_fingerprint")
    verify_replay_origin(checked.common_factors.replay, source, replay_origin)


def configure_input_v3(
    config: ExperimentConfigV2,
    scenario: ScenarioDefinition,
    configuration_specific: SpecificV3,
) -> ExperimentConfigV3:
    """Create a new versioned artifact; retain the original v2 config unchanged."""
    verify_experiment_identities(
        config,
        scenario,
        replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin),
    )
    document = dump_experiment_config_v2(config)
    configuration = "B2" if isinstance(configuration_specific, B2ConfigurationSpecific) else "B1"
    document.update(
        {
            "schema_version": "3.0.0",
            "batch_kind": "development_execution",
            "configuration": configuration,
            "configuration_specific": configuration_specific.model_dump(
                mode="json", exclude_unset=True
            ),
            "config_id": configuration_id_v3(
                PlannedInstance(
                    scenario_id=config.scenario.scenario_id,
                    scenario_version=config.scenario.scenario_version,
                    evidence_variant=config.scenario.evidence_variant,
                ), config.repetition_index, configuration,
            ),
            "config_hash": DerivedIdentity.unavailable(
                "configuration construction in progress"
            ).model_dump(),
        }
    )
    staged = parse_experiment_config_v3(document)
    document["config_hash"] = _config_hash(staged).model_dump(mode="json")
    return parse_experiment_config_v3(document)


def shared_factors_v3(config: ExperimentConfigV3, scenario: ScenarioDefinition) -> ComputedIdentity:
    checked, _ = _linked(config, scenario)
    return _hash(_shared_bytes(checked), SHARED_FACTORS_PROJECTION_ID)


def _reject(code: str, field: str) -> ExperimentIdentityError:
    return ExperimentIdentityError((ContractViolation(code, (field,), "frozen input mismatch"),))


def configuration_id_v3(cell: PlannedInstance, repetition: int, configuration: str) -> str:
    return "cfg-" + sha256(f"{_config_id(cell, repetition)}/{configuration}".encode()).hexdigest()[:40]
