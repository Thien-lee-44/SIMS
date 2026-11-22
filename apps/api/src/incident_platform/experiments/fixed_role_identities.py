"""Source-recomputed identities and declared-value parity; not execution provenance."""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Literal, cast

from pydantic import JsonValue

from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.errors import ContractViolation
from incident_platform.experiments.batch import PlannedInstance
from incident_platform.experiments.fixed_role_config import (
    ExperimentConfigV4,
    Orchestration,
    RoleConfigurationSpecific,
    dump_experiment_config_v4,
    parse_experiment_config_v4,
)
from incident_platform.experiments.fixed_role_hashes import ConfigHashV4, SharedHashV4
from incident_platform.experiments.identities import (
    ExperimentIdentityError,
    _canonical,
    _scenario_snapshot,
    hash_event_sequence,
    verify_replay_origin,
)
from incident_platform.experiments.paired_identities import (
    configuration_id_v3,
    verify_identities_v3,
)
from incident_platform.experiments.paired_records import (
    B2ConfigurationSpecific,
    ExperimentConfigV3,
    dump_experiment_config_v3,
)
from incident_platform.experiments.records import DerivedIdentity, FactorReference
from incident_platform.experiments.role_configuration import (
    RoleResources,
    role_tool_registry_factor,
)
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    acceptance_policy_version,
    dump_acceptance_policy,
)
from incident_platform.scenario.model import ScenarioDefinition


def _reject(field: str) -> ExperimentIdentityError:
    return ExperimentIdentityError((ContractViolation(
        "FROZEN_ROLE_CONFIG_MISMATCH", (field,), "frozen role configuration mismatch",
    ),))


def _config_hash(config: ExperimentConfigV4) -> ConfigHashV4:
    snapshot = dump_experiment_config_v4(config)
    projection = {key: snapshot[key] for key in (
        "common_factors", "scenario", "configuration", "configuration_specific", "randomness",
    )}
    return ConfigHashV4(
        status="computed", value=sha256(_canonical(projection)).hexdigest(),
        hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="experiment-config-r4",
    )


def _shared_hash(config: ExperimentConfigV4) -> SharedHashV4:
    snapshot = dump_experiment_config_v4(config)
    common = cast(dict[str, JsonValue], snapshot["common_factors"])
    inference = cast(dict[str, JsonValue], common["inference"])
    inference["seed_policy"] = config.randomness.seed_policy
    return SharedHashV4(
        status="computed",
        value=sha256(_canonical({"common_factors": common, "scenario": snapshot["scenario"]})).hexdigest(),
        hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="shared-factors-r3",
    )


def verify_identities_v4(
    config: ExperimentConfigV4, scenario: ScenarioDefinition, *, replay_origin: object,
) -> ExperimentConfigV4:
    checked = parse_experiment_config_v4(config)
    source = _scenario_snapshot(scenario)
    for name in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, name) != getattr(source, name):
            raise _reject("scenario." + name)
    if checked.scenario.event_sequence_identity != hash_event_sequence(source):
        raise _reject("scenario.event_sequence_identity")
    if checked.config_hash != _config_hash(checked):
        raise _reject("config_hash")
    if checked.shared_factors_fingerprint != _shared_hash(checked):
        raise _reject("shared_factors_fingerprint")
    verify_replay_origin(checked.common_factors.replay, source, replay_origin)
    return checked


def configure_roles_v4(
    base: ExperimentConfigV3, scenario: ScenarioDefinition, *,
    resources: RoleResources, orchestration: Orchestration, acceptance: AcceptancePolicyBundle,
) -> ExperimentConfigV4:
    """Create new frozen input, never relabel an executed v3 attempt."""
    verify_identities_v3(
        base, scenario, replay_origin=datetime.fromisoformat(base.common_factors.replay.replay_origin),
    )
    if not isinstance(base.configuration_specific, B2ConfigurationSpecific):
        raise _reject("configuration_specific")
    specific = RoleConfigurationSpecific(
        reasoning_input="canonical_incident_state", agent="five_roles",
        initial_state_declarations=base.configuration_specific.initial_state_declarations,
        resources=resources, orchestration=orchestration,
    )
    document = dump_experiment_config_v3(base)
    common = cast(dict[str, JsonValue], document["common_factors"])
    common.update(
        acceptance=dump_acceptance_policy(acceptance),
        tool_registry=role_tool_registry_factor(resources).model_dump(mode="json"),
        output=FactorReference.resolved("structured_output", "2.0.0").model_dump(mode="json"),
        validator=FactorReference.resolved(
            "full-output-acceptance", acceptance_policy_version(acceptance),
        ).model_dump(mode="json"),
    )
    flag = "B3" if isinstance(specific.orchestration, FixedWorkflowPolicy) else "B4"
    document.update(
        schema_version="4.0.0", configuration=flag,
        config_id=configuration_id_v3(PlannedInstance(
            scenario_id=base.scenario.scenario_id, scenario_version=base.scenario.scenario_version,
            evidence_variant=base.scenario.evidence_variant,
        ), base.repetition_index, flag),
        configuration_specific=specific.model_dump(mode="json"),
        config_hash=DerivedIdentity.unavailable("configuration construction").model_dump(mode="json"),
        shared_factors_fingerprint=DerivedIdentity.unavailable(
            "configuration construction"
        ).model_dump(mode="json"),
    )
    checked = parse_experiment_config_v4(document)
    document.update(
        config_hash=_config_hash(checked).model_dump(mode="json"),
        shared_factors_fingerprint=_shared_hash(checked).model_dump(mode="json"),
    )
    return parse_experiment_config_v4(document)


@dataclass(frozen=True)
class RoleParity:
    """A declared-input comparison only; no claim of delivered source/runtime equality."""

    status: Literal["declared_match", "not_comparable", "unverified"]
    differences: tuple[str, ...]


def compare_role_configs(
    left: ExperimentConfigV4, right: ExperimentConfigV4, scenario: ScenarioDefinition,
) -> RoleParity:
    configs = tuple(verify_identities_v4(
        value, scenario, replay_origin=datetime.fromisoformat(value.common_factors.replay.replay_origin),
    ) for value in (left, right))
    first, second = configs
    if {first.configuration, second.configuration} != {"B3", "B4"}:
        raise _reject("configuration")
    differences: list[str] = []
    left_values, right_values = dump_experiment_config_v4(first), dump_experiment_config_v4(second)
    for field in ("suite_id", "batch_id", "scenario", "repetition_index", "randomness", "common_factors"):
        if _canonical({"value": left_values[field]}) != _canonical({"value": right_values[field]}):
            differences.append(field)
    a, b = first.configuration_specific, second.configuration_specific
    assert isinstance(a, RoleConfigurationSpecific) and isinstance(b, RoleConfigurationSpecific)
    for field in ("resources", "initial_state_declarations"):
        if _canonical({"value": a.model_dump(mode="json")[field]}) != _canonical(
            {"value": b.model_dump(mode="json")[field]}
        ):
            differences.append("configuration_specific." + field)
    # These bounds belong to the shared role executor, not the B4 orchestration intervention.
    for field in ("max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"):
        if getattr(a.orchestration, field) != getattr(b.orchestration, field):
            differences.append("orchestration." + field)
    if differences:
        return RoleParity("not_comparable", tuple(differences))
    unresolved = tuple(name for name in ("tool_registry", "sop", "digital_twin", "evaluation")
                       if getattr(first.common_factors, name).status == "unresolved")
    return RoleParity("unverified", unresolved) if unresolved else RoleParity("declared_match", ())
