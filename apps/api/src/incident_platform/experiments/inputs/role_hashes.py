"""Check hashes and match the fixed and adaptive five-role settings."""

from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, cast

from pydantic import JsonValue

from incident_platform.agents.role_settings import (
    RoleResources,
    role_tool_registry_factor,
)
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.common.content_hash import hash_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.baselines import B3, B4
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.experiment_hashes import (
    FIVE_ROLE_RUN_HASH_RULE,
    FIVE_ROLE_SHARED_HASH_RULE,
    FiveRoleConfigHash,
    FiveRoleSharedSettingsHash,
)
from incident_platform.experiments.inputs.hash_fields import (
    select_comparison_fields,
    select_saved_run_fields,
)
from incident_platform.experiments.inputs.input_hashes import (
    ExperimentIdentityError,
    _copy_checked_scenario,
    check_and_encode_hash_input,
    hash_event_sequence,
    input_mismatch_note,
    verify_replay_origin,
)
from incident_platform.experiments.inputs.paired_hashes import (
    check_raw_and_state_hashes,
    raw_or_state_config_id,
)
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_INCIDENT_STATE
from incident_platform.experiments.inputs.role_settings import (
    ROLE_RUN_SETTINGS,
    FiveRoleRunSettings,
    Orchestration,
    RoleConfigurationSpecific,
    dump_five_role_settings,
    parse_five_role_settings,
)
from incident_platform.experiments.runs.evidence_batch import PlannedInstance
from incident_platform.experiments.storage.paired_records import (
    B2ConfigurationSpecific,
    RawAndStateRunSettings,
    dump_raw_and_state_settings,
)
from incident_platform.experiments.storage.run_records import (
    FACTOR_IDENTITY_MISSING,
    FactorReference,
    MissingHash,
)
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    acceptance_policy_hash,
    dump_acceptance_policy,
)
from incident_platform.scenario.model import ScenarioDefinition

ROLE_SETTINGS_MISMATCH: Final = "ROLE_SETTINGS_MISMATCH"


def _reject(field: str) -> ExperimentIdentityError:
    message = input_mismatch_note(field)
    return ExperimentIdentityError((ContractViolation(
        ROLE_SETTINGS_MISMATCH, (field,), message,
    ),))


def hash_five_role_config(config: FiveRoleRunSettings) -> FiveRoleConfigHash:
    config_data = dump_five_role_settings(config)
    return FiveRoleConfigHash(
        status="computed",
        value=hash_json(select_saved_run_fields(config_data), encode=check_and_encode_hash_input),
        hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
        hash_fields=FIVE_ROLE_RUN_HASH_RULE,
    )


def hash_role_comparison_settings(config: FiveRoleRunSettings) -> FiveRoleSharedSettingsHash:
    config_data = dump_five_role_settings(config)
    common = cast(dict[str, JsonValue], config_data["common_factors"])
    fields = select_comparison_fields(common, config_data["scenario"], config.randomness.seed_policy)
    return FiveRoleSharedSettingsHash(
        status="computed",
        value=hash_json(fields, encode=check_and_encode_hash_input),
        hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
        hash_fields=FIVE_ROLE_SHARED_HASH_RULE,
    )


def check_five_role_hashes(
    config: FiveRoleRunSettings, scenario: ScenarioDefinition, *, replay_origin: object,
) -> FiveRoleRunSettings:
    checked = parse_five_role_settings(config)
    source = _copy_checked_scenario(scenario)
    for name in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(checked.scenario, name) != getattr(source, name):
            raise _reject("scenario." + name)
    if checked.scenario.event_sequence_identity != hash_event_sequence(source):
        raise _reject("scenario.event_sequence_identity")
    if checked.config_hash != hash_five_role_config(checked):
        raise _reject("config_hash")
    if checked.comparison_inputs_hash != hash_role_comparison_settings(checked):
        raise _reject("comparison_inputs_hash")
    verify_replay_origin(checked.common_factors.replay, source, replay_origin)
    return checked


def build_five_role_config(
    base: RawAndStateRunSettings, scenario: ScenarioDefinition, *,
    resources: RoleResources, orchestration: Orchestration, acceptance: AcceptancePolicyBundle,
) -> FiveRoleRunSettings:
    """Build comparable role settings from inputs checked against their source."""
    check_raw_and_state_hashes(
        base, scenario, replay_origin=datetime.fromisoformat(base.common_factors.replay.replay_origin),
    )
    if not isinstance(base.configuration_specific, B2ConfigurationSpecific):
        raise _reject("configuration_specific")
    specific = RoleConfigurationSpecific(
        reasoning_input=RUN_INPUT_INCIDENT_STATE, agent="five_roles",
        initial_state_declarations=base.configuration_specific.initial_state_declarations,
        resources=resources, orchestration=orchestration,
    )
    document = dump_raw_and_state_settings(base)
    common = cast(dict[str, JsonValue], document["common_factors"])
    common.update(
        acceptance=dump_acceptance_policy(acceptance),
        tool_registry=role_tool_registry_factor(resources).model_dump(mode="json"),
        output=OutputKind.STATE,
        validator=FactorReference.resolved(
            "full-output-acceptance", acceptance_policy_hash(acceptance),
        ).model_dump(mode="json"),
    )
    flag = B3 if isinstance(specific.orchestration, FixedWorkflowPolicy) else B4
    document.update(
        schema_id=ROLE_RUN_SETTINGS, configuration=flag,
        config_id=raw_or_state_config_id(PlannedInstance(
            scenario_id=base.scenario.scenario_id, scenario_input_id=base.scenario.scenario_input_id,
            evidence_variant=base.scenario.evidence_variant,
        ), base.repetition_index, flag),
        configuration_specific=specific.model_dump(mode="json"),
        config_hash=MissingHash.unavailable("configuration construction").model_dump(mode="json"),
        comparison_inputs_hash=MissingHash.unavailable(
            "configuration construction"
        ).model_dump(mode="json"),
    )
    checked = parse_five_role_settings(document)
    document.update(
        config_hash=hash_five_role_config(checked).model_dump(mode="json"),
        comparison_inputs_hash=hash_role_comparison_settings(checked).model_dump(mode="json"),
    )
    return parse_five_role_settings(document)


@dataclass(frozen=True)
class RoleParity:
    """A declared-input comparison only; no claim of delivered source/runtime equality."""

    status: Literal["declared_match", "not_comparable", "unverified"]
    differences: tuple[str, ...]


def compare_role_configs(
    left: FiveRoleRunSettings, right: FiveRoleRunSettings, scenario: ScenarioDefinition,
) -> RoleParity:
    configs = tuple(check_five_role_hashes(
        value, scenario, replay_origin=datetime.fromisoformat(value.common_factors.replay.replay_origin),
    ) for value in (left, right))
    first, second = configs
    if {first.configuration, second.configuration} != {B3, B4}:
        raise _reject("configuration")
    differences: list[str] = []
    left_values, right_values = dump_five_role_settings(first), dump_five_role_settings(second)
    for field in ("suite_id", "batch_id", "scenario", "repetition_index", "randomness", "common_factors"):
        left_field = check_and_encode_hash_input({"value": left_values[field]})
        right_field = check_and_encode_hash_input({"value": right_values[field]})
        if left_field != right_field:
            differences.append(field)
    a, b = first.configuration_specific, second.configuration_specific
    assert isinstance(a, RoleConfigurationSpecific) and isinstance(b, RoleConfigurationSpecific)
    for field in ("resources", "initial_state_declarations"):
        if check_and_encode_hash_input({"value": a.model_dump(mode="json")[field]}) != check_and_encode_hash_input(
            {"value": b.model_dump(mode="json")[field]}
        ):
            differences.append("configuration_specific." + field)
    # The same role executor limits apply to B3 and B4.
    for field in ("max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"):
        if getattr(a.orchestration, field) != getattr(b.orchestration, field):
            differences.append("orchestration." + field)
    if differences:
        return RoleParity("not_comparable", tuple(differences))
    unresolved = tuple(name for name in ("tool_registry", "sop", "digital_twin", "evaluation")
                       if getattr(first.common_factors, name).status == FACTOR_IDENTITY_MISSING)
    return RoleParity("unverified", unresolved) if unresolved else RoleParity("declared_match", ())
