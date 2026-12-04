"""Keep the settings for the five roles and the output check."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from incident_platform.agents.role_settings import (
    RoleResources,
    role_tool_registry_factor,
)
from incident_platform.agents.router import AdaptivePolicy
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.errors import NOT_AN_OBJECT, violations_from_pydantic
from incident_platform.contracts.experiment_hashes import (
    FiveRoleConfigHash,
    FiveRoleSharedSettingsHash,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.evidence_run_records import (
    EvidenceCaseSettings,
    EvidenceRunFactors,
)
from incident_platform.experiments.storage.paired_records import (
    B2ConfigurationSpecific,
    InitialStateDeclarations,
)
from incident_platform.experiments.storage.run_records import (
    ConfigurationSpecific,
    ExperimentRecordError,
    FactorReference,
    MissingHash,
    RandomnessFactor,
)
from incident_platform.inference.model import PositiveInt
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import (
    ACCEPTANCE_POLICY_ID,
    AcceptancePolicyBundle,
    acceptance_policy_hash,
)


class FiveRoleFactors(EvidenceRunFactors):
    acceptance: AcceptancePolicyBundle

    @model_validator(mode="after")
    def _acceptance_pin(self) -> Self:
        if self.output != OutputKind.STATE:
            raise ValueError("B3 settings require the full structured output format")
        if self.validator != FactorReference.resolved(
            ACCEPTANCE_POLICY_ID, acceptance_policy_hash(self.acceptance),
        ):
            raise ValueError("validator reference must pin the complete acceptance bundle")
        return self


Orchestration = Annotated[FixedWorkflowPolicy | AdaptivePolicy, Field(discriminator="policy_id")]


class RoleConfigurationSpecific(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    reasoning_input: Literal["incident_state"]
    agent: Literal["five_roles"]
    initial_state_declarations: InitialStateDeclarations
    resources: RoleResources
    orchestration: Orchestration


RunSettingsByAgent = Annotated[
    ConfigurationSpecific | B2ConfigurationSpecific | RoleConfigurationSpecific,
    Field(discriminator="agent"),
]


RoleRunSettingsKind = Literal["role_run_settings"]
ROLE_RUN_SETTINGS: Final = get_args(RoleRunSettingsKind)[0]


class FiveRoleRunSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    schema_id: RoleRunSettingsKind
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["workflow_check"]
    configuration: Literal["B1", "B2", "B3", "B4"]
    repetition_index: PositiveInt
    common_factors: FiveRoleFactors
    scenario: EvidenceCaseSettings
    randomness: RandomnessFactor
    configuration_specific: RunSettingsByAgent
    config_hash: Annotated[FiveRoleConfigHash | MissingHash, Field(discriminator="status")]
    comparison_inputs_hash: Annotated[FiveRoleSharedSettingsHash | MissingHash, Field(discriminator="status")]

    @model_validator(mode="after")
    def _configuration(self) -> Self:
        specific = self.configuration_specific
        expected = (
            B3 if isinstance(specific.orchestration, FixedWorkflowPolicy) else B4
        ) if isinstance(specific, RoleConfigurationSpecific) else (
            B2 if isinstance(specific, B2ConfigurationSpecific) else B1
        )
        if self.configuration != expected:
            raise ValueError("configuration differs from its declared execution policy")
        if isinstance(specific, RoleConfigurationSpecific) and (
            self.common_factors.tool_registry != role_tool_registry_factor(specific.resources)
        ):
            raise ValueError("tool registry reference must pin the effective role tool contracts")
        inference = self.common_factors.inference
        if inference.settings.seed is not None:
            raise ValueError("requested seed belongs only to randomness")
        if inference.seed_policy is not None and inference.seed_policy != self.randomness.seed_policy:
            raise ValueError("common and attempt seed policies differ")
        return self


def parse_five_role_settings(artifact: object) -> FiveRoleRunSettings:
    if isinstance(artifact, BaseModel):
        artifact = copy_model_fields(artifact, ROLE_RUN_SETTINGS, FiveRoleRunSettings)
    if not isinstance(artifact, Mapping):
        from incident_platform.contracts.errors import ContractViolation

        raise ExperimentRecordError(ROLE_RUN_SETTINGS, (
            ContractViolation(NOT_AN_OBJECT, (), "expected an object"),
        ))
    try:
        return FiveRoleRunSettings.model_validate(artifact)
    except ValidationError as exc:
        raise ExperimentRecordError(ROLE_RUN_SETTINGS, tuple(violations_from_pydantic(exc))) from exc


def load_five_role_settings_json(raw: str | bytes) -> FiveRoleRunSettings:
    return parse_five_role_settings(strict_json_loads(raw))


def dump_five_role_settings(config: FiveRoleRunSettings) -> dict[str, JsonValue]:
    return parse_five_role_settings(config).model_dump(mode="json", exclude_unset=True)
