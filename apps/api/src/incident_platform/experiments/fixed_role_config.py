"""Exact config4 freezes effective acceptance and five-role resources (ADR 0017)."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from incident_platform.agents.router import AdaptivePolicy
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.fixed_role_hashes import ConfigHashV4, SharedHashV4
from incident_platform.experiments.paired_records import (
    B2ConfigurationSpecific,
    InitialStateDeclarations,
)
from incident_platform.experiments.pilot_records import CommonFactorsV2, ScenarioFactorV2
from incident_platform.experiments.records import (
    ConfigurationSpecific,
    DerivedIdentity,
    ExperimentRecordError,
    FactorReference,
    RandomnessFactor,
)
from incident_platform.experiments.role_configuration import (
    RoleResources,
    role_tool_registry_factor,
)
from incident_platform.inference.model import PositiveInt
from incident_platform.output.policy import AcceptancePolicyBundle, acceptance_policy_version


class CommonFactorsV4(CommonFactorsV2):
    acceptance: AcceptancePolicyBundle

    @model_validator(mode="after")
    def _acceptance_pin(self) -> Self:
        if self.output != FactorReference.resolved("structured_output", "2.0.0"):
            raise ValueError("config4 requires the full structured output contract")
        if self.validator != FactorReference.resolved(
            "full-output-acceptance", acceptance_policy_version(self.acceptance),
        ):
            raise ValueError("validator reference must pin the complete acceptance bundle")
        return self


Orchestration = Annotated[FixedWorkflowPolicy | AdaptivePolicy, Field(discriminator="policy_id")]


class RoleConfigurationSpecific(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    reasoning_input: Literal["canonical_incident_state"]
    agent: Literal["five_roles"]
    initial_state_declarations: InitialStateDeclarations
    resources: RoleResources
    orchestration: Orchestration


SpecificV4 = Annotated[
    ConfigurationSpecific | B2ConfigurationSpecific | RoleConfigurationSpecific,
    Field(discriminator="agent"),
]


class ExperimentConfigV4(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    schema_id: Literal["experiment_config"]
    schema_version: Literal["4.0.0"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    configuration: Literal["B1", "B2", "B3", "B4"]
    repetition_index: PositiveInt
    common_factors: CommonFactorsV4
    scenario: ScenarioFactorV2
    randomness: RandomnessFactor
    configuration_specific: SpecificV4
    config_hash: Annotated[ConfigHashV4 | DerivedIdentity, Field(discriminator="status")]
    shared_factors_fingerprint: Annotated[SharedHashV4 | DerivedIdentity, Field(discriminator="status")]

    @model_validator(mode="after")
    def _configuration(self) -> Self:
        specific = self.configuration_specific
        expected = (
            "B3" if isinstance(specific.orchestration, FixedWorkflowPolicy) else "B4"
        ) if isinstance(specific, RoleConfigurationSpecific) else (
            "B2" if isinstance(specific, B2ConfigurationSpecific) else "B1"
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


def parse_experiment_config_v4(artifact: object) -> ExperimentConfigV4:
    if isinstance(artifact, BaseModel):
        artifact = detached_model(artifact, "experiment_config", ExperimentConfigV4)
    if not isinstance(artifact, Mapping):
        from incident_platform.contracts.errors import ContractViolation

        raise ExperimentRecordError("experiment_config", (
            ContractViolation("NOT_AN_OBJECT", (), "expected an object"),
        ))
    check_envelope(artifact, "experiment_config", frozenset({"4.0.0"}))
    try:
        return ExperimentConfigV4.model_validate(artifact)
    except ValidationError as exc:
        raise ExperimentRecordError("experiment_config", tuple(violations_from_pydantic(exc))) from exc


def load_experiment_config_v4_json(raw: str | bytes) -> ExperimentConfigV4:
    return parse_experiment_config_v4(strict_json_loads(raw))


def dump_experiment_config_v4(config: ExperimentConfigV4) -> dict[str, JsonValue]:
    return parse_experiment_config_v4(config).model_dump(mode="json", exclude_unset=True)
