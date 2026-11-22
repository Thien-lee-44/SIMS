"""Exact effective resources for runnable common-verifier B1/B2/B3 adoption."""

from collections.abc import Mapping
from hashlib import sha256
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import BaseModel, Field, model_validator

from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6, SharedHashV6
from incident_platform.experiments.paired_records import InitialStateDeclarations
from incident_platform.experiments.pilot_records import CommonFactorsV2, ScenarioFactorV2
from incident_platform.experiments.records import DerivedIdentity, FactorReference, RandomnessFactor
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.experiments.tool_resources import SingleAgentResources
from incident_platform.inference.model import InferenceLimits, PositiveInt
from incident_platform.output.common_context import CommonAcceptancePolicy, common_policy_version
from incident_platform.output.full_model import FullRecord
from incident_platform.output.neutral_verifier import NeutralVerifierProfile, verifier_identity
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.model import ToolPolicy, TraceLimits


def exact(value: BaseModel) -> bytes:
    return rfc8785.dumps(value.model_dump(mode="json"))


class SharedPhysicalResources(FullRecord):
    source_profile: SourceToolProfile
    tools: tuple[FrozenTool, ...]
    inference_limits: InferenceLimits
    max_calls: PositiveInt
    max_tools_per_call: Literal[1]
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt
    trace_limits: TraceLimits

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("source timeout exceeds actual installed tool bounds")
        names = tuple(tool.declaration.name for tool in self.tools)
        if names != tuple(sorted(set(names))):
            raise ValueError("actual common tool catalog must be distinct and sorted")
        return self


class CommonFactorsV6(CommonFactorsV2):
    resources: SharedPhysicalResources
    acceptance: CommonAcceptancePolicy
    verifier: NeutralVerifierProfile

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if exact(self.resources.inference_limits) != exact(self.inference.limits):
            raise ValueError("common physical inference limits differ")
        if exact(self.model) != exact(self.verifier.model) or exact(self.inference.limits) != exact(self.verifier.limits):
            raise ValueError("actual verifier must share reasoning model and physical limits")
        if self.inference.timeout_ms != self.verifier.timeout_ms:
            raise ValueError("actual verifier timeout differs from common reasoning timeout")
        if exact(verifier_identity(self.verifier)) != exact(self.acceptance.assessor):
            raise ValueError("installed neutral verifier differs from full acceptance policy")
        if self.output != FactorReference.resolved("structured_output", "3.0.0"):
            raise ValueError("common benchmark requires native output3")
        if self.validator != FactorReference.resolved("common-output-acceptance", common_policy_version(self.acceptance)):
            raise ValueError("validator must bind exact effective policy2")
        catalog_factor = FactorReference.resolved("common-read-only-tools", "sha256-" + sha256(
            rfc8785.dumps([tool.model_dump(mode="json") for tool in self.resources.tools])
        ).hexdigest())
        if self.tool_registry != catalog_factor:
            raise ValueError("tool registry differs from actual common frozen contracts")
        if self.resources.tool_limits.max_attempts > 2:
            raise ValueError("selected shared native single-agent transport supports at most two tool entries")
        if self.resources.max_calls != self.acceptance.policy.max_agent_calls:
            raise ValueError("physical reservation bound must match common acceptance call bound")
        return self


class SingleAgentConfigurationV6(FullRecord):
    kind: Literal["single_agent"]
    reasoning_input: Literal["raw_evidence", "canonical_incident_state"]
    resources: SingleAgentResources
    initial_state_declarations: InitialStateDeclarations | None
    counting_policy: Literal["actual-source-handler-count-r1"]

    @model_validator(mode="after")
    def _representation(self) -> Self:
        if (self.reasoning_input == "raw_evidence") != (self.initial_state_declarations is None):
            raise ValueError("raw B1 has no State declarations; B2 requires them")
        return self


class FixedRoleConfigurationV6(FullRecord):
    kind: Literal["fixed_roles"]
    profile: NeutralRoleProfile
    initial_state_declarations: InitialStateDeclarations
    orchestration: FixedWorkflowPolicy

    @model_validator(mode="after")
    def _orchestration(self) -> Self:
        limits = self.profile.role_execution.model_dump(mode="json")
        if any(getattr(self.orchestration, key) != value for key, value in limits.items()):
            raise ValueError("scheduler limits differ from actual installed role profile")
        return self


class ExperimentConfigV6(FullRecord):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["6.0.0"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    configuration: Literal["B1", "B2", "B3"]
    repetition_index: PositiveInt
    common_factors: CommonFactorsV6
    scenario: ScenarioFactorV2
    randomness: RandomnessFactor
    configuration_specific: Annotated[SingleAgentConfigurationV6 | FixedRoleConfigurationV6, Field(discriminator="kind")]
    config_hash: Annotated[ConfigHashV6 | DerivedIdentity, Field(discriminator="status")]
    shared_factors_fingerprint: Annotated[SharedHashV6 | DerivedIdentity, Field(discriminator="status")]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        common, specific = self.common_factors, self.configuration_specific
        expected = "B3" if isinstance(specific, FixedRoleConfigurationV6) else (
            "B1" if specific.reasoning_input == "raw_evidence" else "B2")
        if self.configuration != expected:
            raise ValueError("baseline differs from its actual runnable representation")
        if common.inference.settings.seed is not None or common.inference.seed_policy != self.randomness.seed_policy:
            raise ValueError("requested seed belongs only to the frozen randomization")
        effective = common.inference.settings.model_copy(update={"seed": self.randomness.requested_seed})
        if exact(effective) != exact(common.verifier.settings):
            raise ValueError("actual verifier settings differ from effective common settings")
        if isinstance(specific, SingleAgentConfigurationV6):
            resources = specific.resources
            for name in SharedPhysicalResources.model_fields:
                if rfc8785.dumps(resources.model_dump(mode="json")[name]) != rfc8785.dumps(common.resources.model_dump(mode="json")[name]):
                    raise ValueError(f"single-agent physical factor differs: {name}")
        else:
            profile = specific.profile
            for name, shared in (("model", common.model), ("settings", effective),
                                 ("limits", common.inference.limits), ("acceptance", common.acceptance),
                                 ("verifier", common.verifier)):
                if exact(getattr(profile, name)) != exact(shared):
                    raise ValueError(f"role effective common factor differs: {name}")
            if profile.timeout_ms != common.inference.timeout_ms:
                raise ValueError("role timeout differs from common factor")
            for name in ("source_profile", "tool_limits", "tool_policy", "tool_timeout_ms", "trace_limits", "max_tools_per_call"):
                if rfc8785.dumps(profile.model_dump(mode="json")[name]) != rfc8785.dumps(common.resources.model_dump(mode="json")[name]):
                    raise ValueError(f"role physical factor differs: {name}")
            catalog = tuple(tool.declaration for tool in common.resources.tools)
            if any(tool not in catalog for role in profile.roles for tool in role.allowed_tools):
                raise ValueError("role tools exceed actual common catalog")
        return self


def parse_experiment_config_v6(value: object) -> ExperimentConfigV6:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("exact config6 object required")
    check_envelope(document, "experiment_config", frozenset({"6.0.0"}))
    return ExperimentConfigV6.model_validate(document)


def load_experiment_config_v6_json(raw: str | bytes) -> ExperimentConfigV6:
    return parse_experiment_config_v6(strict_json_loads(raw))
