"""Exact effective resources for runnable common-verifier B1/B2/B3 adoption."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import Field, model_validator

from incident_platform.agents.role_settings import SavedToolDefinition
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.baselines import B1, B2, B3
from incident_platform.contracts.experiment_hashes import (
    BenchmarkConfigHash,
    BenchmarkSharedSettingsHash,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.evidence_run_records import (
    EvidenceCaseSettings,
    EvidenceRunFactors,
)
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_RAW_EVIDENCE
from incident_platform.experiments.inputs.tool_execution_settings import SingleAgentResources
from incident_platform.experiments.storage.paired_records import InitialStateDeclarations
from incident_platform.experiments.storage.run_records import (
    FactorReference,
    MissingHash,
    RandomnessFactor,
)
from incident_platform.inference.model import InferenceLimits, PositiveInt
from incident_platform.output.full_model import FullRecord
from incident_platform.output.model import OutputKind
from incident_platform.output.reference_output_context import (
    CommonAcceptancePolicy,
    common_policy_hash,
)
from incident_platform.output.shared_verifier import NeutralVerifierProfile, verifier_identity
from incident_platform.persistence.roles.shared_verifier_run_records import NeutralRoleProfile
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.model import ToolPolicy, TraceLimits


class SharedPhysicalResources(FullRecord):
    source_profile: SourceToolProfile
    tools: tuple[SavedToolDefinition, ...]
    inference_limits: InferenceLimits
    max_calls: PositiveInt
    max_tools_per_call: Literal[1]
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt
    trace_limits: TraceLimits

    @model_validator(mode="after")
    def _check_tool_settings(self) -> Self:
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("source timeout exceeds actual installed tool limits")
        names = tuple(tool.declaration.name for tool in self.tools)
        if names != tuple(sorted(set(names))):
            raise ValueError("actual common tool catalog must be distinct and sorted")
        return self


class ModelBenchmarkFactors(EvidenceRunFactors):
    resources: SharedPhysicalResources
    acceptance: CommonAcceptancePolicy
    verifier: NeutralVerifierProfile

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if write_model_json(self.resources.inference_limits) != write_model_json(self.inference.limits):
            raise ValueError("common physical inference limits differ")
        if write_model_json(self.model) != write_model_json(self.verifier.model) or write_model_json(self.inference.limits) != write_model_json(self.verifier.limits):
            raise ValueError("actual verifier must share reasoning model and physical limits")
        if self.inference.timeout_ms != self.verifier.timeout_ms:
            raise ValueError("actual verifier timeout differs from common reasoning timeout")
        if write_model_json(verifier_identity(self.verifier)) != write_model_json(self.acceptance.assessor):
            raise ValueError("installed neutral verifier differs from full acceptance policy")
        if self.output != OutputKind.WITH_CONTEXT:
            raise ValueError("The benchmark requires output with evidence, procedure and building references.")
        if self.validator != FactorReference.resolved("common-output-acceptance", common_policy_hash(self.acceptance)):
            raise ValueError("Use the validator listed in the output review rules.")
        catalog_factor = FactorReference.resolved("common-read-only-tools", "sha256-" + hash_bytes(
            write_stable_json([tool.model_dump(mode="json") for tool in self.resources.tools])
        ))
        if self.tool_registry != catalog_factor:
            raise ValueError("tool registry differs from actual common saved contracts")
        if self.resources.tool_limits.max_attempts > 2:
            raise ValueError("B1 and B2 allow up to two tool call attempts.")
        if self.resources.max_calls != self.acceptance.policy.max_agent_calls:
            raise ValueError("The call reservation limit must match the output check's call limit.")
        return self


class SingleAgentBenchmarkSettings(FullRecord):
    kind: Literal["single_agent"]
    reasoning_input: Literal["raw_evidence", "incident_state"]
    resources: SingleAgentResources
    initial_state_declarations: InitialStateDeclarations | None
    counting_policy: Literal["count-source-tool-calls"]

    @model_validator(mode="after")
    def _representation(self) -> Self:
        if (self.reasoning_input == RUN_INPUT_RAW_EVIDENCE) != (self.initial_state_declarations is None):
            raise ValueError("B1 uses raw evidence. B2 needs the incident state settings.")
        return self


class FiveRoleBenchmarkSettings(FullRecord):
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


ModelTestSettingsKind = Literal["model_test_settings"]
MODEL_TEST_SETTINGS: Final = get_args(ModelTestSettingsKind)[0]


class ModelBenchmarkRunSettings(FullRecord):
    schema_id: ModelTestSettingsKind
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["workflow_check"]
    configuration: Literal["B1", "B2", "B3"]
    repetition_index: PositiveInt
    common_factors: ModelBenchmarkFactors
    scenario: EvidenceCaseSettings
    randomness: RandomnessFactor
    configuration_specific: Annotated[SingleAgentBenchmarkSettings | FiveRoleBenchmarkSettings, Field(discriminator="kind")]
    config_hash: Annotated[BenchmarkConfigHash | MissingHash, Field(discriminator="status")]
    comparison_inputs_hash: Annotated[BenchmarkSharedSettingsHash | MissingHash, Field(discriminator="status")]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        common, specific = self.common_factors, self.configuration_specific
        expected = B3 if isinstance(specific, FiveRoleBenchmarkSettings) else (
            B1 if specific.reasoning_input == RUN_INPUT_RAW_EVIDENCE else B2)
        if self.configuration != expected:
            raise ValueError("baseline differs from its actual runnable representation")
        if common.inference.settings.seed is not None or common.inference.seed_policy != self.randomness.seed_policy:
            raise ValueError("requested seed belongs only to the checked randomization")
        effective = common.inference.settings.model_copy(update={"seed": self.randomness.requested_seed})
        if write_model_json(effective) != write_model_json(common.verifier.settings):
            raise ValueError("actual verifier settings differ from effective common settings")
        if isinstance(specific, SingleAgentBenchmarkSettings):
            resources = specific.resources
            for name in SharedPhysicalResources.model_fields:
                if write_stable_json(resources.model_dump(mode="json")[name]) != write_stable_json(common.resources.model_dump(mode="json")[name]):
                    raise ValueError(f"single-agent physical factor differs: {name}")
        else:
            profile = specific.profile
            for name, shared in (("model", common.model), ("settings", effective),
                                 ("limits", common.inference.limits), ("acceptance", common.acceptance),
                                 ("verifier", common.verifier)):
                if write_model_json(getattr(profile, name)) != write_model_json(shared):
                    raise ValueError(f"role effective common factor differs: {name}")
            if profile.timeout_ms != common.inference.timeout_ms:
                raise ValueError("role timeout differs from common factor")
            for name in ("source_profile", "tool_limits", "tool_policy", "tool_timeout_ms", "trace_limits", "max_tools_per_call"):
                if write_stable_json(profile.model_dump(mode="json")[name]) != write_stable_json(common.resources.model_dump(mode="json")[name]):
                    raise ValueError(f"role physical factor differs: {name}")
            catalog = tuple(tool.declaration for tool in common.resources.tools)
            if any(tool not in catalog for role in profile.roles for tool in role.allowed_tools):
                raise ValueError("role tools exceed actual common catalog")
        return self


def parse_model_benchmark_settings(value: object) -> ModelBenchmarkRunSettings:
    document = copy_source_values(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected a benchmark settings object")
    return ModelBenchmarkRunSettings.model_validate(document)


def load_model_benchmark_settings_json(raw: str | bytes) -> ModelBenchmarkRunSettings:
    return parse_model_benchmark_settings(strict_json_loads(raw))
