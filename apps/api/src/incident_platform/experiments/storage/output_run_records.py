"""Read the settings and results for one agent using source tools."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import BaseModel, Field, JsonValue, ValidationError, field_validator, model_validator

from incident_platform.agents.role_settings import SavedRoleDefinition
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.experiment_hashes import (
    ToolRunConfigHash,
    ToolRunSharedSettingsHash,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.evidence_run_records import (
    EvidenceCaseSettings,
    EvidenceRunFactors,
)
from incident_platform.experiments.inputs.role_settings import Orchestration
from incident_platform.experiments.inputs.tool_execution_settings import (
    CommonExecutionResources,
    single_agent_tool_factor,
)
from incident_platform.experiments.storage.paired_records import InitialStateDeclarations
from incident_platform.experiments.storage.run_records import (
    NO_STATE_TO_SAVE,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_CANCELLED,
    RUN_FAILURE_TIMEOUT,
    RUN_TIMED_OUT,
    SEED_SUPPORTED,
    STATE_NOT_SAVED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
    ArtifactRefs,
    ExecutionStatus,
    ExperimentRecordError,
    FactorReference,
    FailureClass,
    MissingHash,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
    SingleAgentWithTools,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.output.full_model import FullRecord
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import _json_arrays
from incident_platform.output.reference_output import CommonBasis, RawEvidenceScopeBasis
from incident_platform.output.reference_output_context import (
    CommonAcceptancePolicy,
    common_policy_hash,
)
from incident_platform.scenario.model import EvidenceVariant


class SourceToolFactors(EvidenceRunFactors):
    acceptance: CommonAcceptancePolicy
    resources: CommonExecutionResources

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.resources.inference_limits != self.inference.limits:
            raise ValueError("actual common loop limits differ from saved inference limits")
        if self.inference.timeout_ms > self.resources.inference_limits.max_timeout_ms:
            raise ValueError("selected inference timeout exceeds its saved port limit")
        if self.inference.seed_policy is None:
            raise ValueError("source tool settings require a seed policy")
        if self.output != OutputKind.WITH_CONTEXT:
            raise ValueError("source tool runs require the current output format")
        if self.validator != FactorReference.resolved(
            "common-output-acceptance", common_policy_hash(self.acceptance)
        ):
            raise ValueError("Use the validator listed in the output review rules.")
        if self.tool_registry != single_agent_tool_factor(self.resources):
            raise ValueError("tool registry must pin actual registered tool contracts")
        return self


class RawSingleAgent(FullRecord):
    kind: Literal["raw_single_agent"]
    prompt: PromptReference
    instructions: NonBlankText
    reasoning_input: Literal["raw_evidence"]
    agent: Literal["single-agent-tools"]
    orchestration: Literal["tool_loop_with_call_limits"]


class StateSingleAgent(FullRecord):
    kind: Literal["state_single_agent"]
    prompt: PromptReference
    instructions: NonBlankText
    reasoning_input: Literal["incident_state"]
    agent: Literal["single-agent-tools"]
    orchestration: Literal["tool_loop_with_call_limits"]
    initial_state_declarations: InitialStateDeclarations


class SourceToolRoleSettings(FullRecord):
    """Settings for the roles used in an output review."""

    kind: Literal["role_workflow"]
    reasoning_input: Literal["incident_state"]
    agent: Literal["five_roles"]
    initial_state_declarations: InitialStateDeclarations
    roles: tuple[SavedRoleDefinition, ...]
    orchestration: Orchestration
    response_contract: FactorReference

    @model_validator(mode="after")
    def _roles(self) -> Self:
        if tuple(role.role_id for role in self.roles) != tuple(role.role_id for role in ROLE_SET):
            raise ValueError("exact ordered five-role declarations required")
        # A declared unresolved/new response reference is not executable capability.
        # The role must read the same output format as the source tool run.
        if self.response_contract.status == "resolved" and self.response_contract.identity != "shared_role_reply":
            raise ValueError("the role must use the response format for source tools")
        return self


ToolRunSettingsKind = Literal["tool_run_settings"]
TOOL_RUN_SETTINGS: Final = get_args(ToolRunSettingsKind)[0]


class SourceToolRunSettings(FullRecord):
    schema_id: ToolRunSettingsKind
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["workflow_check"]
    configuration: Literal["B1", "B2", "B3", "B4"]
    repetition_index: PositiveInt
    common_factors: SourceToolFactors
    scenario: EvidenceCaseSettings
    randomness: RandomnessFactor
    configuration_specific: Annotated[
        RawSingleAgent | StateSingleAgent | SourceToolRoleSettings, Field(discriminator="kind")
    ]
    config_hash: Annotated[ToolRunConfigHash | MissingHash, Field(discriminator="status")]
    comparison_inputs_hash: Annotated[ToolRunSharedSettingsHash | MissingHash, Field(discriminator="status")]

    @model_validator(mode="after")
    def _representation(self) -> Self:
        specific = self.configuration_specific
        expected = (
            B3 if isinstance(specific.orchestration, FixedWorkflowPolicy) else B4
        ) if isinstance(specific, SourceToolRoleSettings) else (
            B1 if isinstance(specific, RawSingleAgent) else B2
        )
        if isinstance(specific, SourceToolRoleSettings):
            declared = {tool.declaration for tool in self.common_factors.resources.tools}
            if any(tool not in declared for role in specific.roles for tool in role.allowed_tools):
                raise ValueError("role tool selection exceeds common installed contracts")
        if self.configuration != expected:
            raise ValueError("baseline differs from the intended input representation")
        inference = self.common_factors.inference
        if inference.settings.seed is not None:
            raise ValueError("requested seed belongs only to randomness")
        if inference.seed_policy is not None and inference.seed_policy != self.randomness.seed_policy:
            raise ValueError("common and attempt seed policies differ")
        return self


def parse_source_tool_settings(value: object) -> SourceToolRunSettings:
    if isinstance(value, BaseModel):
        value = copy_model_fields(value, TOOL_RUN_SETTINGS, SourceToolRunSettings)
    if not isinstance(value, Mapping):
        raise ExperimentRecordError(TOOL_RUN_SETTINGS, (
            ContractViolation(NOT_AN_OBJECT, (), "expected an object"),
        ))
    try:
        return SourceToolRunSettings.model_validate(value)
    except ValidationError as exc:
        raise ExperimentRecordError(TOOL_RUN_SETTINGS, tuple(violations_from_pydantic(exc))) from exc


def load_source_tool_settings_json(raw: str | bytes) -> SourceToolRunSettings:
    return parse_source_tool_settings(strict_json_loads(raw))


def require_single_agent_producer(config: SourceToolRunSettings) -> RawSingleAgent | StateSingleAgent:
    """Explicit capability gate; a parsed declared role configuration is not runnable."""
    checked = parse_source_tool_settings(config)
    specific = checked.configuration_specific
    if not isinstance(specific, RawSingleAgent | StateSingleAgent):
        raise NotImplementedError("B3 and B4 need an installed role runner for this output review.")
    if checked.common_factors.acceptance.assessor.kind != "in_process":
        raise ValueError("model-backed common assessor accounting is not implemented")
    return specific


ToolRunKind = Literal["tool_run"]
TOOL_RUN: Final = get_args(ToolRunKind)[0]


class SourceToolRunRecord(FullRecord):
    """Shared result of a run using the common output review."""

    schema_id: ToolRunKind
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2", "B3", "B4"]
    run_method: SingleAgentWithTools
    config_hash: ToolRunConfigHash
    comparison_inputs_hash: ToolRunSharedSettingsHash
    scenario_id: StableId
    scenario_input_id: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    repetition_index: PositiveInt
    seed: NonNegativeInt | None
    seed_support: SeedSupport
    trace_id: StableId
    incident_id: StableId
    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt
    execution_status: ExecutionStatus
    final_outcome: StableId | None
    failure_class: FailureClass | None
    failure_details: dict[str, JsonValue] | None
    retry_of_run_id: StableId | None
    artifact_refs: ArtifactRefs
    usage: RunUsage
    final_basis: CommonBasis | None
    state_commit_status: Literal["not_applicable", "not_started", "confirmed_durable", "confirmed_in_process", "unresolved"]

    @field_validator("failure_details", mode="before")
    @classmethod
    def _failure_arrays(cls, value: object) -> object:
        return _json_arrays(value)

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        completed = self.execution_status == RUN_COMPLETED
        if completed == (self.failure_class is not None) or (
            (self.failure_class is None) != (self.failure_details is None)
        ):
            raise ValueError("failure metadata differs from actual execution status")
        if self.failure_class is not None and {
            RUN_FAILURE_TIMEOUT: RUN_TIMED_OUT, RUN_FAILURE_CANCELLED: RUN_CANCELLED,
        }.get(self.failure_class, RUN_FAILED) != self.execution_status:
            raise ValueError("failure class differs from actual execution status")
        if completed == (self.final_outcome is None):
            raise ValueError("only completed attempts have an observed final outcome")
        if self.retry_of_run_id == self.run_id:
            raise ValueError("an attempt cannot retry itself")
        if self.seed is not None and self.seed_support != SEED_SUPPORTED:
            raise ValueError("unsupported effective seed cannot be fabricated")
        raw = self.configuration == B1
        if raw != (self.state_commit_status == NO_STATE_TO_SAVE):
            raise ValueError("Only B1 uses the status for a run that does not save incident state.")
        if self.final_basis is not None:
            basis = self.final_basis
            if isinstance(basis, RawEvidenceScopeBasis):
                scope = basis.scope.selection
                identity = scope.run_id, scope.incident_id
            else:
                identity = basis.state.run_id, basis.state.incident_id
            if isinstance(basis, RawEvidenceScopeBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("final basis differs from actual representation or attempt")
        if completed and (self.final_basis is None or self.state_commit_status in (STATE_NOT_SAVED, STATE_SAVE_UNCONFIRMED)):
            raise ValueError("completed attempts require a confirmed final input basis")
        if completed and self.configuration == B2 and self.state_commit_status != STATE_SAVED:
            raise ValueError("Producing a B2 result requires the original persistent state store.")
        if self.state_commit_status == STATE_SAVE_UNCONFIRMED and self.final_basis is not None:
            raise ValueError("uncertain State cannot be published as a confirmed final basis")
        return self


def parse_source_tool_record(value: object) -> SourceToolRunRecord:
    document = copy_source_values(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected an artifact object")
    return SourceToolRunRecord.model_validate(document)


def load_source_tool_record_json(raw: str | bytes) -> SourceToolRunRecord:
    return parse_source_tool_record(strict_json_loads(raw))
