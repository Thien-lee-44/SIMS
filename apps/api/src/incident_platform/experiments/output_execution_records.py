"""Exact config5 for the common bounded output3 single-agent execution path."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, JsonValue, ValidationError, field_validator, model_validator

from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.fixed_role_config import Orchestration
from incident_platform.experiments.output_config_hash import ConfigHashV5, SharedHashV5
from incident_platform.experiments.paired_records import InitialStateDeclarations
from incident_platform.experiments.pilot_records import CommonFactorsV2, ScenarioFactorV2
from incident_platform.experiments.records import (
    ArtifactRefs,
    DerivedIdentity,
    ExecutionStatus,
    ExperimentRecordError,
    FactorReference,
    FailureClass,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
)
from incident_platform.experiments.role_configuration import FrozenRole
from incident_platform.experiments.tool_resources import (
    CommonExecutionResources,
    single_agent_tool_factor,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.output.common_context import CommonAcceptancePolicy, common_policy_version
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import _json_arrays
from incident_platform.scenario.model import EvidenceVariant


class CommonFactorsV5(CommonFactorsV2):
    acceptance: CommonAcceptancePolicy
    resources: CommonExecutionResources

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.resources.inference_limits != self.inference.limits:
            raise ValueError("actual common loop limits differ from frozen inference limits")
        if self.inference.timeout_ms > self.resources.inference_limits.max_timeout_ms:
            raise ValueError("selected inference timeout exceeds its frozen port limit")
        if self.inference.seed_policy is None:
            raise ValueError("config5 requires the explicit common seed policy")
        if self.output != FactorReference.resolved("structured_output", "3.0.0"):
            raise ValueError("config5 requires exact output3")
        if self.validator != FactorReference.resolved(
            "common-output-acceptance", common_policy_version(self.acceptance)
        ):
            raise ValueError("validator must pin the full effective policy2")
        if self.tool_registry != single_agent_tool_factor(self.resources):
            raise ValueError("tool registry must pin actual registered tool contracts")
        return self


class RawSingleAgent(FullRecord):
    kind: Literal["raw_single_agent"]
    prompt: PromptReference
    instructions: NonBlankText
    reasoning_input: Literal["raw_evidence"]
    agent: Literal["single-agent-tools"]
    orchestration: Literal["bounded_tool_loop"]


class StateSingleAgent(FullRecord):
    kind: Literal["state_single_agent"]
    prompt: PromptReference
    instructions: NonBlankText
    reasoning_input: Literal["canonical_incident_state"]
    agent: Literal["single-agent-tools"]
    orchestration: Literal["bounded_tool_loop"]
    initial_state_declarations: InitialStateDeclarations


class RoleOutput3Configuration(FullRecord):
    """Declared role inputs, not a claim that an output3 role producer is installed."""

    kind: Literal["role_workflow"]
    reasoning_input: Literal["canonical_incident_state"]
    agent: Literal["five_roles"]
    initial_state_declarations: InitialStateDeclarations
    roles: tuple[FrozenRole, ...]
    orchestration: Orchestration
    response_contract: FactorReference

    @model_validator(mode="after")
    def _roles(self) -> Self:
        if tuple(role.role_id for role in self.roles) != tuple(role.role_id for role in ROLE_SET):
            raise ValueError("exact ordered five-role declarations required")
        # A declared unresolved/new response reference is not executable capability.
        # In particular, config4's output2 response codec must never be inherited.
        if self.response_contract.status == "resolved" and self.response_contract.identity != "common-output3-role-response":
            raise ValueError("output3 roles cannot select the legacy output2 response contract")
        return self


class ExperimentConfigV5(FullRecord):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["5.0.0"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    configuration: Literal["B1", "B2", "B3", "B4"]
    repetition_index: PositiveInt
    common_factors: CommonFactorsV5
    scenario: ScenarioFactorV2
    randomness: RandomnessFactor
    configuration_specific: Annotated[
        RawSingleAgent | StateSingleAgent | RoleOutput3Configuration, Field(discriminator="kind")
    ]
    config_hash: Annotated[ConfigHashV5 | DerivedIdentity, Field(discriminator="status")]
    shared_factors_fingerprint: Annotated[SharedHashV5 | DerivedIdentity, Field(discriminator="status")]

    @model_validator(mode="after")
    def _representation(self) -> Self:
        specific = self.configuration_specific
        expected = (
            "B3" if isinstance(specific.orchestration, FixedWorkflowPolicy) else "B4"
        ) if isinstance(specific, RoleOutput3Configuration) else (
            "B1" if isinstance(specific, RawSingleAgent) else "B2"
        )
        if isinstance(specific, RoleOutput3Configuration):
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


def parse_experiment_config_v5(value: object) -> ExperimentConfigV5:
    if isinstance(value, BaseModel):
        value = detached_model(value, "experiment_config", ExperimentConfigV5)
    if not isinstance(value, Mapping):
        raise ExperimentRecordError("experiment_config", (
            ContractViolation("NOT_AN_OBJECT", (), "expected an object"),
        ))
    check_envelope(value, "experiment_config", frozenset({"5.0.0"}))
    try:
        return ExperimentConfigV5.model_validate(value)
    except ValidationError as exc:
        raise ExperimentRecordError("experiment_config", tuple(violations_from_pydantic(exc))) from exc


def load_experiment_config_v5_json(raw: str | bytes) -> ExperimentConfigV5:
    return parse_experiment_config_v5(strict_json_loads(raw))


def require_single_agent_producer(config: ExperimentConfigV5) -> RawSingleAgent | StateSingleAgent:
    """Explicit capability gate; a parsed declared role configuration is not runnable."""
    checked = parse_experiment_config_v5(config)
    specific = checked.configuration_specific
    if not isinstance(specific, RawSingleAgent | StateSingleAgent):
        raise NotImplementedError("output3 B3/B4 adapters and their exact role response codec are not implemented")
    if checked.common_factors.acceptance.assessor.kind != "in_process":
        raise ValueError("model-backed common assessor accounting is not implemented")
    return specific


class RunRecordV5(FullRecord):
    """Common output3 attempt outcome, independent of a particular orchestration adapter."""

    schema_id: Literal["run_record"]
    schema_version: Literal["5.0.0"]
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2", "B3", "B4"]
    adapter_id: StableId
    adapter_version: StableId
    config_hash: ConfigHashV5
    shared_factors_fingerprint: SharedHashV5
    scenario_id: StableId
    scenario_version: StableId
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
    terminal_outcome: StableId | None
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
        completed = self.execution_status == "completed"
        if completed == (self.failure_class is not None) or (
            (self.failure_class is None) != (self.failure_details is None)
        ):
            raise ValueError("failure metadata differs from actual execution status")
        if self.failure_class is not None and {
            "timeout": "timeout", "cancelled": "cancelled",
        }.get(self.failure_class, "failed") != self.execution_status:
            raise ValueError("failure class differs from actual execution status")
        if completed == (self.terminal_outcome is None):
            raise ValueError("only completed attempts have an observed terminal outcome")
        if self.retry_of_run_id == self.run_id:
            raise ValueError("an attempt cannot retry itself")
        if self.seed is not None and self.seed_support != "supported":
            raise ValueError("unsupported effective seed cannot be fabricated")
        raw = self.configuration == "B1"
        if raw != (self.state_commit_status == "not_applicable"):
            raise ValueError("exactly raw-B1 has no State commitment")
        if self.final_basis is not None:
            basis = self.final_basis
            if isinstance(basis, BoundRawBasis):
                scope = basis.scope.selection
                identity = scope.run_id, scope.incident_id
            else:
                identity = basis.state.run_id, basis.state.incident_id
            if isinstance(basis, BoundRawBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("final basis differs from actual representation or attempt")
        if completed and (self.final_basis is None or self.state_commit_status in ("not_started", "unresolved")):
            raise ValueError("completed attempts require a confirmed final input basis")
        if completed and self.configuration == "B2" and self.state_commit_status != "confirmed_durable":
            raise ValueError("common B2 producer requires genuine durable State ownership")
        if self.state_commit_status == "unresolved" and self.final_basis is not None:
            raise ValueError("uncertain State cannot be published as a confirmed final basis")
        return self


def parse_run_record_v5(value: object) -> RunRecordV5:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected an artifact object")
    check_envelope(document, "run_record", frozenset({"5.0.0"}))
    return RunRecordV5.model_validate(document)


def load_run_record_v5_json(raw: str | bytes) -> RunRecordV5:
    return parse_run_record_v5(strict_json_loads(raw))
