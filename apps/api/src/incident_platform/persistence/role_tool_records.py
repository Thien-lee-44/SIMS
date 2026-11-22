"""Exact within-role source-tool capability; old episode document readers stay exact."""

from dataclasses import replace
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, model_validator

from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.experiments.role_configuration import FrozenRole, freeze_role
from incident_platform.experiments.source_tool_model import (
    SOURCE_TOOL_DECLARATIONS,
    SourceToolObservation,
)
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
    PromptReference,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.full_validator import OutputValidationPolicy
from incident_platform.persistence.role_episode_records import EpisodeAdmitted, ResponseConsumed
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_material import SourceMaterial, SourceMaterialPolicy
from incident_platform.tracing.model import FinishedEvent, StartedEvent, ToolPolicy, TraceLimits

SOURCE_TOOLS = SOURCE_TOOL_DECLARATIONS
TOOL_ROLE_PROMPT_VERSION = "nonterminal-role-tools-r1"


def tool_roles() -> tuple[RoleDefinition, ...]:
    """Explicit new effective overlay; no mutation of accepted legacy role definitions."""
    return tuple(replace(
        role,
        prompt=PromptReference(prompt_id="role-" + role.role_id,
                               prompt_version=TOOL_ROLE_PROMPT_VERSION),
        instructions=role.instructions + (
            "\nCapability: nonterminal State proposals only. Output must be null. "
            "Episode counters are application-owned. Request at most one allowed source tool "
            "per call; a tool-requesting response cannot also contain State proposals. "
            "Use the actual current basis on each continuation; never rebase an older proposal."
        ),
        allowed_tools=SOURCE_TOOLS if role.role_id in ("sop_context_retrieval", "planning") else (),
        allowed_operations=tuple(op for op in role.allowed_operations if op != "increment_routing_counter"),
    ) for role in ROLE_SET[:-1])


class ToolEpisodeProfile(FullRecord):
    schema_id: Literal["owned_role_episode_profile"]
    schema_version: Literal["2.0.0"]
    profile_id: StableId
    capability: Literal["fixed-nonterminal-source-tool-continuations-r1"]
    counting_policy: Literal["role-episode-accounting-r1"]
    source_transition_policy: Literal["owned-source-change-refresh-r1"]
    proposal_counter_policy: Literal["service-owned-admission-only"]
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    roles: tuple[FrozenRole, ...]
    source_profile: SourceToolProfile
    source_material_policy: SourceMaterialPolicy
    role_execution: RoleExecutionPolicy
    bounds: OutputValidationPolicy
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt
    trace_limits: TraceLimits
    max_tools_per_call: Literal[1]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.roles != tuple(freeze_role(r) for r in tool_roles()):
            raise ValueError("exact installed nonterminal role/tool overlay required")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("inference timeout exceeds actual frozen limit")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("tool timeout exceeds actual frozen limit")
        return self


class ToolEpisodeExecution(FullRecord):
    schema_id: Literal["owned_role_episode_execution"]
    schema_version: Literal["2.0.0"]
    execution_id: StableId
    owner_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: ToolEpisodeProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)):
            raise ValueError("profile hash differs from exact effective values")
        return self


class ToolCallReserved(FullRecord):
    kind: Literal["call_reserved"]
    request: InferenceRequest
    source_receipt_ids: tuple[StableId, ...]
    material: SourceMaterial
    source_profile: SourceToolProfile
    source_read_count: None
    source_read_availability: Literal["not_instrumented"]


class ToolCallObserved(FullRecord):
    kind: Literal["call_observed"]
    result: InferenceResult
    events: tuple[StartedEvent | FinishedEvent, ...]


class SourceToolReserved(FullRecord):
    kind: Literal["source_tool_reserved"]
    call_id: StableId
    request_ordinal: Literal[0]
    observation_receipt_id: StableId
    command_id: StableId
    refresh_receipt_id: StableId


class SourceToolObserved(FullRecord):
    kind: Literal["source_tool_observed"]
    call_id: StableId
    action_id: StableId
    status: Literal["succeeded", "rejected", "error", "timeout", "cancelled"]
    handler_invoked: StrictBool
    error_code: StableId | None
    result: SourceToolObservation | None
    events: tuple[StartedEvent | FinishedEvent, ...]

    @model_validator(mode="after")
    def _result(self) -> Self:
        if (self.status == "succeeded") != (self.result is not None):
            raise ValueError("source tool success requires its actual original result")
        if self.status == "succeeded" and (not self.handler_invoked or self.error_code is not None):
            raise ValueError("successful source tool must have entered its real handler")
        if self.status != "succeeded" and self.error_code is None:
            raise ValueError("unsuccessful source tool requires an explicit safe code")
        return self


class SourceToolCommitted(FullRecord):
    kind: Literal["source_tool_committed"]
    call_id: StableId
    before: StateBinding
    after: StateBinding
    state_receipt_id: StableId | None

    @model_validator(mode="after")
    def _transition(self) -> Self:
        if self.state_receipt_id is None:
            if self.before != self.after:
                raise ValueError("no-op source command must preserve the exact State")
        elif (self.after.run_id, self.after.incident_id, self.after.state_version) != (
            self.before.run_id, self.before.incident_id, self.before.state_version + 1,
        ):
            raise ValueError("source command must retain its actual adjacent State transition")
        return self


class SopRefreshRequest(FullRecord):
    kind: Literal["sop"]
    evaluation_id: StableId
    input: EvaluationInput


class DtRefreshRequest(FullRecord):
    kind: Literal["dt"]
    query: ContextQuery


class SourceRefreshReserved(FullRecord):
    kind: Literal["source_refresh_reserved"]
    call_id: StableId
    receipt_id: StableId
    resource_id: StableId
    operation: Literal["sop_evaluate", "sop_missing", "dt_retrieve"]
    request: Annotated[SopRefreshRequest | DtRefreshRequest, Field(discriminator="kind")]

    @model_validator(mode="after")
    def _operation(self) -> Self:
        if (self.operation == "dt_retrieve") != isinstance(self.request, DtRefreshRequest):
            raise ValueError("refresh request must preserve the actual selected source family")
        return self


class SourceRefreshObserved(FullRecord):
    kind: Literal["source_refresh_observed"]
    receipt_id: StableId
    observation: SourceToolObservation


class SourceToolRefreshed(FullRecord):
    kind: Literal["source_tool_refreshed"]
    call_id: StableId
    receipt_ids: tuple[StableId, ...]


type ToolObservation = (
    EpisodeAdmitted | ToolCallReserved | ToolCallObserved | SourceToolReserved
    | SourceToolObserved | SourceToolCommitted | SourceRefreshReserved | SourceRefreshObserved
    | SourceToolRefreshed | ResponseConsumed
)


class ToolEpisodeEvent(FullRecord):
    schema_id: Literal["owned_role_episode_event"]
    schema_version: Literal["2.0.0"]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[
        ToolObservation, Field(discriminator="kind"),
    ]
