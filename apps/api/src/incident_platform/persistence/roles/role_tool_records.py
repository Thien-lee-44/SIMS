"""Exact within-role source-tool capability; old episode document readers stay exact."""

from dataclasses import replace
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, model_validator

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.agents.role_settings import SavedRoleDefinition, get_role_settings
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_operations import READ_DIGITAL_TWIN
from incident_platform.digital_twin.context_model import ContextQuery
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
from incident_platform.output.policy import OutputValidationPolicy
from incident_platform.persistence.roles.role_episode_records import (
    EpisodeAdmitted,
    ResponseConsumed,
)
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.delta import INCREMENT_ROUTING_COUNTER
from incident_platform.tools.checked_state_sources import SourceMaterial, SourceMaterialPolicy
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED, ToolLimits
from incident_platform.tools.source_contracts import (
    SOURCE_TOOL_DECLARATIONS,
    SourceToolObservation,
)
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.model import FinishedEvent, StartedEvent, ToolPolicy, TraceLimits

ROLE_TOOL_INSTRUCTIONS = "role_tools_before_decision"


def tool_roles() -> tuple[RoleDefinition, ...]:
    """Add source tool instructions without changing the base role settings."""
    return tuple(replace(
        role,
        prompt=PromptReference(prompt_id="role-" + role.role_id,
                               instruction_set=ROLE_TOOL_INSTRUCTIONS),
        instructions=role.instructions + (
            "\nCapability: updates to the current State proposals only. Output must be null. "
            "The application keeps the counters for this role. Request at most one allowed source tool "
            "per call; a tool-requesting response cannot also contain State proposals. "
            "Use the actual current basis on each continuation; never rebase an older proposal."
        ),
        allowed_tools=(
            SOURCE_TOOL_DECLARATIONS if role.role_id in (ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING) else ()
        ),
        allowed_operations=tuple(op for op in role.allowed_operations if op != INCREMENT_ROUTING_COUNTER),
    ) for role in ROLE_SET[:-1])


class ToolEpisodeProfile(FullRecord):
    schema_id: Literal[RoleRecordKind.TOOL_PROFILE]
    profile_id: StableId
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    roles: tuple[SavedRoleDefinition, ...]
    source_profile: SourceToolProfile
    source_material_policy: SourceMaterialPolicy
    role_execution: RoleExecutionPolicy
    run_limits: OutputValidationPolicy
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt
    trace_limits: TraceLimits
    max_tools_per_call: Literal[1]

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.roles != tuple(get_role_settings(r) for r in tool_roles()):
            raise ValueError("exact installed unfinished role/tool overlay required")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("The model timeout exceeds the limit in the run settings.")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("The tool timeout exceeds the limit in the run settings.")
        return self


class ToolEpisodeExecution(FullRecord):
    schema_id: Literal[RoleRecordKind.TOOL_RUN]
    execution_id: StableId
    service_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: ToolEpisodeProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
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
        if (self.status == TOOL_CALL_SUCCEEDED) != (self.result is not None):
            raise ValueError("source tool success requires its actual original result")
        if self.status == TOOL_CALL_SUCCEEDED and (not self.handler_invoked or self.error_code is not None):
            raise ValueError("successful source tool must have entered its real handler")
        if self.status != TOOL_CALL_SUCCEEDED and self.error_code is None:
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
                raise ValueError("This source command must leave the state unchanged.")
        elif (self.after.run_id, self.after.incident_id, self.after.state_version) != (
            self.before.run_id, self.before.incident_id, self.before.state_version + 1,
        ):
            raise ValueError("The source command needs the change between the two incident states it used.")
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
        if (self.operation == READ_DIGITAL_TWIN) != isinstance(self.request, DtRefreshRequest):
            raise ValueError("A new source request must use the same source kind.")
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
    schema_id: Literal[RoleRecordKind.TOOL_STEP]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[
        ToolObservation, Field(discriminator="kind"),
    ]
