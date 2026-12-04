"""exact one-role child; fixed role families remain immutable."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.role_settings import SavedRoleDefinition, get_role_settings
from incident_platform.agents.source_roles import build_source_roles
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import OutputValidationPolicy
from incident_platform.output.reference_output_context import CommonAcceptancePolicy
from incident_platform.output.shared_verifier import NeutralVerifierProfile
from incident_platform.persistence.roles.five_role_records import FiveRoleCallReserved
from incident_platform.persistence.roles.role_episode_records import (
    EpisodeAdmitted,
    ResponseConsumed,
)
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_records import (
    SourceRefreshObserved,
    SourceRefreshReserved,
    SourceToolCommitted,
    SourceToolObserved,
    SourceToolRefreshed,
    SourceToolReserved,
    ToolCallObserved,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.checked_state_sources import SourceMaterialPolicy
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.model import ToolPolicy, TraceLimits


class SingleRoleProfile(FullRecord):
    schema_id: Literal[RoleRecordKind.CHILD_PROFILE]
    profile_id: StableId
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    roles: tuple[SavedRoleDefinition, ...]
    parent_execution_id: StableId
    parent_decision_id: StableId
    initial_receipt_ids: tuple[StableId, ...]
    prior_provider_calls: NonNegativeInt
    acceptance: CommonAcceptancePolicy
    verifier: NeutralVerifierProfile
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
        if len(self.roles) != 1 or self.roles[0] not in tuple(get_role_settings(r) for r in build_source_roles()[:-1]):
            raise ValueError("Choose one installed role that can propose state changes.")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("The model timeout exceeds the limit in the run settings.")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("The tool timeout exceeds the limit in the run settings.")
        return self


class SingleRoleExecution(FullRecord):
    schema_id: Literal[RoleRecordKind.CHILD_RUN]
    execution_id: StableId
    service_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: SingleRoleProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
            raise ValueError("profile hash differs from exact effective values")
        return self


class SingleRoleEvent(FullRecord):
    schema_id: Literal[RoleRecordKind.CHILD_STEP]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[EpisodeAdmitted | FiveRoleCallReserved | ToolCallObserved | SourceToolReserved | SourceToolObserved | SourceToolCommitted | SourceRefreshReserved | SourceRefreshObserved | SourceToolRefreshed | ResponseConsumed, Field(discriminator="kind")]
