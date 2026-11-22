"""ADR0044 exact one-role child; fixed role families remain immutable."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.common_roles import common_roles
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.role_configuration import FrozenRole, freeze_role
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
)
from incident_platform.output.common_context import CommonAcceptancePolicy
from incident_platform.output.full_model import FullRecord
from incident_platform.output.full_validator import OutputValidationPolicy
from incident_platform.output.neutral_verifier import NeutralVerifierProfile
from incident_platform.persistence.five_role_records import FiveRoleCallReserved
from incident_platform.persistence.role_episode_records import EpisodeAdmitted, ResponseConsumed
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.role_tool_records import (
    SourceRefreshObserved,
    SourceRefreshReserved,
    SourceToolCommitted,
    SourceToolObserved,
    SourceToolRefreshed,
    SourceToolReserved,
    ToolCallObserved,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_material import SourceMaterialPolicy
from incident_platform.tracing.model import ToolPolicy, TraceLimits


class SingleRoleProfile(FullRecord):
    schema_id: Literal["owned_role_episode_profile"]
    schema_version: Literal["5.0.0"]
    profile_id: StableId
    capability: Literal["parent-owned-single-role-source-tools-r1"]
    counting_policy: Literal["parent-owned-admission-r1"]
    source_transition_policy: Literal["owned-source-change-refresh-r1"]
    proposal_counter_policy: Literal["service-owned-admission-only"]
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    roles: tuple[FrozenRole, ...]
    parent_execution_id: StableId
    parent_decision_id: StableId
    initial_receipt_ids: tuple[StableId, ...]
    prior_provider_calls: NonNegativeInt
    acceptance: CommonAcceptancePolicy
    verifier: NeutralVerifierProfile
    response_contract: Literal["common-output3-roles-neutral-verifier-r1"]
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
        if len(self.roles) != 1 or self.roles[0] not in tuple(freeze_role(r) for r in common_roles()[:-1]):
            raise ValueError("one exact installed nonterminal role required")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("inference timeout exceeds actual frozen limit")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("tool timeout exceeds actual frozen limit")
        return self


class SingleRoleExecution(FullRecord):
    schema_id: Literal["owned_role_episode_execution"]
    schema_version: Literal["5.0.0"]
    execution_id: StableId
    owner_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: SingleRoleProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)):
            raise ValueError("profile hash differs from exact effective values")
        return self


class SingleRoleEvent(FullRecord):
    schema_id: Literal["owned_role_episode_event"]
    schema_version: Literal["5.0.0"]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[EpisodeAdmitted | FiveRoleCallReserved | ToolCallObserved | SourceToolReserved | SourceToolObserved | SourceToolCommitted | SourceRefreshReserved | SourceRefreshObserved | SourceToolRefreshed | ResponseConsumed, Field(discriminator="kind")]
