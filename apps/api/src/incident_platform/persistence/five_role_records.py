"""Exact full fixed-role capability and owned output3 observations (ADR0039)."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.common_roles import common_roles
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.role_configuration import FrozenRole, freeze_role
from incident_platform.experiments.semantic_payload import PayloadScope
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
)
from incident_platform.output.common_context import CommonAcceptancePolicy, CommonOutputContext
from incident_platform.output.common_model import CommonStructuredOutput
from incident_platform.output.full_model import FullRecord
from incident_platform.output.full_validator import OutputValidationPolicy
from incident_platform.output.policy import AssessorIdentity
from incident_platform.persistence.role_episode_records import EpisodeAdmitted, ResponseConsumed
from incident_platform.persistence.role_execution_records import (
    AcceptanceObserved,
    digest,
    exact_bytes,
)
from incident_platform.persistence.role_tool_records import (
    SourceRefreshObserved,
    SourceRefreshReserved,
    SourceToolCommitted,
    SourceToolObserved,
    SourceToolRefreshed,
    SourceToolReserved,
    ToolCallObserved,
    ToolCallReserved,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_material import SourceMaterialPolicy
from incident_platform.tracing.model import ToolPolicy, TraceLimits


class FiveRoleProfile(FullRecord):
    schema_id: Literal["owned_role_episode_profile"]
    schema_version: Literal["3.0.0"]
    profile_id: StableId
    capability: Literal["fixed-five-role-output3-terminal-r1"]
    counting_policy: Literal["role-episode-accounting-r1"]
    source_transition_policy: Literal["owned-source-change-refresh-r1"]
    proposal_counter_policy: Literal["service-owned-admission-only"]
    response_contract: Literal["common-output3-role-response-r1"]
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
    acceptance: CommonAcceptancePolicy

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.roles != tuple(freeze_role(role) for role in common_roles()):
            raise ValueError("exact installed common five-role definitions required")
        if self.timeout_ms > self.limits.max_timeout_ms or self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("actual timeout exceeds frozen installed limits")
        if exact_bytes(self.bounds) != exact_bytes(self.acceptance.policy):
            raise ValueError("acceptance and execution bounds must be identical")
        if exact_bytes(self.verifier_identity()) != exact_bytes(self.acceptance.assessor):
            raise ValueError("actual verifier descriptor differs from frozen policy2")
        return self

    def verifier_identity(self) -> AssessorIdentity:
        return AssessorIdentity(kind="verification_role", implementation_id="owned-common-role-verifier",
            implementation_version="owned-common-role-verifier-r1", settings={
                "role": self.roles[-1].model_dump(mode="json"), "model": self.model.model_dump(mode="json"),
                "settings": self.settings.model_dump(mode="json"), "timeout_ms": self.timeout_ms,
                "limits": self.limits.model_dump(mode="json"),
            })


class FiveRoleExecution(FullRecord):
    schema_id: Literal["owned_role_episode_execution"]
    schema_version: Literal["3.0.0"]
    execution_id: StableId
    owner_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: FiveRoleProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)):
            raise ValueError("profile hash differs from exact installed effective values")
        return self


class FiveRoleCallReserved(ToolCallReserved):
    payload_scope: PayloadScope


class CommonAcceptanceStarted(FullRecord):
    kind: Literal["common_acceptance_started"]
    planning_call_id: StableId
    candidate: CommonStructuredOutput
    context: CommonOutputContext
    source_receipt_ids: tuple[StableId, ...]
    source_material: str
    prefix_hash: StateHashRef
    prefix_provider_calls: NonNegativeInt


# The existing terminal observation already supports exact output3 assessment.
# Its meaning is preserved; only the containing new owner/event capability changes.
type FiveRoleObservation = (
    EpisodeAdmitted | FiveRoleCallReserved | ToolCallObserved | SourceToolReserved
    | SourceToolObserved | SourceToolCommitted | SourceRefreshReserved | SourceRefreshObserved
    | SourceToolRefreshed | ResponseConsumed | CommonAcceptanceStarted | AcceptanceObserved
)


class FiveRoleEvent(FullRecord):
    schema_id: Literal["owned_role_episode_event"]
    schema_version: Literal["3.0.0"]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[FiveRoleObservation, Field(discriminator="kind")]
