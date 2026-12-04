"""Record the fixed order, model calls, and checks for a five-role run."""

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
from incident_platform.output.policy import AssessorIdentity, OutputValidationPolicy
from incident_platform.output.reference_output import CommonStructuredOutput
from incident_platform.output.reference_output_context import (
    CommonAcceptancePolicy,
    CommonOutputContext,
)
from incident_platform.output.semantic_payload import PayloadScope
from incident_platform.persistence.roles.role_episode_records import (
    EpisodeAdmitted,
    ResponseConsumed,
)
from incident_platform.persistence.roles.role_execution_records import AcceptanceObserved, digest
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_records import (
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
from incident_platform.tools.checked_state_sources import SourceMaterialPolicy
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.model import ToolPolicy, TraceLimits


class FiveRoleProfile(FullRecord):
    schema_id: Literal[RoleRecordKind.FIXED_PROFILE]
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
    acceptance: CommonAcceptancePolicy

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.roles != tuple(get_role_settings(role) for role in build_source_roles()):
            raise ValueError("exact installed common five-role definitions required")
        if self.timeout_ms > self.limits.max_timeout_ms or self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("A timeout exceeds the limits in the run settings.")
        if write_model_json(self.run_limits) != write_model_json(self.acceptance.policy):
            raise ValueError("acceptance and execution limits must be identical")
        if write_model_json(self.verifier_identity()) != write_model_json(self.acceptance.assessor):
            raise ValueError("The verifier does not match the saved output check rules.")
        return self

    def verifier_identity(self) -> AssessorIdentity:
        return AssessorIdentity(kind="verification_role", implementation_id="fixed_role_verifier",
            implementation_version="verify_fixed_role_reply", settings={
                "role": self.roles[-1].model_dump(mode="json"), "model": self.model.model_dump(mode="json"),
                "settings": self.settings.model_dump(mode="json"), "timeout_ms": self.timeout_ms,
                "limits": self.limits.model_dump(mode="json"),
            })


class FiveRoleExecution(FullRecord):
    schema_id: Literal[RoleRecordKind.FIXED_RUN]
    execution_id: StableId
    service_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: FiveRoleProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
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


# The final observation records the same output check as the acceptance event.
type FiveRoleObservation = (
    EpisodeAdmitted | FiveRoleCallReserved | ToolCallObserved | SourceToolReserved
    | SourceToolObserved | SourceToolCommitted | SourceRefreshReserved | SourceRefreshObserved
    | SourceToolRefreshed | ResponseConsumed | CommonAcceptanceStarted | AcceptanceObserved
)


class FiveRoleEvent(FullRecord):
    schema_id: Literal[RoleRecordKind.FIXED_STEP]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[FiveRoleObservation, Field(discriminator="kind")]
