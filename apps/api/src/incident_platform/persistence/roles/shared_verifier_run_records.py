"""Record a fixed-role run that uses the shared verifier."""

from dataclasses import replace
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.role_settings import SavedRoleDefinition, get_role_settings
from incident_platform.agents.roles import RoleDefinition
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
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import OutputValidationPolicy
from incident_platform.output.reference_output_context import CommonAcceptancePolicy
from incident_platform.output.shared_verifier import (
    VERIFIER_PROMPT,
    NeutralVerifierProfile,
    verifier_identity,
    verifier_system_message,
)
from incident_platform.output.tool_run_acceptance import CommonAcceptanceRecord
from incident_platform.persistence.roles.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
)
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
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.checked_state_sources import SourceMaterialPolicy
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.model import ToolPolicy, TraceLimits


def neutral_roles() -> tuple[RoleDefinition, ...]:
    roles = build_source_roles()
    return (*roles[:-1], replace(roles[-1], version="verify_role_output",
        prompt=VERIFIER_PROMPT, instructions=verifier_system_message(),
        state_fields=(), allowed_tools=(), allowed_operations=()))


class NeutralRoleProfile(FullRecord):
    schema_id: Literal[RoleRecordKind.SEPARATE_VERIFIER_PROFILE]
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
    verifier: NeutralVerifierProfile

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.roles != tuple(get_role_settings(role) for role in neutral_roles()):
            raise ValueError("exact fixed neutral-verifier roles required")
        if self.timeout_ms > self.limits.max_timeout_ms or self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("A timeout exceeds the limits in the run settings.")
        if write_model_json(self.run_limits) != write_model_json(self.acceptance.policy):
            raise ValueError("acceptance and execution limits differ")
        if write_model_json(verifier_identity(self.verifier)) != write_model_json(self.acceptance.assessor):
            raise ValueError("actual neutral verifier differs from common acceptance")
        for key in ("model", "settings", "limits"):
            if getattr(self, key).model_dump_json() != getattr(self.verifier, key).model_dump_json():
                raise ValueError("neutral verifier and reasoning effective resources differ")
        if self.timeout_ms != self.verifier.timeout_ms:
            raise ValueError("neutral verifier and reasoning timeouts differ")
        return self


class NeutralRoleExecution(FullRecord):
    schema_id: Literal[RoleRecordKind.SEPARATE_VERIFIER_RUN]
    execution_id: StableId
    service_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: NeutralRoleProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
            raise ValueError("profile hash differs from exact installed values")
        return self


class NeutralAcceptanceObserved(AcceptanceObserved):
    original_acceptance: CommonAcceptanceRecord

    @model_validator(mode="after")
    def _original(self) -> Self:
        actual, common = self.acceptance, self.original_acceptance
        observation = actual.observation
        if (observation.kind != OutputKind.WITH_CONTEXT or write_model_json(observation.context) != write_model_json(common.context)
            or actual.outcome != common.result.outcome or observation.output != common.result.output
            or actual.operator_decision_requested != common.result.operator_decision_requested
            or tuple(value.model_dump(mode="json") for value in actual.violations)
                != tuple(value.model_dump(mode="json") for value in common.result.violations)
            or observation.claim_checks != (() if common.result.verification is None else common.result.verification.claim_checks)):
            raise ValueError("The original output check differs from the saved decision record.")
        return self


type NeutralRoleObservation = (
    EpisodeAdmitted | FiveRoleCallReserved | ToolCallObserved | SourceToolReserved
    | SourceToolObserved | SourceToolCommitted | SourceRefreshReserved | SourceRefreshObserved
    | SourceToolRefreshed | ResponseConsumed | CommonAcceptanceStarted | NeutralAcceptanceObserved
)


class NeutralRoleEvent(FullRecord):
    schema_id: Literal[RoleRecordKind.SEPARATE_VERIFIER_STEP]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[NeutralRoleObservation, Field(discriminator="kind")]
