"""Exact neutral-verifier role capability; prior owned-role families stay exact."""

from dataclasses import replace
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.common_roles import common_roles
from incident_platform.agents.roles import RoleDefinition
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.common_acceptance_record import CommonAcceptanceRecord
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
from incident_platform.output.neutral_verifier import (
    VERIFIER_PROMPT,
    NeutralVerifierProfile,
    verifier_identity,
    verifier_system_message,
)
from incident_platform.persistence.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
)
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
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_material import SourceMaterialPolicy
from incident_platform.tracing.model import ToolPolicy, TraceLimits


def neutral_roles() -> tuple[RoleDefinition, ...]:
    roles = common_roles()
    return (*roles[:-1], replace(roles[-1], version="neutral-fixed-verification-r1",
        prompt=VERIFIER_PROMPT, instructions=verifier_system_message(),
        state_fields=(), allowed_tools=(), allowed_operations=()))


class NeutralRoleProfile(FullRecord):
    schema_id: Literal["owned_role_episode_profile"]
    schema_version: Literal["4.0.0"]
    profile_id: StableId
    capability: Literal["fixed-neutral-five-role-output3-terminal-r1"]
    counting_policy: Literal["role-episode-accounting-r1"]
    source_transition_policy: Literal["owned-source-change-refresh-r1"]
    proposal_counter_policy: Literal["service-owned-admission-only"]
    response_contract: Literal["common-output3-roles-neutral-verifier-r1"]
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
    verifier: NeutralVerifierProfile

    @model_validator(mode="after")
    def _effective(self) -> Self:
        if self.roles != tuple(freeze_role(role) for role in neutral_roles()):
            raise ValueError("exact fixed neutral-verifier roles required")
        if self.timeout_ms > self.limits.max_timeout_ms or self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("actual timeout exceeds frozen installed limits")
        if exact_bytes(self.bounds) != exact_bytes(self.acceptance.policy):
            raise ValueError("acceptance and execution bounds differ")
        if exact_bytes(verifier_identity(self.verifier)) != exact_bytes(self.acceptance.assessor):
            raise ValueError("actual neutral verifier differs from common acceptance")
        for key in ("model", "settings", "limits"):
            if getattr(self, key).model_dump_json() != getattr(self.verifier, key).model_dump_json():
                raise ValueError("neutral verifier and reasoning effective resources differ")
        if self.timeout_ms != self.verifier.timeout_ms:
            raise ValueError("neutral verifier and reasoning timeouts differ")
        return self


class NeutralRoleExecution(FullRecord):
    schema_id: Literal["owned_role_episode_execution"]
    schema_version: Literal["4.0.0"]
    execution_id: StableId
    owner_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: NeutralRoleProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)):
            raise ValueError("profile hash differs from exact installed values")
        return self


class NeutralAcceptanceObserved(AcceptanceObserved):
    original_acceptance: CommonAcceptanceRecord

    @model_validator(mode="after")
    def _original(self) -> Self:
        actual, common = self.acceptance, self.original_acceptance
        observation = actual.observation
        if (observation.kind != "output3" or exact_bytes(observation.context) != exact_bytes(common.context)
            or actual.outcome != common.result.outcome or observation.output != common.result.output
            or actual.operator_decision_requested != common.result.operator_decision_requested
            or tuple(value.model_dump(mode="json") for value in actual.violations)
                != tuple(value.model_dump(mode="json") for value in common.result.violations)
            or observation.judgments != (() if common.result.verification is None else common.result.verification.judgments)):
            raise ValueError("full original common acceptance differs from owned terminal observation")
        return self


type NeutralRoleObservation = (
    EpisodeAdmitted | FiveRoleCallReserved | ToolCallObserved | SourceToolReserved
    | SourceToolObserved | SourceToolCommitted | SourceRefreshReserved | SourceRefreshObserved
    | SourceToolRefreshed | ResponseConsumed | CommonAcceptanceStarted | NeutralAcceptanceObserved
)


class NeutralRoleEvent(FullRecord):
    schema_id: Literal["owned_role_episode_event"]
    schema_version: Literal["4.0.0"]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[NeutralRoleObservation, Field(discriminator="kind")]
