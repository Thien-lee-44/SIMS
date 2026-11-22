"""Exact bounded nonterminal episode ownership, separate from legacy live acceptance."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.role_configuration import RoleResources, freeze_role
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.full_validator import OutputValidationPolicy
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.source_material import SourceMaterial

SCHEDULE = tuple(role.role_id for role in ROLE_SET[:-1])


class EpisodeProfile(FullRecord):
    schema_id: Literal["owned_role_episode_profile"]
    schema_version: Literal["1.0.0"]
    profile_id: StableId
    capability: Literal["fixed-nonterminal-response-commands-r1"]
    counting_policy: Literal["role-episode-accounting-r1"]
    source_delivery: Literal["owned-application-material-r1"]
    proposal_counter_policy: Literal["service-owned-admission-only"]
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    resources: RoleResources
    role_execution: RoleExecutionPolicy
    bounds: OutputValidationPolicy

    @model_validator(mode="after")
    def _installed(self) -> Self:
        if self.resources.roles != tuple(freeze_role(r) for r in ROLE_SET):
            raise ValueError("actual fixed role definitions required")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("timeout exceeds frozen port limit")
        return self


class EpisodeExecution(FullRecord):
    schema_id: Literal["owned_role_episode_execution"]
    schema_version: Literal["1.0.0"]
    execution_id: StableId
    owner_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: EpisodeProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)):
            raise ValueError("profile values differ from hash")
        return self


class EpisodeAdmitted(FullRecord):
    kind: Literal["episode_admitted"]
    episode_id: StableId
    ordinal: NonNegativeInt
    before: StateBinding
    after: StateBinding
    counter_receipt_id: StableId | None


class EpisodeCallReserved(FullRecord):
    kind: Literal["call_reserved"]
    request: InferenceRequest
    source_receipt_ids: tuple[StableId, ...]
    material: SourceMaterial
    source_read_count: None
    source_read_availability: Literal["not_instrumented"]


class EpisodeCallObserved(FullRecord):
    kind: Literal["call_observed"]
    result: InferenceResult


class ResponseConsumed(FullRecord):
    kind: Literal["response_consumed"]
    command_id: StableId
    call_id: StableId
    before: StateBinding
    after: StateBinding
    proposal_receipt_ids: tuple[StableId, ...]


class EpisodeEvent(FullRecord):
    schema_id: Literal["owned_role_episode_event"]
    schema_version: Literal["1.0.0"]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[
        EpisodeAdmitted | EpisodeCallReserved | EpisodeCallObserved | ResponseConsumed,
        Field(discriminator="kind"),
    ]
