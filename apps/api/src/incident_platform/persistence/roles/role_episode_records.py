"""Record the start, model call, and result of one step that can continue."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.agents.role_settings import RoleResources, get_role_settings
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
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
from incident_platform.output.policy import OutputValidationPolicy
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.checked_state_sources import SourceMaterial

SCHEDULE = tuple(role.role_id for role in ROLE_SET[:-1])


class EpisodeProfile(FullRecord):
    schema_id: Literal[RoleRecordKind.BASIC_PROFILE]
    profile_id: StableId
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    resources: RoleResources
    role_execution: RoleExecutionPolicy
    run_limits: OutputValidationPolicy

    @model_validator(mode="after")
    def _installed(self) -> Self:
        if self.resources.roles != tuple(get_role_settings(r) for r in ROLE_SET):
            raise ValueError("actual fixed role definitions required")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("The timeout exceeds the model call limit in the run settings.")
        return self


class EpisodeExecution(FullRecord):
    schema_id: Literal[RoleRecordKind.BASIC_RUN]
    execution_id: StableId
    service_id: StableId
    trace_id: StableId
    initial_basis: StateBinding
    profile: EpisodeProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _hash(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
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
    schema_id: Literal[RoleRecordKind.BASIC_STEP]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[
        EpisodeAdmitted | EpisodeCallReserved | EpisodeCallObserved | ResponseConsumed,
        Field(discriminator="kind"),
    ]
