"""Record a role's actual model call, result, and checks."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictStr, model_validator

from incident_platform.agents.role_settings import RoleResources, get_role_settings
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
)
from incident_platform.output.final_decision import (
    DecisionAssessment,
    decision_assessment_json_bytes,
)
from incident_platform.output.full_model import FullRecord, FullStructuredOutput
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import AcceptancePolicyBundle, AssessorIdentity
from incident_platform.persistence.decisions.final_decision_records import CommandAcceptance
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.final_state import FinalDecision

ROLE_CALL_VERIFIER = "role_call_verifier"
ROLE_REPLY_CHECK = "check_role_reply"


def digest(value: bytes) -> StateHashRef:
    return StateHashRef(
        value=hash_bytes(value),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
    )


class RunRoleSettings(FullRecord):
    schema_id: Literal[RoleRecordKind.CALL_SETTINGS]
    profile_id: StableId
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    resources: RoleResources
    role_execution: RoleExecutionPolicy
    acceptance: AcceptancePolicyBundle

    @model_validator(mode="after")
    def _installation(self) -> Self:
        if self.resources.roles != tuple(get_role_settings(role) for role in ROLE_SET):
            raise ValueError("settings must match the installed roles")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("provider timeout exceeds installed limit")
        if write_stable_json(self.acceptance.assessor.model_dump(mode="json")) != write_stable_json(
            self.verifier_identity().model_dump(mode="json")
        ):
            raise ValueError("settings must match the verifier installed for this run")
        return self

    def verifier_identity(self) -> AssessorIdentity:
        role = self.resources.roles[-1]
        return AssessorIdentity(
            kind="verification_role",
            implementation_id=ROLE_CALL_VERIFIER,
            implementation_version=ROLE_REPLY_CHECK,
            settings={
                "role": role.model_dump(mode="json"),
                "model": self.model.model_dump(mode="json"),
                "settings": self.settings.model_dump(mode="json"),
                "timeout_ms": self.timeout_ms,
            },
        )


class RoleRunRecord(FullRecord):
    schema_id: Literal[RoleRecordKind.CALL_RUN]
    execution_id: StableId
    service_id: StableId
    trace_id: StableId
    basis: StateBinding
    profile: RunRoleSettings
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _profile_hash(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
            raise ValueError("execution profile hash differs from effective values")
        return self


class CallReserved(FullRecord):
    kind: Literal["call_reserved"]
    request: InferenceRequest
    phase: Literal["reasoning", "verification"]


class CallObserved(FullRecord):
    kind: Literal["call_observed"]
    result: InferenceResult


class AcceptanceStarted(FullRecord):
    kind: Literal["acceptance_started"]
    candidate: FullStructuredOutput
    context: FullOutputContext
    source_receipt_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    source_material: StrictStr
    prefix_hash: StateHashRef
    prefix_provider_calls: NonNegativeInt


class AcceptanceObserved(FullRecord):
    kind: Literal["acceptance_observed"]
    acceptance: CommandAcceptance
    assessment: DecisionAssessment | None
    decision: FinalDecision | None
    final_provider_calls: NonNegativeInt

    @model_validator(mode="after")
    def _proposal(self) -> Self:
        finishes_run = self.acceptance.outcome in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF}
        if finishes_run != (self.assessment is not None and self.decision is not None):
            raise ValueError("Only a completed output check includes the saved preparation.")
        if not finishes_run and (self.assessment is not None or self.decision is not None):
            raise ValueError("A failed step or an open incident cannot record a final decision.")
        if finishes_run:
            assert self.assessment is not None and self.decision is not None
            if (
                self.assessment.outcome != self.acceptance.outcome
                or self.decision.outcome != self.acceptance.outcome
                or self.assessment.observation != self.acceptance.observation
                or self.assessment.violations != self.acceptance.violations
                or self.assessment.operator_decision_requested
                != self.acceptance.operator_decision_requested
                or self.assessment.observation.context.basis.kind != "state"
                or self.decision.basis != self.assessment.observation.context.basis.state
                or self.decision.assessment.assessment_id != self.assessment.assessment_id
                or self.decision.assessment.artifact_hash
                != digest(decision_assessment_json_bytes(self.assessment))
            ):
                raise ValueError("final decision differs from the original output check")
        return self


class RoleRunEvent(FullRecord):
    schema_id: Literal[RoleRecordKind.CALL_EVENT]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[
        CallReserved | CallObserved | AcceptanceStarted | AcceptanceObserved,
        Field(discriminator="kind"),
    ]


def role_record_id(kind: str, execution: str, ordinal: int) -> str:
    return kind + "-" + hash_bytes(f"{execution}:{ordinal}".encode())
