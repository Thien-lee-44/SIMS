"""Exact live role ownership observations (ADR0033), never import capabilities."""

from hashlib import sha256
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import AfterValidator, Field, StrictStr, model_validator

from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.contracts.fields import StableId, reject_duplicates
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
from incident_platform.output.full_model import FullRecord, FullStructuredOutput
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import AcceptancePolicyBundle, AssessorIdentity
from incident_platform.output.terminal import TerminalAssessment, canonical_terminal_assessment
from incident_platform.persistence.terminal_records import CommandAcceptance
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.terminal import TerminalDecision


def exact_bytes(value: FullRecord) -> bytes:
    return rfc8785.dumps(value.model_dump(mode="json"))


def digest(value: bytes) -> StateHashRef:
    return StateHashRef(
        value=sha256(value).hexdigest(),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
    )


class OwnedRoleProfile(FullRecord):
    schema_id: Literal["owned_role_profile"]
    schema_version: Literal["1.0.0"]
    profile_id: StableId
    counting_policy: Literal["role-episode-accounting-r1"]
    capability: Literal["unchanged-state-no-tool-live-acceptance"]
    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    resources: RoleResources
    role_execution: RoleExecutionPolicy
    acceptance: AcceptancePolicyBundle

    @model_validator(mode="after")
    def _installation(self) -> Self:
        if self.resources.roles != tuple(freeze_role(role) for role in ROLE_SET):
            raise ValueError("profile must freeze the actual installed role definitions")
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("provider timeout exceeds installed limit")
        if rfc8785.dumps(self.acceptance.assessor.model_dump(mode="json")) != rfc8785.dumps(
            self.verifier_identity().model_dump(mode="json")
        ):
            raise ValueError("profile requires its exact live role verifier")
        return self

    def verifier_identity(self) -> AssessorIdentity:
        role = self.resources.roles[-1]
        return AssessorIdentity(
            kind="verification_role",
            implementation_id="owned-live-role-verifier",
            implementation_version="owned-live-role-verifier-r1",
            settings={
                "role": role.model_dump(mode="json"),
                "model": self.model.model_dump(mode="json"),
                "settings": self.settings.model_dump(mode="json"),
                "timeout_ms": self.timeout_ms,
            },
        )


class OwnedRoleExecution(FullRecord):
    schema_id: Literal["owned_role_execution"]
    schema_version: Literal["1.0.0"]
    execution_id: StableId
    owner_id: StableId
    trace_id: StableId
    basis: StateBinding
    profile: OwnedRoleProfile
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _profile_hash(self) -> Self:
        if self.profile_hash != digest(exact_bytes(self.profile)):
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
    assessment: TerminalAssessment | None
    decision: TerminalDecision | None
    final_provider_calls: NonNegativeInt

    @model_validator(mode="after")
    def _proposal(self) -> Self:
        terminal = self.acceptance.outcome in {"accepted_recommendation", "human_handoff"}
        if terminal != (self.assessment is not None and self.decision is not None):
            raise ValueError("only actual terminal acceptance retains a terminal preparation")
        if not terminal and (self.assessment is not None or self.decision is not None):
            raise ValueError("failed/nonterminal observations cannot carry terminal semantics")
        if terminal:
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
                != digest(canonical_terminal_assessment(self.assessment))
            ):
                raise ValueError("terminal preparation differs from its original live acceptance")
        return self


class OwnedRoleEvent(FullRecord):
    schema_id: Literal["owned_role_event"]
    schema_version: Literal["1.0.0"]
    execution_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[
        CallReserved | CallObserved | AcceptanceStarted | AcceptanceObserved,
        Field(discriminator="kind"),
    ]
