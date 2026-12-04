"""Record role actions, model calls, state changes and acceptance checks."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from incident_platform.agents.roles import RoleDefinition, RoleProfile
from incident_platform.agents.state_session import role_actor
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.claim_verdicts import CLAIM_UNSUPPORTED
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_REJECTED,
    AcceptanceResult,
)
from incident_platform.output.policy import OutputValidationPolicy
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.tracing.errors import (
    ACTION_CANCELLED_CODE,
    ACTION_VALIDATION_FAILED,
    INVALID_RESULT,
    OPERATION_ERROR,
)
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_REJECTED,
    TRACE_ACTION_SUCCEEDED,
    TRACE_ACTION_TIMED_OUT,
    TRACE_CANCELLED_REASON,
    TRACE_DECISION_ACCEPTED,
    TRACE_DECISION_HANDOFF,
    TRACE_DECISION_PROPOSED,
    TRACE_DECISION_RECOMMENDATION,
    TRACE_ERROR_REASON,
    TRACE_REJECTED_REASON,
    TRACE_TIMEOUT_REASON,
    TRACE_VERDICT_SUPPORTED,
    TRACE_VERDICT_UNCERTAIN,
    TRACE_VERDICT_UNSUPPORTED,
    ActionIssue,
    ActionIssueCode,
    AgentActor,
    AvailableInput,
    ComponentActor,
    DecisionOperation,
    DecisionResult,
    DeltaRef,
    InputLink,
    InputRef,
    LlmOperation,
    NotCommitted,
    RoleOperation,
    RoleRef,
    RoleResult,
    StateBasis,
    StateOperation,
    StateResult,
    UnavailableInput,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)
from incident_platform.tracing.session import ActionHandle, TraceSession


def actor_for(role: RoleDefinition) -> AgentActor:
    actor = role_actor(role)
    return AgentActor(
        kind="agent", agent_id=actor.actor_id,
        role=RoleRef(role_id=role.role_id, role_version=role.version),
    )


def state_basis(state: IncidentState) -> StateBasis:
    return StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=bind_incident_state(state))


def failure(
    trace: TraceSession, handle: ActionHandle, kind: str, *,
    status: str = TRACE_ACTION_REJECTED, code: ActionIssueCode = INVALID_RESULT,
) -> None:
    reason = {
        TRACE_ACTION_REJECTED: TRACE_REJECTED_REASON, TRACE_ACTION_ERROR: TRACE_ERROR_REASON,
        TRACE_ACTION_TIMED_OUT: TRACE_TIMEOUT_REASON, TRACE_ACTION_CANCELLED: TRACE_CANCELLED_REASON,
    }[status]
    trace.finish(
        handle, status=status,
        result=UnavailableResult.model_validate({
            "kind": kind, "observation": "unavailable", "reason": reason,
        }),
        issues=(ActionIssue(code=code, location=(), exception_kind=None),),
    )


def cancel_action(
    trace: TraceSession, handle: ActionHandle, kind: str, cancelled: asyncio.CancelledError,
) -> None:
    try:
        failure(trace, handle, kind, status=TRACE_ACTION_CANCELLED, code=ACTION_CANCELLED_CODE)
    # Keep the cancellation even if recording it fails.
    except (Exception, asyncio.CancelledError):  # noqa: BLE001
        cancelled.add_note("fixed workflow trace cancellation recording failed")


def begin_role(
    trace: TraceSession, role: RoleDefinition, state: IncidentState,
    *, candidate: InputRef | None = None,
) -> ActionHandle:
    actor = actor_for(role)
    assert actor.role is not None
    return trace.begin(
        actor=actor, basis=state_basis(state),
        operation=RoleOperation(kind="role_action", role=actor.role, agent_id=actor.agent_id),
        source_links=() if candidate is None else (InputLink(kind="input", reference=candidate),),
    )


def finish_role(trace: TraceSession, handle: ActionHandle, candidate: InputRef | None = None) -> None:
    trace.finish(
        handle, status=TRACE_ACTION_SUCCEEDED,
        result=RoleResult(
            kind="role_action", observation="available",
            result_input=(
                UnavailableInput(status="unavailable", reason="not_saved")
                if candidate is None else AvailableInput(status="available", reference=candidate)
            ),
        ),
    )


@dataclass(frozen=True)
class ModelCallTrace:
    handle: ActionHandle
    scope: InferenceTraceScope
    request: InferenceRequest

    def finish(self, trace: TraceSession, result: InferenceResult) -> None:
        observation = _observation(
            result, self.request, _request_observation(self.request, self.scope)
        )
        trace.finish(
            self.handle, status=observation.status, result=observation.result,
            issues=observation.issues,
        )


def begin_inference(
    trace: TraceSession, request: InferenceRequest, role: RoleDefinition,
    state: IncidentState, parent: ActionHandle,
) -> ModelCallTrace:
    scope = InferenceTraceScope(
        actor=actor_for(role), basis=state_basis(state),
        request_input=AvailableInput(
            status="available",
            reference=InputRef(input_id=request.call_id, representation="inference_request"),
        ),
        parent_action_id=parent.action_id, retry_of_action_id=None,
    )
    handle = trace.begin(
        actor=scope.actor, basis=scope.basis,
        operation=LlmOperation(kind="llm_call", request=_request_observation(request, scope)),
        parent_action_id=parent.action_id,
    )
    return ModelCallTrace(handle, scope, request)


def begin_delta(
    trace: TraceSession, delta: StateDelta, role: RoleDefinition,
    state: IncidentState, parent: ActionHandle,
) -> ActionHandle:
    return trace.begin(
        actor=actor_for(role), basis=state_basis(state),
        operation=StateOperation(
            kind="state_transition", operation="evaluate_delta",
            delta=DeltaRef(
                schema_id=delta.schema_id,
                delta_id=delta.delta_id, change_rule=delta.change_rule,
            ),
        ),
        parent_action_id=parent.action_id,
    )


def finish_delta(trace: TraceSession, handle: ActionHandle, state: IncidentState) -> None:
    trace.finish(
        handle, status=TRACE_ACTION_SUCCEEDED,
        result=StateResult(
            kind="state_transition", observation="available", after=bind_incident_state(state),
            commitment=NotCommitted(status="not-committed"),
        ),
    )


class AcceptanceTrace:
    """Record the start and result of validation and verification."""

    def __init__(
        self, trace: TraceSession, state: IncidentState, candidate: InputRef, parent: ActionHandle,
        policy: OutputValidationPolicy,
    ) -> None:
        self.trace, self.basis, self.candidate, self.parent = (
            trace, state_basis(state), candidate, parent,
        )
        self.actor = ComponentActor(kind="component", component_id="common-output-acceptance")
        saved_settings = write_stable_json(policy.model_dump(mode="json"))
        self.validation = trace.begin(
            actor=self.actor, basis=self.basis,
            operation=ValidationOperation(
                kind="validation", validator_id="full-output-validator",
                validator_settings_hash=f"sha256-{hash_bytes(saved_settings)}",
                candidate=candidate,
            ),
            parent_action_id=parent.action_id,
        )
        self.verification: ActionHandle | None = None
        self.result: AcceptanceResult | None = None

    def begin_verification(self) -> None:
        self.trace.finish(
            self.validation, status=TRACE_ACTION_SUCCEEDED,
            result=ValidationResult(
                kind="validation", observation="available", verdict="valid", finding_action_ids=(),
            ),
        )
        self.verification = self.trace.begin(
            actor=self.actor, basis=self.basis,
            operation=VerificationOperation(
                kind="verification", verifier_id="independent-role-assessor",
                verifier_version=RoleProfile.FIXED_ORDER, candidate=self.candidate,
            ),
            parent_action_id=self.parent.action_id,
        )

    def record(self, result: AcceptanceResult) -> None:
        self.result = result
        if self.verification is None:
            if result.outcome == ACCEPTANCE_REJECTED:
                self.trace.finish(
                    self.validation, status=TRACE_ACTION_SUCCEEDED,
                    result=ValidationResult(
                        kind="validation", observation="available",
                        verdict="invalid", finding_action_ids=(),
                    ),
                )
            else:
                failure(
                    self.trace, self.validation, "validation",
                    status=TRACE_ACTION_CANCELLED if result.outcome == ACCEPTANCE_CANCELLED else TRACE_ACTION_ERROR,
                    code=ACTION_CANCELLED_CODE if result.outcome == ACCEPTANCE_CANCELLED else OPERATION_ERROR,
                )
            # Explicit rejected attempt; the independent assessor was never invoked.
            self.verification = self.trace.begin(
                actor=self.actor, basis=self.basis,
                operation=VerificationOperation(
                    kind="verification", verifier_id="independent-role-assessor",
                    verifier_version=RoleProfile.FIXED_ORDER, candidate=self.candidate,
                ),
                parent_action_id=self.parent.action_id,
            )
            failure(self.trace, self.verification, "verification", code=ACTION_VALIDATION_FAILED)
        elif result.verification is not None:
            verdict: Literal["supported", "unsupported", "uncertain"] = (
                TRACE_VERDICT_SUPPORTED if result.verification.all_supported
                else TRACE_VERDICT_UNSUPPORTED if any(
                    claim_check.status == CLAIM_UNSUPPORTED for claim_check in result.verification.claim_checks
                ) else TRACE_VERDICT_UNCERTAIN
            )
            self.trace.finish(
                self.verification, status=TRACE_ACTION_SUCCEEDED,
                result=VerificationResult(
                    kind="verification", observation="available",
                    verdict=verdict, finding_action_ids=(),
                ),
            )
        else:
            failure(
                self.trace, self.verification, "verification",
                status=TRACE_ACTION_CANCELLED if result.outcome == ACCEPTANCE_CANCELLED else TRACE_ACTION_ERROR,
                code=ACTION_CANCELLED_CODE if result.outcome == ACCEPTANCE_CANCELLED else OPERATION_ERROR,
            )

    def record_output_decision(
        self, *, accepted: bool, before_publish: Callable[[], None] | None = None,
    ) -> None:
        assert self.result is not None and self.verification is not None
        if self.result.outcome not in (ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF):
            return
        handle = self.trace.begin(
            actor=self.actor, basis=self.basis,
            operation=DecisionOperation(
                kind="output_decision", candidate=self.candidate,
                validation_action_id=self.validation.action_id,
                verification_action_id=self.verification.action_id,
            ),
        )
        try:
            self.trace.finish(
                handle, status=TRACE_ACTION_SUCCEEDED,
                before_publish=before_publish,
                result=DecisionResult(
                    kind="output_decision", observation="available",
                    disposition=TRACE_DECISION_ACCEPTED if accepted else TRACE_DECISION_PROPOSED,
                    decision_status=TRACE_DECISION_RECOMMENDATION if self.result.is_accepted else TRACE_DECISION_HANDOFF,
                    acceptance_action_id=self.parent.action_id if accepted else None,
                ),
            )
        except asyncio.CancelledError as cancelled:
            cancel_action(self.trace, handle, "output_decision", cancelled)
            raise
        except Exception:  # Keep failed publication, never an accepted final.
            failure(self.trace, handle, "output_decision", status=TRACE_ACTION_ERROR, code=OPERATION_ERROR)
            raise
