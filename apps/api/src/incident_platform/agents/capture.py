"""Actual #97 Phase A stage hooks over TraceSession, without empirical interpretation."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from incident_platform.agents.roles import RoleDefinition
from incident_platform.agents.state_session import role_actor
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.output.acceptance import AcceptanceResult
from incident_platform.output.full_validator import FULL_OUTPUT_VALIDATOR_VERSION
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    ComponentActor,
    DeltaRef,
    Diagnostic,
    DiagnosticCode,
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
    TerminalOperation,
    TerminalResult,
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
    return StateBasis(kind="incident_state", state=bind_incident_state(state))


def failure(
    trace: TraceSession, handle: ActionHandle, kind: str, *,
    status: str = "rejected", code: DiagnosticCode = "INVALID_RESULT",
) -> None:
    reason = {
        "rejected": "rejected-before-result", "error": "operation-error",
        "timeout": "timeout", "cancelled": "cancelled",
    }[status]
    trace.finish(
        handle, status=status,
        result=UnavailableResult.model_validate({
            "kind": kind, "observation": "unavailable", "reason": reason,
        }),
        diagnostics=(Diagnostic(code=code, location=(), exception_kind=None),),
    )


def cancel_action(
    trace: TraceSession, handle: ActionHandle, kind: str, cancelled: asyncio.CancelledError,
) -> None:
    try:
        failure(trace, handle, kind, status="cancelled", code="CANCELLED")
    except (Exception, asyncio.CancelledError):  # noqa: BLE001 - original cancellation wins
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
        handle, status="succeeded",
        result=RoleResult(
            kind="role_action", observation="available",
            result_input=(
                UnavailableInput(status="unavailable", reason="not-retained")
                if candidate is None else AvailableInput(status="available", reference=candidate)
            ),
        ),
    )


@dataclass(frozen=True)
class InferenceCapture:
    handle: ActionHandle
    scope: InferenceTraceScope
    request: InferenceRequest

    def finish(self, trace: TraceSession, result: InferenceResult) -> None:
        observation = _observation(
            result, self.request, _request_observation(self.request, self.scope)
        )
        trace.finish(
            self.handle, status=observation.status, result=observation.result,
            diagnostics=observation.diagnostics,
        )


def begin_inference(
    trace: TraceSession, request: InferenceRequest, role: RoleDefinition,
    state: IncidentState, parent: ActionHandle,
) -> InferenceCapture:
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
    return InferenceCapture(handle, scope, request)


def begin_delta(
    trace: TraceSession, delta: StateDelta, role: RoleDefinition,
    state: IncidentState, parent: ActionHandle,
) -> ActionHandle:
    return trace.begin(
        actor=actor_for(role), basis=state_basis(state),
        operation=StateOperation(
            kind="state_transition", operation="evaluate_delta",
            delta=DeltaRef(
                schema_id=delta.schema_id, schema_version=delta.schema_version,
                delta_id=delta.delta_id, transition_rules_version=delta.transition_rules_version,
            ),
        ),
        parent_action_id=parent.action_id,
    )


def finish_delta(trace: TraceSession, handle: ActionHandle, state: IncidentState) -> None:
    trace.finish(
        handle, status="succeeded",
        result=StateResult(
            kind="state_transition", observation="available", after=bind_incident_state(state),
            commitment=NotCommitted(status="not-committed"),
        ),
    )


class AcceptanceCapture:
    """The assessor/recorder seams bracket the actual common validation and verification."""

    def __init__(
        self, trace: TraceSession, state: IncidentState, candidate: InputRef, parent: ActionHandle,
    ) -> None:
        self.trace, self.basis, self.candidate, self.parent = (
            trace, state_basis(state), candidate, parent,
        )
        self.actor = ComponentActor(kind="component", component_id="common-output-acceptance")
        self.validation = trace.begin(
            actor=self.actor, basis=self.basis,
            operation=ValidationOperation(
                kind="validation", validator_id="full-output-validator",
                validator_version=FULL_OUTPUT_VALIDATOR_VERSION, candidate=candidate,
            ),
            parent_action_id=parent.action_id,
        )
        self.verification: ActionHandle | None = None
        self.result: AcceptanceResult | None = None

    def begin_verification(self) -> None:
        self.trace.finish(
            self.validation, status="succeeded",
            result=ValidationResult(
                kind="validation", observation="available", verdict="valid", finding_action_ids=(),
            ),
        )
        self.verification = self.trace.begin(
            actor=self.actor, basis=self.basis,
            operation=VerificationOperation(
                kind="verification", verifier_id="independent-role-assessor",
                verifier_version="fixed-roles-r1", candidate=self.candidate,
            ),
            parent_action_id=self.parent.action_id,
        )

    def record(self, result: AcceptanceResult) -> None:
        self.result = result
        if self.verification is None:
            if result.outcome == "rejected":
                self.trace.finish(
                    self.validation, status="succeeded",
                    result=ValidationResult(
                        kind="validation", observation="available",
                        verdict="invalid", finding_action_ids=(),
                    ),
                )
            else:
                failure(
                    self.trace, self.validation, "validation",
                    status="cancelled" if result.outcome == "cancelled" else "error",
                    code="CANCELLED" if result.outcome == "cancelled" else "OPERATION_ERROR",
                )
            # Explicit rejected attempt; the independent assessor was never invoked.
            self.verification = self.trace.begin(
                actor=self.actor, basis=self.basis,
                operation=VerificationOperation(
                    kind="verification", verifier_id="independent-role-assessor",
                    verifier_version="fixed-roles-r1", candidate=self.candidate,
                ),
                parent_action_id=self.parent.action_id,
            )
            failure(self.trace, self.verification, "verification", code="VALIDATION_FAILED")
        elif result.verification is not None:
            verdict: Literal["supported", "unsupported", "uncertain"] = (
                "supported" if result.verification.all_supported
                else "unsupported" if any(
                    judgment.status == "unsupported" for judgment in result.verification.judgments
                ) else "uncertain"
            )
            self.trace.finish(
                self.verification, status="succeeded",
                result=VerificationResult(
                    kind="verification", observation="available",
                    verdict=verdict, finding_action_ids=(),
                ),
            )
        else:
            failure(
                self.trace, self.verification, "verification",
                status="cancelled" if result.outcome == "cancelled" else "error",
                code="CANCELLED" if result.outcome == "cancelled" else "OPERATION_ERROR",
            )

    def terminal(
        self, *, accepted: bool, before_publish: Callable[[], None] | None = None,
    ) -> None:
        assert self.result is not None and self.verification is not None
        if self.result.outcome not in ("accepted_recommendation", "human_handoff"):
            return
        handle = self.trace.begin(
            actor=self.actor, basis=self.basis,
            operation=TerminalOperation(
                kind="terminal_decision", candidate=self.candidate,
                validation_action_id=self.validation.action_id,
                verification_action_id=self.verification.action_id,
            ),
        )
        try:
            self.trace.finish(
                handle, status="succeeded",
                before_publish=before_publish,
                result=TerminalResult(
                    kind="terminal_decision", observation="available",
                    disposition="accepted" if accepted else "proposal",
                    terminal_status="final_recommendation" if self.result.is_accepted else "handoff",
                    acceptance_action_id=self.parent.action_id if accepted else None,
                ),
            )
        except asyncio.CancelledError as cancelled:
            cancel_action(self.trace, handle, "terminal_decision", cancelled)
            raise
        except Exception:  # Retain failed publication, never an accepted terminal.
            failure(self.trace, handle, "terminal_decision", status="error", code="OPERATION_ERROR")
            raise
