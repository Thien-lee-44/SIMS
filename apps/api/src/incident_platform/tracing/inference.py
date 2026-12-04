"""Record model calls when tracing is enabled."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    INFERENCE_REQUEST_INVALID,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
)
from incident_platform.inference.port import CallRecorder, InferenceAdapter, InferencePort
from incident_platform.tracing._checked import checked_model
from incident_platform.tracing.errors import (
    ACTION_CANCELLED_CODE,
    OPERATION_ERROR,
    TRACE_CALL_MISMATCH,
    TRACE_SCOPE_MISMATCH,
    TraceValidationError,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_REJECTED,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    TRACE_REJECTED_REASON,
    ActionIssue,
    Actor,
    AgentActor,
    AvailableInput,
    AvailableRequest,
    ExecutionBasis,
    InferenceObservation,
    InputAvailability,
    LlmOperation,
    LlmResult,
    RequestObservation,
    StateBasis,
    UnavailableRequest,
)
from incident_platform.tracing.session import ActionHandle, TraceSession

_START_FAILURE = "trace start recording failed; dispatch was not attempted"
_FINISH_FAILURE = "trace finish recording failed; action remains open"
_RECORDER_FAILURE = "downstream inference recorder failed"


class InferenceTraceScope(BaseModel):
    """Application-supplied scope, independent of any request or model authority."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    actor: Actor
    basis: ExecutionBasis
    request_input: InputAvailability
    parent_action_id: str | None
    retry_of_action_id: str | None


@dataclass(frozen=True, slots=True)
class _Observation:
    status: str
    result: LlmResult
    issues: tuple[ActionIssue, ...]


def _request_observation(
    request: InferenceRequest, scope: InferenceTraceScope
) -> RequestObservation:
    reference = scope.request_input
    if isinstance(reference, AvailableInput):
        return checked_model(
            AvailableRequest,
            {
                "status": "available",
                "call_id": request.call_id,
                "model": request.model,
                "prompt": request.prompt,
                "settings_id": request.settings.settings_id,
                "input": reference.reference,
                "allowed_tools": request.allowed_tools,
            },
        )
    if reference.reason != "not_saved":
        raise TraceValidationError(TRACE_CALL_MISMATCH, ("input",))
    return UnavailableRequest(status="unavailable", reason="not_saved")


def _observation(
    result: InferenceResult,
    request: InferenceRequest,
    observation: RequestObservation,
) -> _Observation:
    checked = checked_model(InferenceResult, result)
    if (checked.call_id, checked.context, checked.requested_model) != (
        request.call_id,
        request.context,
        request.model,
    ):
        raise TraceValidationError(TRACE_CALL_MISMATCH)
    inference = checked_model(
        InferenceObservation,
        {
            "call_id": checked.call_id,
            "status": checked.status,
            "requested_model": checked.requested_model,
            "resolved_model": checked.resolved_model,
            "effective_settings": checked.effective_settings,
            "adapter_invoked": checked.adapter_invoked,
            "usage": checked.usage,
            "error_code": checked.error.code if checked.error else None,
        },
    )
    issues = (
        ()
        if checked.error is None
        else (ActionIssue(code=checked.error.code, location=(), exception_kind=None),)
    )
    return _Observation(
        status={CALL_COMPLETED: TRACE_ACTION_SUCCEEDED, CALL_PROVIDER_ERROR: TRACE_ACTION_ERROR}.get(
            checked.status,
            checked.status,
        ),
        result=LlmResult(
            kind="llm_call",
            observation="available",
            inference=inference,
            request_observation=observation,
        ),
        issues=issues,
    )


class _InvocationRecorder:
    """Record the result before forwarding it to another handler."""

    def __init__(
        self,
        request: InferenceRequest,
        observation: RequestObservation,
        downstream: CallRecorder | None,
    ) -> None:
        self._request, self._request_observation, self._downstream = (
            request,
            observation,
            downstream,
        )
        self.observed: _Observation | None = None
        self.failure: Exception | asyncio.CancelledError | None = None

    def record(self, result: InferenceResult) -> None:
        try:
            if self.observed is not None or self.failure is not None:
                raise TraceValidationError(TRACE_CALL_MISMATCH)
            self.observed = _observation(result, self._request, self._request_observation)
            if self._downstream is not None:
                self._downstream.record(result)
        # Save the recorder error so the model call can raise it.
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
            self.failure = exc


class TracedInferencePort:
    """Start each call with a separate model port and trace recorder."""

    def __init__(
        self,
        adapter: InferenceAdapter,
        *,
        limits: InferenceLimits,
        session: TraceSession,
        clock: Callable[[], datetime],
        monotonic: Callable[[], float],
        recorder: CallRecorder | None = None,
    ) -> None:
        self._adapter, self._session, self._recorder = adapter, session, recorder
        self._limits = checked_model(InferenceLimits, limits)
        self._clock, self._monotonic = clock, monotonic

    @property
    def limits(self) -> InferenceLimits:
        return checked_model(InferenceLimits, self._limits)

    @property
    def provider(self) -> str:
        return self._adapter.provider

    def _request(self, request: object, scope: InferenceTraceScope) -> InferenceRequest:
        checked = checked_model(InferenceRequest, request)
        expected_version = (
            scope.basis.state.state_version if isinstance(scope.basis, StateBasis) else None
        )
        expected_role = (
            scope.actor.role.role_id
            if isinstance(scope.actor, AgentActor) and scope.actor.role is not None
            else None
        )
        context = checked.context
        if (context.run_id, context.trace_id, context.incident_id) != self._session.context_ids or (
            context.state_version != expected_version or context.role != expected_role
        ):
            raise TraceValidationError(TRACE_SCOPE_MISMATCH)
        return checked

    async def invoke(
        self, request: InferenceRequest, *, scope: InferenceTraceScope
    ) -> InferenceResult:
        scope = checked_model(InferenceTraceScope, scope)
        try:
            checked = self._request(request, scope)
            observation = _request_observation(checked, scope)
        except TraceValidationError as original:
            # Invalid request IDs never become trace identity. Independent scope must
            # still pass admission before a rejected attempt can be recorded.
            try:
                handle = self._begin(
                    scope, UnavailableRequest(status="unavailable", reason="invalid-request")
                )
            # Report the model request error even if writing its trace fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                original.add_note(_START_FAILURE)
                raise original from None
            self._finish_original(
                handle, original, TRACE_ACTION_REJECTED, TRACE_REJECTED_REASON, INFERENCE_REQUEST_INVALID
            )
            raise
        handle = self._begin(scope, observation)
        recorder = _InvocationRecorder(checked, observation, self._recorder)
        try:
            port = InferencePort(
                self._adapter,
                limits=self._limits,
                recorder=recorder,
                clock=self._clock,
                monotonic=self._monotonic,
            )
            result = await port.invoke(checked)
        except (Exception, asyncio.CancelledError) as original:
            if recorder.failure is not None:
                original.add_note(_RECORDER_FAILURE)
            self._finish_observed_or_original(handle, recorder, original)
            raise
        if recorder.failure is not None:
            self._finish_observed_or_original(handle, recorder, recorder.failure)
            raise recorder.failure
        if recorder.observed is None:
            # A broken port/recorder must never invent a successful observation.
            raise TraceValidationError(TRACE_CALL_MISMATCH)
        self._finish_observed(handle, recorder.observed)
        return result

    def _begin(self, scope: InferenceTraceScope, observation: RequestObservation) -> ActionHandle:
        return self._session.begin(
            actor=scope.actor,
            basis=scope.basis,
            operation=LlmOperation(kind="llm_call", request=observation),
            parent_action_id=scope.parent_action_id,
            retry_of_action_id=scope.retry_of_action_id,
        )

    def _finish_observed(self, handle: ActionHandle, observed: _Observation) -> None:
        self._session.finish(
            handle, status=observed.status, result=observed.result, issues=observed.issues
        )

    def _finish_observed_or_original(
        self,
        handle: ActionHandle,
        recorder: _InvocationRecorder,
        original: Exception | asyncio.CancelledError,
    ) -> None:
        if recorder.observed is not None:
            try:
                self._finish_observed(handle, recorder.observed)
            # Report the model request error even if writing its trace fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                original.add_note(_FINISH_FAILURE)
        elif recorder.failure is not None:
            # Actual result metadata was invalid: leave the start open instead of
            # replacing it with a finish record whose result is unknown.
            original.add_note(_FINISH_FAILURE)
        elif isinstance(original, asyncio.CancelledError):
            self._finish_original(handle, original, TRACE_ACTION_CANCELLED, TRACE_CANCELLED_REASON, ACTION_CANCELLED_CODE)
        else:
            self._finish_original(handle, original, "error", "operation-error", OPERATION_ERROR)

    def _finish_original(
        self,
        handle: ActionHandle,
        original: BaseException,
        status: str,
        reason: str,
        code: str,
    ) -> None:
        try:
            self._session.finish(
                handle,
                status=status,
                result={"kind": "llm_call", "observation": "unavailable", "reason": reason},
                issues=({"code": code, "location": (), "exception_kind": None},),
            )
        # Report the model request error even if writing its trace fails.
        except (Exception, asyncio.CancelledError):  # noqa: BLE001
            original.add_note(_FINISH_FAILURE)
