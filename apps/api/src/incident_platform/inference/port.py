"""Check model request limits and record every call outcome."""

import asyncio
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol, get_args, runtime_checkable

from pydantic import TypeAdapter, ValidationError

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import MAX_STABLE_ID_LENGTH, StableId
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.timestamps import normalize_timestamp
from incident_platform.inference.model import (
    ADAPTER_FAILURE,
    CALL_CANCELLED,
    CALL_COMPLETED,
    CALL_ERROR_CANCELLED,
    CALL_ERROR_PROVIDER,
    CALL_ERROR_TIMEOUT,
    CALL_PROVIDER_ERROR,
    CALL_REJECTED,
    CALL_TIMED_OUT,
    INFERENCE_REQUEST_INVALID,
    INPUT_TOO_LARGE,
    INVALID_ADAPTER_RESPONSE,
    MODEL_OUTPUT_TOO_LARGE,
    PROVIDER_MISMATCH,
    SETTING_NAMES,
    TIMEOUT_TOO_LONG,
    TOO_MANY_TOOLS,
    UNREGISTERED_TOOL_REQUEST,
    AdapterResponse,
    CallError,
    CallStatus,
    EffectiveSetting,
    ErrorCode,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
    Measurement,
    ModelIdentity,
    Timing,
    ToolRequest,
    Usage,
)
from incident_platform.inference.model_reply_progress import (
    observe_adapter_call,
    provider_reply_status,
    transport_deadline_armed,
    transport_termination,
)
from incident_platform.output.verifier_timing import deadline_remaining_ms, verifier_budget

Clock = Callable[[], datetime]
Monotonic = Callable[[], float]
_STABLE_ID = TypeAdapter(StableId)
_NOT_STABLE_ID_CHARS = re.compile(r"[^A-Za-z0-9._:-]+")


class ProviderError(Exception):
    """Raised by an adapter for a provider-side failure. Only the provider code and
    retryability are recorded; the message never is."""

    def __init__(self, *, provider_code: str | None = None, retryable: bool | None = None) -> None:
        # Checked here, inside the adapter, so a malformed code surfaces as that adapter's
        # failure instead of breaking the port's error record.
        if provider_code is not None:
            _STABLE_ID.validate_python(provider_code)
        if retryable is not None and not isinstance(retryable, bool):
            raise TypeError("retryable must be a bool or None")
        super().__init__("provider error")
        self.provider_code = provider_code
        self.retryable = retryable


class InferenceAdapter(Protocol):
    """One provider/model integration. It must not keep conversation state."""

    @property
    def provider(self) -> str: ...

    async def generate(self, request: InferenceRequest) -> AdapterResponse: ...


@runtime_checkable
class SizedInferenceAdapter(Protocol):
    """Opt-in complete provider-input accounting before adapter admission."""

    def input_size(self, request: InferenceRequest) -> int: ...


OpenAIReplyProblem = Literal[
    "incomplete_max_output_tokens", "incomplete_content_filter", "incomplete_other",
    "refusal", "response_envelope_invalid",
]
OPENAI_REPLY_PROBLEMS: frozenset[str] = frozenset(get_args(OpenAIReplyProblem))


class AdapterResponseRejected(Exception):
    """A post-call protocol rejection; payload is untrusted until the port checks it."""

    def __init__(
        self,
        code: Literal["INVALID_ADAPTER_RESPONSE", "OUTPUT_TOO_LARGE", "UNREGISTERED_TOOL_REQUEST"],
        metadata: AdapterResponse | None = None,
        *,
        rejection_subtype: OpenAIReplyProblem | None = None,
    ) -> None:
        super().__init__("adapter response rejected")
        self.code, self.metadata = code, metadata
        self.rejection_subtype = rejection_subtype


class CallRecorder(Protocol):
    """Receives every attempt's result, including cancelled ones, for RunRecord/trace.

    `record` runs on the event loop and must not block: append in memory or hand the
    result to a queue that another task persists (review of #86). An exception it
    raises reaches the port's caller, except during cancellation, where the
    cancellation propagates and the failure is attached to it as a note.
    """

    def record(self, result: InferenceResult) -> None: ...


class InMemoryCallRecorder:
    """Non-blocking recorder that keeps results in call order (tests, runner buffers)."""

    def __init__(self) -> None:
        self._results: list[InferenceResult] = []

    def record(self, result: InferenceResult) -> None:
        self._results.append(result)

    @property
    def results(self) -> tuple[InferenceResult, ...]:
        return tuple(self._results)


class InferenceRequestError(ArtifactRejectedError):
    """The caller built an invalid request; no provider call was attempted."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} inference-request violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"violations": [violation.to_dict() for violation in self.violations]}


def _utc_now() -> datetime:
    return datetime.now(UTC)


_NO_RESPONSE_USAGE = Usage(
    input_tokens=Measurement.unavailable("no-provider-response"),
    output_tokens=Measurement.unavailable("no-provider-response"),
    provider_latency_ms=Measurement.unavailable("no-provider-response"),
)


@dataclass(frozen=True, slots=True)
class _CallInProgress:
    request: InferenceRequest
    started_at: str
    started: float


class InferencePort:
    def __init__(
        self,
        adapter: InferenceAdapter,
        *,
        limits: InferenceLimits,
        recorder: CallRecorder | None = None,
        clock: Clock = _utc_now,
        monotonic: Monotonic = time.monotonic,
    ) -> None:
        # Copy/construct APIs bypass validation, so the limits are revalidated here.
        self._limits = InferenceLimits.model_validate(limits.model_dump())
        self._adapter = adapter
        self._recorder = recorder
        self._clock = clock
        self._monotonic = monotonic

    @property
    def limits(self) -> InferenceLimits:
        """The validated limits, so a batch can be checked before any call."""
        return self._limits

    @property
    def provider(self) -> str:
        return self._adapter.provider

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        """Run one call. Rejections, timeouts and provider errors become results; task
        cancellation is recorded and then always re-raised."""
        from incident_platform.tracing.run_logs import run_logs_active

        checked = _check_request(request)
        with observe_adapter_call(checked, keep_status=run_logs_active()):
            return await self._invoke_checked(checked)

    async def _invoke_checked(self, checked: InferenceRequest) -> InferenceResult:
        call = _CallInProgress(checked, self._utc_text(), self._read_monotonic())

        rejection = self._request_rejection(checked)
        if rejection is not None:
            transport_termination("application_request_rejected")
            return self._finish(call, CALL_REJECTED, _error(rejection), adapter_invoked=False)

        deadline = asyncio.timeout(checked.timeout_ms / 1000)
        adapter_call: asyncio.Future[AdapterResponse] | None = None
        try:
            async with deadline:
                transport_deadline_armed()
                if checked.context.role == ROLE_VERIFICATION:
                    verifier_budget("model_call_deadline_armed", remaining_ms=deadline_remaining_ms(deadline))
                adapter_call = asyncio.ensure_future(self._adapter.generate(checked))
                # Shielded, so the caller's cancellation and the deadline reach the port
                # itself: an adapter that suppresses CancelledError cannot hide either
                # one (review of #86). The adapter task is cancelled in `finally`.
                raw = await asyncio.shield(adapter_call)
        except TimeoutError as exc:
            if deadline.expired():
                transport_termination("application_model_call_deadline", "TimeoutError")
                if checked.context.role == ROLE_VERIFICATION:
                    verifier_budget("model_call_deadline_expired", remaining_ms=deadline_remaining_ms(deadline))
                return self._finish(call, CALL_TIMED_OUT, _error(CALL_ERROR_TIMEOUT))
            transport_termination("adapter_timeout_exception", "TimeoutError")
            # The adapter raised TimeoutError itself, before the port's deadline.
            return self._finish(call, CALL_PROVIDER_ERROR, _error(ADAPTER_FAILURE, exc))
        except asyncio.CancelledError as cancelled:
            transport_termination("caller_or_outer_supervisor_cancelled", "CancelledError")
            if checked.context.role == ROLE_VERIFICATION:
                verifier_budget("model_call_cancelled", deadline_expired=deadline.expired(),
                                remaining_ms=deadline_remaining_ms(deadline))
            self._record_cancellation(call, cancelled)
            raise
        except AdapterResponseRejected as exc:
            transport_termination("adapter_response_rejected", "AdapterResponseRejected")
            return self._rejected_response(call, exc)
        except ProviderError as exc:
            transport_termination("provider_result_error", "ProviderError")
            return self._finish(call, CALL_PROVIDER_ERROR, _provider_error(exc))
        # Adapters wrap arbitrary SDK errors whose messages may echo credentials or input,
        # so any failure becomes a recorded result with the exception type only.
        except Exception as exc:  # noqa: BLE001
            return self._finish(call, CALL_PROVIDER_ERROR, _error(ADAPTER_FAILURE, exc))
        finally:
            if adapter_call is not None:
                _abandon(adapter_call)
        transport_termination("adapter_response_returned")
        return self._accept(call, raw)

    def _request_rejection(self, request: InferenceRequest) -> ErrorCode | None:
        limits = self._limits
        if request.model.provider != self._adapter.provider:
            return PROVIDER_MISMATCH
        if request.timeout_ms > limits.max_timeout_ms:
            return TIMEOUT_TOO_LONG
        if len(request.allowed_tools) > limits.max_tools:
            return TOO_MANY_TOOLS
        size = request.input_size()
        if isinstance(self._adapter, SizedInferenceAdapter):
            size = self._adapter.input_size(request)
            if type(size) is not int or size < request.input_size():
                raise InferenceRequestError(
                    (
                        ContractViolation(
                            INFERENCE_REQUEST_INVALID,
                            (),
                            "adapter input accounting is invalid",
                        ),
                    )
                )
        if size > limits.max_input_chars:
            return INPUT_TOO_LARGE
        return None

    def _rejected_response(
        self, call: _CallInProgress, exc: AdapterResponseRejected
    ) -> InferenceResult:
        code: ErrorCode = exc.code
        allowed = {INVALID_ADAPTER_RESPONSE, MODEL_OUTPUT_TOO_LARGE, UNREGISTERED_TOOL_REQUEST}
        if type(code) is not str or code not in allowed:
            code = INVALID_ADAPTER_RESPONSE
        metadata = None
        if exc.metadata is not None:
            try:
                metadata = AdapterResponse.model_validate(copy_source_values(exc.metadata))
            # Flag invalid reply data without including it in the error.
            except Exception:  # noqa: BLE001
                code = INVALID_ADAPTER_RESPONSE
        subtype = exc.rejection_subtype
        safe_subtype = (
            subtype if code == INVALID_ADAPTER_RESPONSE and call.request.model.provider == "openai"
            and type(subtype) is str and subtype in OPENAI_REPLY_PROBLEMS else None
        )
        if metadata is None:
            return self._finish(call, CALL_REJECTED, _error(code, provider_code=safe_subtype))
        settings_valid = _settings_match(call.request, metadata.effective_settings)
        if metadata.resolved_model.provider != call.request.model.provider:
            code = PROVIDER_MISMATCH
        if not settings_valid:
            code = INVALID_ADAPTER_RESPONSE
        return self._finish_response_rejection(
            call, code, metadata, settings_valid=settings_valid, provider_code=safe_subtype,
        )

    def _record_cancellation(self, call: _CallInProgress, cancelled: BaseException) -> None:
        # Send the original cancellation to the caller. Attach any recording error to it.
        # Catch a second CancelledError from the recorder. Let SystemExit and
        # KeyboardInterrupt reach the caller.
        try:
            self._finish(call, CALL_CANCELLED, _error(CALL_ERROR_CANCELLED))
        # Add a note to the cancellation if recording it fails.
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
            cancelled.add_note(
                f"inference port could not record cancelled call {call.request.call_id}: "
                f"{safe_exception_type_name(exc)}"
            )

    def _accept(self, call: _CallInProgress, raw: object) -> InferenceResult:
        try:
            response = AdapterResponse.model_validate(raw)
        except ValidationError:
            return self._finish(call, CALL_REJECTED, _error(INVALID_ADAPTER_RESPONSE))
        request = call.request
        settings_valid = _settings_match(request, response.effective_settings)
        rejection: ErrorCode | None = None
        if (
            response.output_size() > self._limits.max_output_chars
            or len(response.tool_requests) > self._limits.max_tool_requests
        ):
            rejection = MODEL_OUTPUT_TOO_LARGE
        elif response.resolved_model.provider != request.model.provider:
            rejection = PROVIDER_MISMATCH
        elif not settings_valid:
            rejection = INVALID_ADAPTER_RESPONSE
        elif not _tools_allowed(request, response.tool_requests):
            rejection = UNREGISTERED_TOOL_REQUEST
        if rejection is not None:
            return self._finish_response_rejection(
                call, rejection, response, settings_valid=settings_valid
            )
        return self._finish(
            call,
            CALL_COMPLETED,
            None,
            resolved_model=response.resolved_model,
            usage=response.usage,
            effective_settings=response.effective_settings,
            completion_text=response.completion_text,
            tool_requests=response.tool_requests,
            finish_reason=response.finish_reason,
        )

    def _finish_response_rejection(
        self,
        call: _CallInProgress,
        code: ErrorCode,
        response: AdapterResponse,
        *,
        settings_valid: bool,
        provider_code: str | None = None,
    ) -> InferenceResult:
        # Keep measurements, never the rejected completion or tool requests (#76 AC2).
        return self._finish(
            call,
            CALL_REJECTED,
            _error(code, provider_code=provider_code if code == INVALID_ADAPTER_RESPONSE else None),
            resolved_model=response.resolved_model,
            usage=response.usage,
            effective_settings=response.effective_settings if settings_valid else (),
        )

    def _finish(
        self,
        call: _CallInProgress,
        status: CallStatus,
        error: CallError | None,
        *,
        adapter_invoked: bool = True,
        resolved_model: ModelIdentity | None = None,
        usage: Usage = _NO_RESPONSE_USAGE,
        effective_settings: tuple[EffectiveSetting, ...] = (),
        completion_text: str | None = None,
        tool_requests: tuple[ToolRequest, ...] = (),
        finish_reason: str | None = None,
    ) -> InferenceResult:
        elapsed = self._read_monotonic() - call.started
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("the monotonic clock must be finite and non-decreasing")
        result = InferenceResult(
            call_id=call.request.call_id,
            context=call.request.context,
            status=status,
            requested_model=call.request.model,
            resolved_model=resolved_model,
            effective_settings=effective_settings,
            completion_text=completion_text,
            tool_requests=tool_requests,
            finish_reason=finish_reason,
            usage=usage,
            timing=Timing(
                started_at=call.started_at,
                finished_at=self._utc_text(),
                duration_ms=round(elapsed * 1000),
            ),
            error=error,
            adapter_invoked=adapter_invoked,
        )
        _log_model_result(result)
        if self._recorder is not None:
            self._recorder.record(result)
        return result

    def _read_monotonic(self) -> float:
        # Like a naive wall clock, a broken timing source is a programming error.
        value = self._monotonic()
        if not math.isfinite(value):
            raise ValueError("the monotonic clock must be finite and non-decreasing")
        return value

    def _utc_text(self) -> str:
        moment = self._clock()
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError("the inference clock must return timezone-aware datetimes")
        return normalize_timestamp(moment.astimezone(UTC).isoformat())


def _log_model_result(result: InferenceResult) -> None:
    from incident_platform.tracing.run_logs import (
        LOG_CODE_PROVIDER_FAILED,
        LOG_CODE_REPLY_INVALID,
        LOG_CODE_TIMEOUT,
        LOG_EVENT_MODEL_DONE,
        LOG_EVENT_MODEL_FAILED,
        LOG_EVENT_MODEL_REJECTED,
        LOG_EVENT_MODEL_TIMEOUT,
        LOG_FAILED,
        Code,
        EventName,
        Result,
        run_logs_active,
        write_run_log,
    )

    if not run_logs_active():
        return
    if result.status == CALL_TIMED_OUT:
        name: EventName = LOG_EVENT_MODEL_TIMEOUT
        code: Code | None = LOG_CODE_TIMEOUT
        outcome: Result = LOG_FAILED
    elif result.status == CALL_REJECTED:
        name, code, outcome = LOG_EVENT_MODEL_REJECTED, LOG_CODE_REPLY_INVALID, LOG_FAILED
    elif result.status == CALL_PROVIDER_ERROR:
        name, code, outcome = LOG_EVENT_MODEL_FAILED, LOG_CODE_PROVIDER_FAILED, LOG_FAILED
    else:
        name, code, outcome = LOG_EVENT_MODEL_DONE, None, result.status
    seen, provider_status = provider_reply_status() if result.adapter_invoked else (None, None)
    write_run_log(name, code=code, result=outcome, duration_ms=result.timing.duration_ms,
                  headers_seen=seen, provider_status=provider_status)


def _abandon[T](adapter_call: asyncio.Future[T]) -> None:
    """Stop an adapter call the port no longer waits for. A misbehaving adapter may
    ignore the cancellation and keep running; its outcome is then discarded, and read
    once so that asyncio does not report it as never retrieved."""
    if not adapter_call.done():
        adapter_call.cancel()
    adapter_call.add_done_callback(_discard_outcome)


def _discard_outcome[T](adapter_call: asyncio.Future[T]) -> None:
    if not adapter_call.cancelled():
        adapter_call.exception()


def _check_request(request: object) -> InferenceRequest:
    # Callers can make a copy without checking its fields.
    try:
        return InferenceRequest.model_validate(request)
    except ValidationError as exc:
        raise InferenceRequestError(tuple(violations_from_pydantic(exc))) from exc


def safe_exception_type_name(exc: BaseException) -> str | None:
    """The exception class name as a StableId, or None when nothing of it survives.

    Class names are arbitrary strings, so they are mapped onto the StableId alphabet
    and length instead of being trusted (review of #86).
    """
    name = _NOT_STABLE_ID_CHARS.sub("-", type(exc).__name__)[:MAX_STABLE_ID_LENGTH]
    return name.strip("._:-") or None


def _error(
    code: ErrorCode, exc: BaseException | None = None, *, provider_code: str | None = None,
) -> CallError:
    return CallError(
        code=code,
        error_type=safe_exception_type_name(exc) if exc is not None else None,
        provider_code=provider_code,
        retryable=None,
    )


def _provider_error(exc: ProviderError) -> CallError:
    try:
        return CallError(
            code=CALL_ERROR_PROVIDER,
            error_type=safe_exception_type_name(exc),
            provider_code=exc.provider_code,
            retryable=exc.retryable,
        )
    except ValidationError:
        # Attributes changed after construction; record the failure without them.
        return _error(ADAPTER_FAILURE, exc)


def _settings_match(
    request: InferenceRequest, effective: tuple[EffectiveSetting, ...]
) -> bool:
    """Every setting is accounted for once and echoes what was requested (#76 AC2)."""
    by_name = {setting.name: setting for setting in effective}
    if len(by_name) != len(effective) or set(by_name) != set(SETTING_NAMES):
        return False
    return all(
        by_name[name].requested == request.settings.requested(name) for name in SETTING_NAMES
    )


def _tools_allowed(request: InferenceRequest, tool_requests: tuple[ToolRequest, ...]) -> bool:
    # Model output cannot authorize an unregistered tool.
    allowed = {tool.key for tool in request.allowed_tools}
    return all(tool.declaration.key in allowed for tool in tool_requests)
