"""Save each call reservation before sending the model request."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, model_validator

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.inference.model import InferenceLimits, InferenceRequest, InferenceResult
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.check_source_claims import is_observed_verifier_request
from incident_platform.output.full_model import FullRecord
from incident_platform.output.verifier_timing import observe_verifier_budgets, verifier_budget
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.session import TraceSession

_VERIFIER_TIMINGS = ContextVar("log_verifier_timings", default=False)
_LOG = logging.getLogger(__name__)
VerifierTimingPhase = Literal[
    "reserve-publication", "provider", "result-publication",
    "source-recheck-before-reserve", "source-recheck-before-provider", "source-recheck-after-result",
]


@contextmanager
def log_verifier_time() -> Iterator[None]:
    """Enable operational logging for the enclosing full durable B1–B3 attempt."""
    token = _VERIFIER_TIMINGS.set(True)
    try:
        with observe_verifier_budgets():
            yield
    finally:
        _VERIFIER_TIMINGS.reset(token)


@contextmanager
def _verifier_phase(enabled: bool, phase: VerifierTimingPhase) -> Iterator[None]:
    if not enabled:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        # The error report must not replace the call result or the original exception.
        with suppress(Exception):
            _LOG.debug("verifier_phase_time phase=%s elapsed_ms=%.3f",
                         phase, (perf_counter() - started) * 1_000)


def _bytes(value: BaseModel) -> bytes:
    return write_stable_json(value.model_dump(mode="json"))


class ModelCallRecord(FullRecord):
    """Nested manifest/execution observation; never independent resume authority."""

    request: InferenceRequest
    scope: InferenceTraceScope
    result: InferenceResult | None

    @model_validator(mode="after")
    def _join(self) -> "ModelCallRecord":
        result = self.result
        if result is not None and (
            result.call_id != self.request.call_id
            or _bytes(result.context) != _bytes(self.request.context)
            or _bytes(result.requested_model) != _bytes(self.request.model)
        ):
            raise ValueError("original call result differs from reserved request")
        return self


CallPublisher = Callable[[tuple[ModelCallRecord, ...]], Awaitable[None]]


class _InstalledPort(TracedInferencePort):
    """Keep the model adapter, limits and trace settings fixed during a run."""

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_adapter", "_limits", "_session", "_recorder", "_clock", "_monotonic"} and hasattr(self, name):
            raise ValueError("the run model or trace settings changed")
        super().__setattr__(name, value)


class ModelCallRunner:
    """Send model calls for one attempt and stop if saving the result is uncertain.

    The installed runner checks saved work before it can resume an attempt.
    """

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_port", "_trace", "_publish", "_max_calls", "_installed_limits", "_installed_provider"} and hasattr(self, name):
            raise ValueError("the run model or trace settings changed")
        super().__setattr__(name, value)

    def __init__(
        self, *, adapter: InferenceAdapter, limits: InferenceLimits, max_calls: int,
        trace: TraceSession, publish: CallPublisher,
        clock: Callable[[], datetime], monotonic: Callable[[], float],
    ) -> None:
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("The call reservation limit must be a positive integer.")
        self._max_calls, self._publish = max_calls, publish
        self._trace = trace
        self._installed_limits = _bytes(limits)
        self._installed_provider = adapter.provider
        self._prefix: tuple[ModelCallRecord, ...] = ()
        self._blocked = False
        self._publication_settled = True
        self._acknowledged_result_call_id: str | None = None
        self._observed: InferenceResult | None = None
        runner = self

        class Recorder:
            def record(self, result: InferenceResult) -> None:
                if runner._observed is not None:
                    raise ValueError("one original result per reserved call required")
                runner._observed = InferenceResult.model_validate(copy_source_values(result))

        self._port = _InstalledPort(adapter, limits=limits, session=trace,
            recorder=Recorder(), clock=clock, monotonic=monotonic)

    def _check_installed(self) -> None:
        if (_bytes(self._port.limits) != self._installed_limits
            or self._port.provider != self._installed_provider):
            raise ValueError("the run model or trace settings changed")

    @property
    def publication_settled(self) -> bool:
        """Clear the recorded reply after the caller confirms it was saved."""
        return self._publication_settled

    def result_publication_acknowledged(self, call_id: str) -> bool:
        """Report whether the saved result was confirmed before the timeout."""
        return self._acknowledged_result_call_id == call_id

    def require_settled(self) -> None:
        """Unknown publication cannot become a definitive semantic failure."""
        if self._blocked:
            raise ValueError("The model call outcome or the save step is still unconfirmed.")
        self._check_installed()

    def require_installation(self, *, limits: InferenceLimits, max_calls: int,
                             provider: str, trace: TraceSession) -> None:
        self._check_installed()
        if (_bytes(self._port.limits) != _bytes(limits) or self._max_calls != max_calls
            or self._port.provider != provider or self._trace is not trace):
            raise ValueError("The model call settings differ from this run's settings.")

    @property
    def prefix(self) -> tuple[ModelCallRecord, ...]:
        return tuple(ModelCallRecord.model_validate(copy_source_values(value)) for value in self._prefix)

    async def _publish_current(self) -> None:
        # Wait for confirmation that the call record was saved.
        await self._publish(self.prefix)

    async def invoke(
        self, request: InferenceRequest, *, scope: InferenceTraceScope,
        verify_current: Callable[[], Awaitable[None]],
    ) -> InferenceResult:
        if self._blocked:
            raise ValueError("Check the previous model call and its saved result before another call.")
        if len(self._prefix) >= self._max_calls:
            raise ValueError("This run has reached its model call limit.")
        call_record = ModelCallRecord.model_validate({
            "request": copy_source_values(request), "scope": copy_source_values(scope), "result": None,
        })
        if any(entry.request.call_id == call_record.request.call_id for entry in self._prefix):
            raise ValueError("Each model call must have a different ID.")
        # Seal before the first await: concurrent invocations cannot share a permit.
        self._blocked = True
        self._publication_settled = False
        self._acknowledged_result_call_id = None
        timing = _VERIFIER_TIMINGS.get() and is_observed_verifier_request(call_record.request)
        with _verifier_phase(timing, "source-recheck-before-reserve"):
            await verify_current()
        self._prefix = (*self._prefix, call_record)
        with _verifier_phase(timing, "reserve-publication"):
            await self._publish_current()
        with _verifier_phase(timing, "source-recheck-before-provider"):
            await verify_current()
        self._check_installed()
        self._observed = None
        try:
            with _verifier_phase(timing, "provider"):
                result = await self._port.invoke(call_record.request, scope=call_record.scope)
        except (Exception, asyncio.CancelledError) as original:
            if self._observed is not None:
                self._prefix = (*self._prefix[:-1], ModelCallRecord(
                    request=call_record.request, scope=call_record.scope, result=self._observed))
                try:
                    with _verifier_phase(timing, "result-publication"):
                        await self._publish_current()
                    self._acknowledged_result_call_id = call_record.request.call_id
                    self._publication_settled = True
                # Report the first error if saving the model reply also fails.
                except (Exception, asyncio.CancelledError) as publication:  # noqa: BLE001
                    original.add_note(f"Could not confirm that the model reply was saved: {type(publication).__name__}")
            if timing:
                verifier_budget(
                    "model_result_after_cancel",
                    cancelled=isinstance(original, asyncio.CancelledError),
                    original_result_observed=self._observed is not None,
                    original_result_status=self._observed.status if self._observed is not None else None,
                    result_publication_settled=self._publication_settled,
                )
            # Even an observed cancellation/failure is never transparently resumed.
            raise
        if self._observed is None or _bytes(self._observed) != _bytes(result):
            raise ValueError("actual port observation missing or inconsistent")
        self._prefix = (*self._prefix[:-1], ModelCallRecord(
            request=call_record.request, scope=call_record.scope, result=self._observed))
        with _verifier_phase(timing, "result-publication"):
            await self._publish_current()
        self._acknowledged_result_call_id = call_record.request.call_id
        with _verifier_phase(timing, "source-recheck-after-result"):
            await verify_current()
        self._check_installed()
        self._blocked = False
        self._publication_settled = True
        return InferenceResult.model_validate(copy_source_values(result))
