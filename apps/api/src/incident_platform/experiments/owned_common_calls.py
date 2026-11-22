"""Producer-owned dispatch over the installed development checkpoint publisher.

The publisher commits the new manifest's pending prefix through OwnedCheckpointStore.
It is not an importer: only this object's actual InferencePort can supply results.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime
from time import perf_counter
from typing import Literal

import rfc8785
from pydantic import BaseModel, model_validator

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.inference.model import InferenceLimits, InferenceRequest, InferenceResult
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.full_model import FullRecord
from incident_platform.output.observed_verifier import is_observed_verifier_request
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.session import TraceSession


from incident_platform.output.observed_deadline_diagnostics import observe_verifier_budgets, verifier_budget

_VERIFIER_TIMINGS = ContextVar("owned_verifier_timings", default=False)
_LOG = logging.getLogger(__name__)
VerifierTimingPhase = Literal[
    "reserve-publication", "provider", "result-publication",
    "source-recheck-before-reserve", "source-recheck-before-provider", "source-recheck-after-result",
]


@contextmanager
def observe_owned_verifier_timings() -> Iterator[None]:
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
        # Diagnostics must not replace a cancellation, error or successful return.
        with suppress(Exception):
            _LOG.warning("owned_verifier_timing phase=%s elapsed_ms=%.3f",
                         phase, (perf_counter() - started) * 1_000)


def _bytes(value: BaseModel) -> bytes:
    return rfc8785.dumps(value.model_dump(mode="json"))


class PendingCallCapture(FullRecord):
    """Nested manifest/execution observation; never independent resume authority."""

    request: InferenceRequest
    scope: InferenceTraceScope
    result: InferenceResult | None

    @model_validator(mode="after")
    def _join(self) -> "PendingCallCapture":
        result = self.result
        if result is not None and (
            result.call_id != self.request.call_id
            or _bytes(result.context) != _bytes(self.request.context)
            or _bytes(result.requested_model) != _bytes(self.request.model)
        ):
            raise ValueError("original call result differs from reserved request")
        return self


CallPublisher = Callable[[tuple[PendingCallCapture, ...]], Awaitable[None]]


class _InstalledPort(TracedInferencePort):
    """This new owner freezes its actual consumer references; legacy ports stay mutable."""

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_adapter", "_limits", "_session", "_recorder", "_clock", "_monotonic"} and hasattr(self, name):
            raise ValueError("actual owned dispatch installation changed")
        super().__setattr__(name, value)


class OwnedCommonCalls:
    """One live owner; an uncertain publication blocks all subsequent dispatch.

    Filesystem checkpoint receipts have development durability limits, not
    PostgreSQL transaction guarantees. Imported captured prefixes cannot construct
    a resumed owner. The attempt lifecycle reconciles actual installed ownership.
    """

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_port", "_trace", "_publish", "_max_calls", "_installed_limits", "_installed_provider"} and hasattr(self, name):
            raise ValueError("actual owned dispatch installation changed")
        super().__setattr__(name, value)

    def __init__(
        self, *, adapter: InferenceAdapter, limits: InferenceLimits, max_calls: int,
        trace: TraceSession, publish: CallPublisher,
        clock: Callable[[], datetime], monotonic: Callable[[], float],
    ) -> None:
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("positive frozen call reservation bound required")
        self._max_calls, self._publish = max_calls, publish
        self._trace = trace
        self._installed_limits = _bytes(limits)
        self._installed_provider = adapter.provider
        self._prefix: tuple[PendingCallCapture, ...] = ()
        self._blocked = False
        self._publication_settled = True
        self._acknowledged_result_call_id: str | None = None
        self._observed: InferenceResult | None = None
        owner = self

        class Recorder:
            def record(self, result: InferenceResult) -> None:
                if owner._observed is not None:
                    raise ValueError("one original result per reserved call required")
                owner._observed = InferenceResult.model_validate(source_snapshot(result))

        self._port = _InstalledPort(adapter, limits=limits, session=trace,
            recorder=Recorder(), clock=clock, monotonic=monotonic)

    def _check_installed(self) -> None:
        if (_bytes(self._port.limits) != self._installed_limits
            or self._port.provider != self._installed_provider):
            raise ValueError("actual owned dispatch installation changed")

    @property
    def publication_settled(self) -> bool:
        """Only acknowledgement by the actual publisher clears the owner-local latch."""
        return self._publication_settled

    def result_publication_acknowledged(self, call_id: str) -> bool:
        """Read-only timeout accounting; does not permit continuation of this owner."""
        return self._acknowledged_result_call_id == call_id

    def require_settled(self) -> None:
        """Unknown publication cannot become a definitive semantic failure."""
        if self._blocked:
            raise ValueError("owned call outcome or publication remains unresolved")
        self._check_installed()

    def require_installation(self, *, limits: InferenceLimits, max_calls: int,
                             provider: str, trace: TraceSession) -> None:
        self._check_installed()
        if (_bytes(self._port.limits) != _bytes(limits) or self._max_calls != max_calls
            or self._port.provider != provider or self._trace is not trace):
            raise ValueError("actual owned dispatch resources differ from frozen installation")

    @property
    def prefix(self) -> tuple[PendingCallCapture, ...]:
        return tuple(PendingCallCapture.model_validate(source_snapshot(value)) for value in self._prefix)

    async def _publish_current(self) -> None:
        # Keep the owner blocked until the installed receipt publisher confirms.
        await self._publish(self.prefix)

    async def invoke(
        self, request: InferenceRequest, *, scope: InferenceTraceScope,
        verify_current: Callable[[], Awaitable[None]],
    ) -> InferenceResult:
        if self._blocked or len(self._prefix) >= self._max_calls:
            raise ValueError("owned dispatch is pending, uncertain or bounded")
        capture = PendingCallCapture.model_validate({
            "request": source_snapshot(request), "scope": source_snapshot(scope), "result": None,
        })
        if any(entry.request.call_id == capture.request.call_id for entry in self._prefix):
            raise ValueError("owned original call identity cannot repeat")
        # Seal before the first await: concurrent invocations cannot share a permit.
        self._blocked = True
        self._publication_settled = False
        self._acknowledged_result_call_id = None
        timing = _VERIFIER_TIMINGS.get() and is_observed_verifier_request(capture.request)
        with _verifier_phase(timing, "source-recheck-before-reserve"):
            await verify_current()
        self._prefix = (*self._prefix, capture)
        with _verifier_phase(timing, "reserve-publication"):
            await self._publish_current()
        with _verifier_phase(timing, "source-recheck-before-provider"):
            await verify_current()
        self._check_installed()
        self._observed = None
        try:
            with _verifier_phase(timing, "provider"):
                result = await self._port.invoke(capture.request, scope=capture.scope)
        except (Exception, asyncio.CancelledError) as original:
            if self._observed is not None:
                self._prefix = (*self._prefix[:-1], PendingCallCapture(
                    request=capture.request, scope=capture.scope, result=self._observed))
                try:
                    with _verifier_phase(timing, "result-publication"):
                        await self._publish_current()
                    self._acknowledged_result_call_id = capture.request.call_id
                    self._publication_settled = True
                except (Exception, asyncio.CancelledError) as publication:  # noqa: BLE001 - original error wins
                    original.add_note(f"owned call publication unresolved: {type(publication).__name__}")
            if timing:
                verifier_budget(
                    "owned_result_cancellation_settlement",
                    cancelled=isinstance(original, asyncio.CancelledError),
                    original_result_observed=self._observed is not None,
                    original_result_status=self._observed.status if self._observed is not None else None,
                    result_publication_settled=self._publication_settled,
                )
            # Even an observed cancellation/failure is never transparently resumed.
            raise
        if self._observed is None or _bytes(self._observed) != _bytes(result):
            raise ValueError("actual port observation missing or inconsistent")
        self._prefix = (*self._prefix[:-1], PendingCallCapture(
            request=capture.request, scope=capture.scope, result=self._observed))
        with _verifier_phase(timing, "result-publication"):
            await self._publish_current()
        self._acknowledged_result_call_id = capture.request.call_id
        with _verifier_phase(timing, "source-recheck-after-result"):
            await verify_current()
        self._check_installed()
        self._blocked = False
        self._publication_settled = True
        return InferenceResult.model_validate(source_snapshot(result))
