"""Record OpenAI request progress without reading headers or body text."""
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from typing import TypedDict

import httpx

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.inference.model import InferenceRequest


class OpenAIReplyProgress(TypedDict):
    call_index: int
    case_call_index: int | None
    case_id: str | None
    condition: str | None
    baseline: str | None
    repetition: int | None
    attempt: int | None
    phase: str
    stage: str
    elapsed_ms: int
    application_call_timeout_ms: int
    elapsed_since_deadline_armed_ms: int | None
    http_headers_observed: bool
    http_status: int | None
    termination: str | None
    exception_class: str | None


@dataclass
class _Observer:
    emit: Callable[[OpenAIReplyProgress], None]
    calls: int = 0


@dataclass
class _BenchmarkScope:
    case_id: str
    condition: str
    baseline: str
    repetition: int
    attempt: int
    calls: int = 0


@dataclass
class _Call:
    observer: _Observer | None
    index: int
    phase: str
    timeout_ms: int
    start: float
    scope: _BenchmarkScope | None = None
    case_call_index: int | None = None
    deadline_start: float | None = None
    stage: str = "request_validation"
    http_status: int | None = None
    finished: bool = False


_observer: ContextVar[_Observer | None] = ContextVar("openai_transport_observer", default=None)
_current: ContextVar[_Call | None] = ContextVar("openai_transport_call", default=None)


_benchmark_scope: ContextVar[_BenchmarkScope | None] = ContextVar("openai_transport_benchmark_scope", default=None)


def transport_observation_enabled() -> bool:
    return _observer.get() is not None


@contextmanager
def observe_benchmark_transport_attempt(
    *, case_id: str, condition: str, baseline: str, repetition: int, attempt: int,
) -> Iterator[None]:
    if not transport_observation_enabled():
        yield
        return
    token = _benchmark_scope.set(_BenchmarkScope(case_id, condition, baseline, repetition, attempt))
    try:
        yield
    finally:
        _benchmark_scope.reset(token)


@contextmanager
def watch_responses_progress(on_progress: Callable[[OpenAIReplyProgress], None]) -> Iterator[None]:
    token = _observer.set(_Observer(on_progress))
    try:
        yield
    finally:
        _observer.reset(token)


@contextmanager
def observe_adapter_call(
    request: InferenceRequest, *, keep_status: bool = False,
) -> Iterator[None]:
    observer = _observer.get()
    if (observer is None and not keep_status) or request.model.provider != "openai":
        yield
        return
    if observer is not None:
        observer.calls += 1
    phase = "verification" if request.context.role == ROLE_VERIFICATION else "reasoning"
    scope = _benchmark_scope.get()
    if scope is not None:
        scope.calls += 1
    token = _current.set(_Call(observer, observer.calls if observer is not None else 0, phase, request.timeout_ms, monotonic(),
                               scope=scope, case_call_index=scope.calls if scope is not None else None))
    try:
        transport_stage("request_validation")
        yield
    finally:
        call = _current.get()
        if call is not None:
            call.finished = True
        _current.reset(token)


def _emit(call: _Call, *, termination: str | None = None, exception_class: str | None = None) -> None:
    if call.observer is None:
        return
    now = monotonic()
    try:
        scope = call.scope
        call.observer.emit({
            "call_index": call.index, "case_call_index": call.case_call_index,
            "case_id": scope.case_id if scope is not None else None,
            "condition": scope.condition if scope is not None else None,
            "baseline": scope.baseline if scope is not None else None,
            "repetition": scope.repetition if scope is not None else None,
            "attempt": scope.attempt if scope is not None else None,
            "phase": call.phase, "stage": call.stage,
            "elapsed_ms": max(0, int((now - call.start) * 1000)),
            "application_call_timeout_ms": call.timeout_ms,
            "elapsed_since_deadline_armed_ms": (
                max(0, int((now - call.deadline_start) * 1000)) if call.deadline_start is not None else None
            ),
            "http_headers_observed": call.http_status is not None, "http_status": call.http_status,
            "termination": termination, "exception_class": exception_class,
        })
    # A failed progress callback must not stop the model request.
    except Exception:  # noqa: BLE001
        from incident_platform.tracing.run_logs import (
            LOG_PROBLEM_TRANSPORT_OBSERVER_FAILED,
            report_log_problem,
        )

        report_log_problem(LOG_PROBLEM_TRANSPORT_OBSERVER_FAILED)


def transport_stage(stage: str) -> None:
    call = _current.get()
    if call is not None and not call.finished:
        call.stage = stage
        _emit(call)


def transport_deadline_armed() -> None:
    call = _current.get()
    if call is not None and not call.finished:
        call.deadline_start = monotonic()
        transport_stage("adapter_task_scheduled")  # Until the task actually starts, queue duration is not known.


def transport_headers(status: int) -> None:
    call = _current.get()
    if call is not None and not call.finished:
        call.http_status = status
        transport_stage("headers_received")


def provider_reply_status() -> tuple[bool | None, int | None]:
    call = _current.get()
    return (None, None) if call is None else (call.http_status is not None, call.http_status)


def transport_termination(reason: str, exception_class: str | None = None) -> None:
    call = _current.get()
    if call is not None and not call.finished:
        _emit(call, termination=reason, exception_class=exception_class)
        call.finished = True


_HTTP_ERRORS = frozenset({
    httpx.ConnectError, httpx.ConnectTimeout, httpx.WriteError, httpx.WriteTimeout,
    httpx.ReadError, httpx.ReadTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError,
    httpx.LocalProtocolError, httpx.CloseError,
})


def transport_http_exception(error: httpx.HTTPError) -> None:
    call = _current.get()
    if call is not None and not call.finished:
        _emit(call, exception_class=type(error).__name__ if type(error) in _HTTP_ERRORS else "HTTPError")


_CORE_START_STAGES = {
    "connect_tcp": "connect_tcp", "start_tls": "tls_handshake",
    "send_request_headers": "write_request", "send_request_body": "write_request",
    "receive_response_headers": "await_response_headers", "receive_response_body": "read_response_body",
}


async def _httpcore_trace(name: str, _info: Mapping[str, object]) -> None:
    # Never inspect HTTPX/httpcore event metadata: it can include tokens, URLs
    # and body data. Record only the known stage name.
    parts = name.rsplit(".", 2)
    if len(parts) == 3 and parts[-1] == "started" and (stage := _CORE_START_STAGES.get(parts[-2])):
        transport_stage(stage)


def transport_extensions() -> dict[str, object]:
    return {"trace": _httpcore_trace} if _current.get() is not None else {}
