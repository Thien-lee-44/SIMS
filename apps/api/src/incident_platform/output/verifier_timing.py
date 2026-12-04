"""Record verifier time limits and cancellations when tracing is enabled."""
import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Literal, TypedDict, Unpack, get_args

from incident_platform.inference.model import CallStatus

_enabled: ContextVar[bool] = ContextVar("observed_verifier_budgets", default=False)
_LOG = logging.getLogger(__name__)
DeadlineEvent = Literal[
    "model_call_deadline_armed", "model_call_deadline_expired", "model_call_cancelled",
    "assessor_supervisor_armed", "assessor_supervisor_exited", "verification_started",
    "model_result_after_cancel",
]


class DeadlineFields(TypedDict, total=False):
    deadline_expired: bool
    remaining_ms: int | None
    task_done_before_cleanup: bool
    cancellation_requested: bool
    attempt_wall_deadline_ms: int | None
    remaining_attempt_wall_ms: int | None
    remaining_attempt_model_calls: int
    configured_assessor_timeout_ms: int
    configured_model_call_timeout_ms: int
    cancelled: bool
    original_result_observed: bool
    original_result_status: CallStatus | None
    result_publication_settled: bool


_EVENT_NAMES = frozenset(get_args(DeadlineEvent))
_RESULT_STATES = frozenset(get_args(CallStatus))


@contextmanager
def observe_verifier_budgets() -> Iterator[None]:
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)


def deadline_remaining_ms(deadline: asyncio.Timeout | None) -> int | None:
    when = deadline.when() if deadline is not None else None
    return None if when is None else max(0, int((when - asyncio.get_running_loop().time()) * 1000))


def verifier_budget(event: DeadlineEvent, **fields: Unpack[DeadlineFields]) -> None:
    check_expired = event == "assessor_supervisor_exited" and fields.get("deadline_expired") is True
    if check_expired:
        from incident_platform.tracing.run_logs import (
            LOG_CODE_TIMEOUT,
            LOG_EVENT_CHECK_TIMEOUT,
            LOG_FAILED,
            write_run_log,
        )

        write_run_log(LOG_EVENT_CHECK_TIMEOUT, code=LOG_CODE_TIMEOUT, result=LOG_FAILED)
    if _enabled.get() and event in _EVENT_NAMES:
        expired = check_expired or event == "model_call_deadline_expired"
        level = logging.WARNING if expired else logging.DEBUG
        if not _LOG.isEnabledFor(level):
            return
        safe: dict[str, object] = {"event": event}
        for key, value in fields.items():
            if key not in DeadlineFields.__annotations__:
                continue
            if value is None or type(value) in (bool, int) or (
                key == "original_result_status" and type(value) is str and value in _RESULT_STATES
            ):
                safe[key] = value
        with suppress(Exception):
            _LOG.log(level, "verifier_budget %s", json.dumps(safe, sort_keys=True))
