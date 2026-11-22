"""Opt-in safe diagnostics from original verifier deadline owners."""
import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar

_enabled: ContextVar[bool] = ContextVar("observed_verifier_budgets", default=False)
_LOG = logging.getLogger(__name__)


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


def verifier_budget(event: str, **fields: str | int | bool | None) -> None:
    if _enabled.get():
        with suppress(Exception):
            _LOG.warning("verifier_budget %s", json.dumps({"event": event, **fields}, sort_keys=True))
