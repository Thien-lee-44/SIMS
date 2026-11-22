"""Deterministic scripted adapter for tests and runner plumbing (issue #76).

It makes no network calls and replies in the order its script gives. It is a test
double, not a model: it never derives a reply from the request.
"""

import asyncio
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from incident_platform.inference.model import (
    SETTING_NAMES,
    AdapterResponse,
    EffectiveSetting,
    InferenceRequest,
    Measurement,
    ModelIdentity,
    SettingName,
    ToolRequest,
    Usage,
)

_FAKE_USAGE = Usage(
    input_tokens=Measurement.unavailable("not-reported-by-adapter"),
    output_tokens=Measurement.unavailable("not-reported-by-adapter"),
    provider_latency_ms=Measurement.unavailable("not-reported-by-adapter"),
)


@dataclass(frozen=True)
class FakeReply:
    """One scripted step. `error` is raised instead of replying; `hang` never replies,
    so the port's timeout or the caller's cancellation decides the outcome."""

    completion_text: str | None = None
    tool_requests: tuple[ToolRequest, ...] = ()
    finish_reason: str | None = "stop"
    usage: Usage = _FAKE_USAGE
    resolved_model: ModelIdentity | None = None
    error: Exception | None = None
    hang: bool = False


class FakeInferenceAdapter:
    def __init__(
        self,
        replies: Iterable[FakeReply],
        *,
        provider: str = "fake",
        supported_settings: frozenset[SettingName] = frozenset(
            {"temperature", "top_p", "max_output_tokens"}
        ),
    ) -> None:
        self._provider = provider
        self._replies = deque(replies)
        self._supported = supported_settings
        # Every request as received, so tests can show nothing carries over between calls.
        self.received: list[InferenceRequest] = []
        self._started: dict[int, asyncio.Event] = {}

    @property
    def provider(self) -> str:
        return self._provider

    def call_started(self, index: int) -> asyncio.Event:
        """Set once the `index`-th call (from 0) is producing its reply, so a test can
        cancel exactly that call in flight. Each call has its own event."""
        return self._started.setdefault(index, asyncio.Event())

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        index = len(self.received)
        self.received.append(request)
        if not self._replies:
            raise LookupError("the fake adapter has no scripted reply left")
        reply = self._replies.popleft()
        self.call_started(index).set()
        if reply.hang:
            await asyncio.Event().wait()
        if reply.error is not None:
            raise reply.error
        return AdapterResponse(
            resolved_model=reply.resolved_model or request.model,
            effective_settings=tuple(self._effective(request, name) for name in SETTING_NAMES),
            completion_text=reply.completion_text,
            tool_requests=reply.tool_requests,
            finish_reason=reply.finish_reason,
            usage=reply.usage,
        )

    def _effective(self, request: InferenceRequest, name: SettingName) -> EffectiveSetting:
        requested = request.settings.requested(name)
        if requested is None:
            return EffectiveSetting(
                name=name, requested=None, effective=None, status="not_requested", reason=None
            )
        if name not in self._supported:
            return EffectiveSetting(
                name=name,
                requested=requested,
                effective=None,
                status="unsupported",
                reason="unsupported-by-adapter",
            )
        return EffectiveSetting(
            name=name, requested=requested, effective=requested, status="applied", reason=None
        )
