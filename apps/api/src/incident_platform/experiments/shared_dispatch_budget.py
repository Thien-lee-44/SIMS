"""One conservative dispatch allowance shared by reasoning and verifier adapters.

Reservations are not measured token usage. Owners must restore them from original
call reservations, including calls whose provider outcome is still unknown.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.inference.model import AdapterResponse, InferenceRequest
from incident_platform.inference.port import (
    InferenceAdapter,
    InferenceRequestError,
    SizedInferenceAdapter,
)


@dataclass(frozen=True)
class DispatchReservations:
    admitted_calls: int
    reserved_max_output_tokens: int


class SharedDispatchBudget:
    """Event-loop-local admission; no await occurs between check and reservation."""

    def __init__(
        self, *, max_calls: int, max_requested_output_tokens: int,
        monotonic_deadline: float, restored: DispatchReservations,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        values = (max_calls, max_requested_output_tokens,
                  restored.admitted_calls, restored.reserved_max_output_tokens)
        if any(type(value) is not int or not 0 <= value <= MAX_SAFE_INTEGER for value in values):
            raise ValueError("dispatch bounds and original reservations must be safe nonnegative integers")
        if (max_calls < 1 or max_requested_output_tokens < 1
            or restored.admitted_calls > max_calls
            or restored.reserved_max_output_tokens > max_requested_output_tokens
            or restored.reserved_max_output_tokens < restored.admitted_calls
            or (restored.admitted_calls == 0 and restored.reserved_max_output_tokens != 0)):
            raise ValueError("original dispatch reservations do not fit the explicit allowance")
        if not math.isfinite(monotonic_deadline):
            raise ValueError("an explicit finite monotonic deadline is required")
        self._max_calls = max_calls
        self._max_output = max_requested_output_tokens
        self._deadline, self._monotonic = monotonic_deadline, monotonic
        self._reservations = restored

    @property
    def reservations(self) -> DispatchReservations:
        return self._reservations

    def check(self, request: InferenceRequest) -> None:
        requested = request.settings.max_output_tokens
        if (type(requested) is not int or requested < 1
            or self._monotonic() >= self._deadline
            or self._reservations.admitted_calls >= self._max_calls
            or self._reservations.reserved_max_output_tokens + requested > self._max_output):
            raise InferenceRequestError((ContractViolation(
                "INVALID_REQUEST", (), "the shared dispatch allowance is unavailable or exhausted",
            ),))

    def admit(self, request: InferenceRequest) -> None:
        self.check(request)
        requested = request.settings.max_output_tokens
        assert requested is not None
        self._reservations = DispatchReservations(
            self._reservations.admitted_calls + 1,
            self._reservations.reserved_max_output_tokens + requested,
        )


class BudgetedInferenceAdapter:
    """Wrap each actual adapter with the same budget; never refund an uncertain call."""

    def __init__(self, adapter: InferenceAdapter, budget: SharedDispatchBudget) -> None:
        if not isinstance(adapter, SizedInferenceAdapter):
            raise TypeError("shared dispatch requires complete rendered-input accounting")
        self._adapter, self._sized, self._budget = adapter, adapter, budget

    @property
    def provider(self) -> str:
        return self._adapter.provider

    def input_size(self, request: InferenceRequest) -> int:
        self._budget.check(request)
        return self._sized.input_size(request)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.input_size(request)
        self._budget.admit(request)
        return await self._adapter.generate(request)
