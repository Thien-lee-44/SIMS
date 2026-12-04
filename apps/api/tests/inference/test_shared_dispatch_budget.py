"""Shared admission caps keep uncertain reservations; no provider/network calls."""

import asyncio

import pytest
from test_inference_port import make_port, make_request

from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.experiments.runs.call_limits import (
    BudgetedInferenceAdapter,
    DispatchReservations,
    SharedDispatchBudget,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply, InferenceRequestError


class SizedFake(FakeInferenceAdapter):
    def input_size(self, request):
        return request.input_size() + 10


EMPTY_RESERVATIONS = DispatchReservations(0, 0)


def budget(*, calls=2, tokens=1024, restored=EMPTY_RESERVATIONS, now=0):
    return SharedDispatchBudget(max_calls=calls, max_requested_output_tokens=tokens,
        monotonic_deadline=10, restored=restored, monotonic=lambda: now)


async def test_reasoning_and_verifier_factories_share_calls_and_token_reservations():
    allowance = budget()
    first = SizedFake([FakeReply(completion_text="reasoning")])
    second = SizedFake([FakeReply(completion_text="verification")])
    wrapped = BudgetedInferenceAdapter(first, allowance)
    assert wrapped.provider == first.provider
    assert wrapped.input_size(make_request()) == make_request().input_size() + 10
    assert allowance.reservations == DispatchReservations(0, 0)
    results = await asyncio.gather(
        make_port(wrapped).invoke(make_request(call_id="reasoning")),
        make_port(BudgetedInferenceAdapter(second, allowance)).invoke(make_request(call_id="verification")),
    )
    assert all(result.status == CALL_COMPLETED for result in results)
    assert all(result.usage.output_tokens.value is None for result in results)
    assert allowance.reservations == DispatchReservations(2, 1024)
    with pytest.raises(InferenceRequestError):
        await make_port(wrapped).invoke(make_request(call_id="excess"))
    assert len(first.received) == len(second.received) == 1


async def test_cancelled_inflight_call_keeps_allowance_for_other_roles_and_restart():
    allowance = budget(calls=1)
    original = SizedFake([FakeReply(hang=True)])
    task = asyncio.create_task(make_port(BudgetedInferenceAdapter(original, allowance)).invoke(make_request()))
    await original.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert allowance.reservations == DispatchReservations(1, 512)
    recovered = budget(calls=1, restored=allowance.reservations)
    other = SizedFake([FakeReply(completion_text="must not dispatch")])
    with pytest.raises(InferenceRequestError):
        await make_port(BudgetedInferenceAdapter(other, recovered)).invoke(make_request())
    assert not other.received


@pytest.mark.parametrize("failure", ["provider_error", "timeout"])
async def test_failed_call_is_not_refunded_or_retried(failure):
    allowance = budget(calls=1)
    reply = FakeReply(error=RuntimeError("synthetic failure")) if failure == "provider_error" else FakeReply(hang=True)
    adapter = SizedFake([reply])
    port = make_port(BudgetedInferenceAdapter(adapter, allowance))
    result = await port.invoke(make_request(timeout_ms=1 if failure == "timeout" else 5000))
    assert result.status == failure
    assert allowance.reservations == DispatchReservations(1, 512)
    with pytest.raises(InferenceRequestError):
        await port.invoke(make_request(call_id="retry"))
    assert len(adapter.received) == 1


@pytest.mark.parametrize("case", ["tokens", "deadline", "missing_output_cap"])
async def test_adapter_requires_remaining_budget_and_an_output_limit(case):
    allowance = budget(tokens=511 if case == "tokens" else 1024, now=10 if case == "deadline" else 0)
    request = make_request()
    if case == "missing_output_cap":
        request = request.model_copy(update={"settings": request.settings.model_copy(update={"max_output_tokens": None})})
    adapter = SizedFake([FakeReply(completion_text="unreachable")])
    with pytest.raises(InferenceRequestError):
        await make_port(BudgetedInferenceAdapter(adapter, allowance)).invoke(request)
    assert not adapter.received and allowance.reservations == DispatchReservations(0, 0)


@pytest.mark.parametrize("calls,tokens,restored", [
    (True, 1024, DispatchReservations(0, 0)),
    (0, 1024, DispatchReservations(0, 0)),
    (2, 0, DispatchReservations(0, 0)),
    (2, 1024, DispatchReservations(3, 512)),
    (2, 1024, DispatchReservations(1, 1025)),
    (2, 1024, DispatchReservations(2, 1)),
    (2, 1024, DispatchReservations(0, 512)),
])
def test_invalid_or_inconsistent_restoration_is_rejected(calls, tokens, restored):
    with pytest.raises(ValueError):
        budget(calls=calls, tokens=tokens, restored=restored)


@pytest.mark.parametrize("deadline", [float("nan"), float("inf")])
def test_call_requires_a_finite_deadline(deadline):
    with pytest.raises(ValueError, match="finite"):
        SharedDispatchBudget(max_calls=1, max_requested_output_tokens=512,
            monotonic_deadline=deadline, restored=DispatchReservations(0, 0))


def test_wrapper_requires_actual_rendered_input_accounting():
    with pytest.raises(TypeError, match="rendered-input"):
        BudgetedInferenceAdapter(FakeInferenceAdapter([]), budget())
