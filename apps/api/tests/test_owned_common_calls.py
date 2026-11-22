"""Actual scripted dispatch boundaries before the filesystem publisher integration."""

import asyncio

import pytest
from test_action_trace_runtime import new_session, scope
from test_inference_port import LIMITS, fixed_clock, fixed_monotonic, make_request

from incident_platform.experiments.owned_common_calls import (
    CallPublisher,
    OwnedCommonCalls,
    PendingCallCapture,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply


async def current() -> None:
    pass


def owner(adapter: FakeInferenceAdapter, publish: CallPublisher) -> OwnedCommonCalls:
    moments, ticks = fixed_clock(), fixed_monotonic()
    return OwnedCommonCalls(adapter=adapter, limits=LIMITS, max_calls=2,
        trace=new_session(), publish=publish,
        clock=lambda: next(moments), monotonic=lambda: next(ticks))


@pytest.mark.asyncio
async def test_actual_dispatch_has_reserved_then_observed_prefix() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="original")])
    retained: list[tuple[PendingCallCapture, ...]] = []

    async def publish(prefix: tuple[PendingCallCapture, ...]) -> None:
        retained.append(prefix)
        assert len(adapter.received) == (0 if len(retained) == 1 else 1)

    calls = owner(adapter, publish)
    result = await calls.invoke(make_request(), scope=scope(), verify_current=current)
    assert retained[0][0].result is None
    assert retained[1][0].result == result and result.adapter_invoked
    assert len(adapter.received) == 1
    assert calls.publication_settled
    # Mutating a publisher-owned detached copy cannot alter the actual original.
    object.__setattr__(retained[1][0].request, "call_id", "changed")
    assert calls.prefix[0].request.call_id == result.call_id


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", [1, 2])
async def test_uncertain_publication_blocks_all_redispatch(phase: int) -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="original")])
    count = 0

    async def publish(prefix: tuple[PendingCallCapture, ...]) -> None:
        nonlocal count
        count += 1
        if count == phase:
            raise RuntimeError("uncertain")

    calls = owner(adapter, publish)
    with pytest.raises(RuntimeError, match="uncertain"):
        await calls.invoke(make_request(), scope=scope(), verify_current=current)
    with pytest.raises(ValueError, match="pending, uncertain or bounded"):
        await calls.invoke(make_request(call_id="second"), scope=scope(), verify_current=current)
    assert not calls.publication_settled
    assert len(adapter.received) == phase - 1
    assert (calls.prefix[-1].result is not None) == (phase == 2)


@pytest.mark.asyncio
async def test_source_drift_after_reservation_keeps_pending_without_dispatch() -> None:
    adapter = FakeInferenceAdapter([])
    checks = 0
    retained: list[tuple[PendingCallCapture, ...]] = []

    async def verify() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            raise ValueError("source changed")

    async def publish(prefix: tuple[PendingCallCapture, ...]) -> None:
        retained.append(prefix)

    calls = owner(adapter, publish)
    with pytest.raises(ValueError, match="source changed"):
        await calls.invoke(make_request(), scope=scope(), verify_current=verify)
    assert len(retained) == 1 and retained[0][0].result is None
    assert adapter.received == []


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_acknowledgement", [False, True])
async def test_cancellation_retains_actual_port_observation_without_reassessment(lost_acknowledgement) -> None:
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    retained: list[tuple[PendingCallCapture, ...]] = []

    async def publish(prefix: tuple[PendingCallCapture, ...]) -> None:
        retained.append(prefix)
        if lost_acknowledgement and prefix[-1].result is not None:
            raise RuntimeError("original publication acknowledgement lost")

    calls = owner(adapter, publish)
    task = asyncio.create_task(calls.invoke(make_request(), scope=scope(), verify_current=current))
    await asyncio.wait_for(adapter.call_started(0).wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls.publication_settled is (not lost_acknowledgement)
    assert len(retained) == 2
    result = retained[-1][-1].result
    assert result is not None and result.status == "cancelled" and result.adapter_invoked
    with pytest.raises(ValueError, match="pending, uncertain or bounded"):
        await calls.invoke(make_request(call_id="second"), scope=scope(), verify_current=current)
    assert len(adapter.received) == 1


@pytest.mark.asyncio
async def test_concurrent_call_cannot_reuse_pending_permit() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="original")])
    entered, release = asyncio.Event(), asyncio.Event()

    async def publish(prefix: tuple[PendingCallCapture, ...]) -> None:
        if prefix[-1].result is None:
            entered.set()
            await release.wait()

    calls = owner(adapter, publish)
    first = asyncio.create_task(calls.invoke(make_request(), scope=scope(), verify_current=current))
    await asyncio.wait_for(entered.wait(), timeout=1)
    try:
        with pytest.raises(ValueError, match="pending, uncertain or bounded"):
            await calls.invoke(make_request(call_id="second"), scope=scope(), verify_current=current)
        assert not adapter.received
    finally:
        release.set()
        await first
    assert len(adapter.received) == 1


@pytest.mark.asyncio
async def test_duplicate_identity_rejected_without_new_reservation() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="original")])
    retained: list[tuple[PendingCallCapture, ...]] = []

    async def publish(prefix: tuple[PendingCallCapture, ...]) -> None:
        retained.append(prefix)

    calls = owner(adapter, publish)
    await calls.invoke(make_request(), scope=scope(), verify_current=current)
    with pytest.raises(ValueError, match="cannot repeat"):
        await calls.invoke(make_request(), scope=scope(), verify_current=current)
    assert len(retained) == 2 and len(adapter.received) == 1


@pytest.mark.asyncio
async def test_effective_limits_drift_in_final_source_callback_prevents_dispatch() -> None:
    adapter = FakeInferenceAdapter([])

    async def publish(prefix):
        pass

    calls = owner(adapter, publish)
    checks = 0

    async def verify():
        nonlocal checks
        checks += 1
        if checks == 2:
            calls._port._limits = LIMITS.model_copy(update={"max_input_chars": LIMITS.max_input_chars + 1})

    with pytest.raises(ValueError, match="installation changed"):
        await calls.invoke(make_request(), scope=scope(), verify_current=verify)
    assert adapter.received == []
    assert calls.prefix[-1].result is None
    with pytest.raises(ValueError, match="unresolved"):
        calls.require_settled()


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["publication", "source", "trace-clock"])
async def test_same_provider_adapter_substitution_cannot_dispatch(window) -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="original")])
    replacement = FakeInferenceAdapter([FakeReply(completion_text="replacement")])
    moments, ticks = fixed_clock(), fixed_monotonic()
    armed = False
    checks = 0

    def clock():
        if armed and window == "trace-clock":
            calls._port._adapter = replacement
        return next(moments)

    async def publish(prefix):
        nonlocal armed
        armed = True
        if window == "publication":
            calls._port._adapter = replacement

    async def verify():
        nonlocal checks
        checks += 1
        if checks == 2 and window == "source":
            calls._port._adapter = replacement

    calls = OwnedCommonCalls(adapter=adapter, limits=LIMITS, max_calls=2,
        trace=new_session(), publish=publish, clock=clock, monotonic=lambda: next(ticks))
    with pytest.raises(ValueError, match="installation changed"):
        await calls.invoke(make_request(), scope=scope(), verify_current=verify)
    assert not adapter.received and not replacement.received
    with pytest.raises(ValueError, match="unresolved"):
        calls.require_settled()


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["publication", "source", "port-clock"])
async def test_guard_cancellation_before_provider_never_records_a_synthetic_invocation(window):
    adapter = FakeInferenceAdapter([])
    ticks, moments = fixed_monotonic(), fixed_clock()
    checks = 0

    async def publish(prefix):
        if window == "publication":
            raise asyncio.CancelledError()

    async def verify():
        nonlocal checks
        checks += 1
        if checks == 2 and window == "source":
            raise asyncio.CancelledError()

    def clock():
        if window == "port-clock":
            raise asyncio.CancelledError()
        return next(moments)

    calls = OwnedCommonCalls(adapter=adapter, limits=LIMITS, max_calls=2,
        trace=new_session(), publish=publish, clock=clock, monotonic=lambda: next(ticks))
    with pytest.raises(asyncio.CancelledError):
        await calls.invoke(make_request(), scope=scope(), verify_current=verify)
    assert not adapter.received
    assert len(calls.prefix) == 1 and calls.prefix[0].result is None
    with pytest.raises(ValueError, match="unresolved"):
        calls.require_settled()
