"""Check recovery after a verifier call or saving role history."""

import pytest
from test_action_trace_runtime import new_session
from test_adaptive_run_admission import verification_setup
from trace_test_data import trace_doc

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.inference.fake import FakeInferenceAdapter
from incident_platform.inference.model import CALL_CANCELLED
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError


def restarted(store, monkeypatch):
    document = trace_doc(sealed=False)
    run_id, trace_id, incident_id = store.verifier_trace.context_ids
    document.update(run_id=run_id, trace_id=trace_id, incident_id=incident_id,
        limits=store.profile.episode.trace_limits.model_dump(mode="json"))
    admission_store = AdaptiveAdmissionStore(store.sources, service_id=store.service_id, profile=store.profile,
        routing_rules=store.routing_rules, children=store.children, verifier_adapter=store.verifier_adapter,
        verifier_trace=new_session(document), clock=store.clock)
    monkeypatch.setattr(admission_store._state, "_receipt", store._state._receipt)
    return admission_store


@pytest.mark.parametrize("stage", ["verification_reserved", "verification_observed"])
async def test_recovery_keeps_verifier_commit_unconfirmed(monkeypatch, stage):
    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    original = store._append
    async def lose(connection, history, observation):
        result = await original(connection, history, observation)
        if observation.kind == stage:
            storage.lost = True
        return result
    monkeypatch.setattr(store, "_append", lose)
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_reserved_step("adaptive")
    monkeypatch.setattr(store, "_append", original)
    restored = restarted(store, monkeypatch)
    history = await restored.inspect("adaptive")
    assert history.step_to_finish is not None and not history.stopped and history.completion is None
    assert history.verification_request is not None
    assert (history.verification_result is not None) == (stage == "verification_observed")
    expected_calls = 4 if stage == "verification_observed" else 3
    assert history.provider_calls == len(adapter.received) == expected_calls
    with pytest.raises(CommitOutcomeUnknown):
        await restored.run_reserved_step("adaptive")
    with pytest.raises(CommitOutcomeUnknown):
        await restored.resolve("adaptive")
    with pytest.raises(CommitOutcomeUnknown):
        await restored.route("adaptive")
    assert len(adapter.received) == expected_calls and "decision_commands" not in storage.rows


@pytest.mark.parametrize("change_at", ["reservation", "reservation_profile", "reservation_trace", "reservation_clock", "trace_begin", "clock", "adapter_task", "adapter_task_restored"])
async def test_verifier_checks_block_a_replaced_adapter(monkeypatch, change_at):
    import asyncio

    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    substituted = FakeInferenceAdapter([])
    original_append = store._append
    original_clock, original_profile, original_trace = store.clock, store.profile, store.verifier_trace
    def change():
        if change_at == "reservation_profile":
            store.profile = store.profile.model_copy(update={"max_handler_calls": store.profile.max_handler_calls + 1})
        elif change_at == "reservation_trace":
            store.verifier_trace = new_session(trace_doc(sealed=False))
        elif change_at == "reservation_clock":
            store.clock = lambda: original_clock()
        else:
            store.verifier_adapter = substituted
            if change_at == "adapter_task_restored":
                asyncio.get_running_loop().call_soon(setattr, store, "verifier_adapter", adapter)
    if change_at.startswith("reservation"):
        async def changed(connection, history, observation):
            result = await original_append(connection, history, observation)
            if observation.kind == "verification_reserved":
                change()
            return result
        monkeypatch.setattr(store, "_append", changed)
    elif change_at == "trace_begin":
        begin = store.verifier_trace.begin
        def changed_begin(*args, **kwargs):
            result = begin(*args, **kwargs)
            change()
            return result
        monkeypatch.setattr(store.verifier_trace, "begin", changed_begin)
    elif change_at == "clock":
        # Mutate from the originally installed clock, only after durable reservation.
        def changed_clock():
            raw = [row["document"] for row in storage.rows["role_episode_events"] if row["execution_id"] == "adaptive"]
            if any(b'"kind":"verification_reserved"' in row for row in raw):
                change()
            return original_clock()
        store.clock = changed_clock
    else:
        # A task scheduled by a synchronous preflight callback runs before the
        # adapter task: the final dispatch guard must also close this window.
        def input_size(request):
            asyncio.get_running_loop().call_soon(change)
            return request.input_size()
        monkeypatch.setattr(adapter, "input_size", input_size, raising=False)
    with pytest.raises(PersistenceError, match="installation changed"):
        await store.run_reserved_step("adaptive")
    assert len(adapter.received) == 3 and not substituted.received
    store.verifier_adapter = adapter
    store.clock, store.profile, store.verifier_trace = original_clock, original_profile, original_trace
    history = await restarted(store, monkeypatch).inspect("adaptive")
    assert history.step_to_finish is not None and history.completion is None
    assert history.verification_result is None and history.provider_calls == 3
    assert "decision_commands" not in storage.rows


async def test_verifier_timeout_waits_if_result_is_still_saving(monkeypatch):
    import asyncio

    from incident_platform.inference.fake import FakeReply

    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    async def hang(request):
        adapter._replies.append(FakeReply(hang=True))
        return await type(adapter).generate(adapter, request)
    adapter.generate = hang
    original_timeout = asyncio.timeout
    timeouts = []
    def timeout(seconds):
        actual = original_timeout(seconds)
        timeouts.append(actual)
        return actual
    monkeypatch.setattr(asyncio, "timeout", timeout)
    original_append = store._append
    saving, release, saved = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def delayed(connection, history, observation):
        if observation.kind == "verification_observed":
            saving.set()
            await release.wait()
        result = await original_append(connection, history, observation)
        if observation.kind == "verification_observed":
            saved.set()
        return result
    monkeypatch.setattr(store, "_append", delayed)
    task = asyncio.create_task(store.run_reserved_step("adaptive"))
    await asyncio.wait_for(adapter.call_started(3).wait(), timeout=30)
    assert len(timeouts) == 2
    timeouts[0].reschedule(asyncio.get_running_loop().time() - 1)
    with pytest.raises(CommitOutcomeUnknown):
        await task
    await asyncio.wait_for(saving.wait(), timeout=30)
    release.set()
    await asyncio.wait_for(saved.wait(), timeout=30)
    await asyncio.sleep(0)
    history = await restarted(store, monkeypatch).inspect("adaptive")
    assert history.step_to_finish is not None and history.completion is None
    assert history.verification_result is not None
    assert history.verification_result.result.status == CALL_CANCELLED
    assert len(adapter.received) == history.provider_calls == 4
    assert "decision_commands" not in storage.rows


async def test_sizing_callback_cannot_mutate_original_reserved_request(monkeypatch):
    store, _storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    def changed(request):
        object.__setattr__(request.context, "role", "planning")
        return request.input_size()
    monkeypatch.setattr(adapter, "input_size", changed, raising=False)
    with pytest.raises(PersistenceError, match="original reservation"):
        await store.run_reserved_step("adaptive")
    history = await restarted(store, monkeypatch).inspect("adaptive")
    assert history.step_to_finish is not None and history.completion is None
    assert history.verification_request.request.context.role == ROLE_VERIFICATION
    assert history.verification_result is None and len(adapter.received) == 3


async def test_cancelled_dispatch_guard_is_not_an_original_provider_invocation(monkeypatch):
    import asyncio

    store, _storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    original_check = store.check
    def checked():
        original_check()
        task = asyncio.current_task()
        if task is not None and "GuardedAdapter.generate" in task.get_coro().__qualname__:
            raise asyncio.CancelledError()
    monkeypatch.setattr(store, "check", checked)
    with pytest.raises(asyncio.CancelledError):
        await store.run_reserved_step("adaptive")
    await asyncio.sleep(0)
    history = await restarted(store, monkeypatch).inspect("adaptive")
    assert len(adapter.received) == history.provider_calls == 3
    assert history.step_to_finish is not None and history.completion is None
    assert history.verification_result is None
