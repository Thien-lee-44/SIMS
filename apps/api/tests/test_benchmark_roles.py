"""Actual fixed-role journal publication/guard; transaction doubles, not PG evidence."""

from contextlib import asynccontextmanager
from functools import partial

import pytest
from test_neutral_role_adoption import neutral_reply, profile
from test_owned_five_roles import installed

from incident_platform.experiments.benchmark_roles import (
    BenchmarkRoleProducer,
    role_execution_record,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.neutral_role_records import NeutralAcceptanceObserved


async def test_actual_role_prefix_keeps_one_original_tail_and_full_acceptance(monkeypatch):
    captured = []

    async def publish(history):
        captured.append(role_execution_record(history, {}))

    producer, _storage, _value, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=partial(BenchmarkRoleProducer, publish_history=publish), reply_factory=neutral_reply)
    from incident_platform.experiments import benchmark_roles
    from incident_platform.persistence import role_tool_store
    original_read = role_tool_store.read_transaction
    original_current = role_tool_store._current
    read_only = False
    head_reads = []

    @asynccontextmanager
    async def read_snapshot(engine):
        nonlocal read_only
        async with original_read(engine) as connection:
            read_only = True
            try:
                yield connection
            finally:
                read_only = False

    async def current(connection, run_id, incident_id, *, lock):
        # PostgreSQL rejects FOR UPDATE in READ ONLY; unlike the older generic
        # transaction double, enforce that real boundary without replacing guards.
        assert not (read_only and lock), "FOR UPDATE inside read-only publication snapshot"
        head_reads.append((read_only, lock))
        return await original_current(connection, run_id, incident_id, lock=lock)

    monkeypatch.setattr(benchmark_roles, "read_transaction", read_snapshot)
    monkeypatch.setattr(role_tool_store, "_current", current)
    monkeypatch.setattr(benchmark_roles, "_known", role_tool_store._known)
    history = await producer.run("execution")
    assert (True, False) in head_reads
    assert (False, True) in head_reads
    assert (False, False) not in head_reads  # Mutation callers keep the original lock.
    final = role_execution_record(history, {})
    assert len(captured) == 12
    assert [len(item.calls) for item in captured] == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6]
    assert final.verifier_call_id == adapter.received[-1].call_id
    assert len(final.calls) == 6 and len(final.tools) == 1
    assert isinstance(history.completion, NeutralAcceptanceObserved)
    assert final.acceptance == history.completion.original_acceptance
    assert final.acceptance.context.counts.agent_call_count == 5
    assert final.acceptance.result.verification is not None
    assert final.acceptance.result.outcome == "human_handoff"
    assert producer.material_capture.records
    replay = await producer.inspect_structure("execution")
    assert role_execution_record(replay, {}) == final
    assert len(adapter.received) == 6
    # Imported structure must match every actual journal observation, not only
    # the candidate and its independently meaningful original basis.
    for changes in ({"acceptance": None}, {"tools": ()},
                    {"call_prefix": final.call_prefix[:-1], "verifier_call_id": None}):
        with pytest.raises(ValueError):
            type(final).model_validate(final.model_copy(update=changes))


async def test_publication_callback_state_drift_blocks_original_dispatch(monkeypatch):
    storage = None

    async def publish(history):
        assert storage is not None
        state = storage.state
        storage.state = state.model_copy(update={"state_version": state.state_version + 1})

    producer, storage, _value, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=partial(BenchmarkRoleProducer, publish_history=publish), reply_factory=neutral_reply)
    from incident_platform.experiments import benchmark_roles
    from incident_platform.persistence import role_tool_store
    monkeypatch.setattr(benchmark_roles, "read_transaction", role_tool_store.read_transaction)
    with pytest.raises(PersistenceError):
        await producer.run("execution")
    assert not adapter.received
    # A real reservation exists, so restarting cannot repeat the original call.
    restored = await producer.inspect_structure("execution")
    assert restored.reservation is not None and restored.result is None


@pytest.mark.parametrize("observed", [False, True])
async def test_uncertain_original_verifier_publication_cannot_finalize_failed_acceptance(monkeypatch, observed):
    async def publish(history):
        if history.reservation.request.context.role == "verification" and (history.result is not None) == observed:
            raise PersistenceError("COMMIT_OUTCOME_UNKNOWN", "original publication unresolved")

    producer, _storage, _value, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=partial(BenchmarkRoleProducer, publish_history=publish), reply_factory=neutral_reply)
    from incident_platform.experiments import benchmark_roles
    from incident_platform.persistence import role_tool_store
    monkeypatch.setattr(benchmark_roles, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(benchmark_roles, "_known", role_tool_store._known)
    with pytest.raises(PersistenceError, match="unknown publication"):
        await producer.run("execution")
    history = await producer.inspect_structure("execution")
    assert history.acceptance is not None and history.completion is None
    assert len(adapter.received) == (6 if observed else 5)
    assert (history.result is not None) == observed
    assert not producer.is_settled("execution")
    with pytest.raises(PersistenceError, match="never rerun"):
        await producer.run("execution")


@pytest.mark.parametrize("loss", ["unknown", "cancel", "cleanup"])
async def test_role_source_unknown_commit_retains_actual_calls_and_pending_receipt(monkeypatch, loss):
    import asyncio

    from incident_platform.experiments import benchmark_roles
    from incident_platform.experiments.benchmark_state_history import uncertain_state_outcome
    from incident_platform.persistence import role_tool_store
    from incident_platform.persistence.errors import CommitOutcomeUnknown

    async def publish(history):
        pass

    producer, storage, _value, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=partial(BenchmarkRoleProducer, publish_history=publish), reply_factory=neutral_reply)
    monkeypatch.setattr(benchmark_roles, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(benchmark_roles, "_known", role_tool_store._known)
    commit = producer._store.commit_tool

    async def lose_acknowledgement(execution_id, call_id):
        await commit(execution_id, call_id)
        if loss == "cancel":
            error = asyncio.CancelledError()
            error.add_note("COMMIT_OUTCOME_UNKNOWN")
            raise error
        if loss == "cleanup":
            raise PersistenceError("STORAGE_CLEANUP_FAILED", "cleanup unresolved")
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(producer._store, "commit_tool", lose_acknowledgement)
    expected = asyncio.CancelledError if loss == "cancel" else PersistenceError
    with pytest.raises(expected) as raised:
        await producer.run("execution")
    assert uncertain_state_outcome(raised.value)
    # A readable committed prefix is historical evidence, not acknowledgement.
    history = await producer.inspect_structure("execution")
    record = role_execution_record(history, {})
    assert history.completion is None and record.acceptance is None
    assert len(record.calls) == len(adapter.received) == 3
    assert len(record.tools) == 1 and record.tools[0].handler_invoked
    assert producer.pending_state_receipt == history.tool_reserved.command_id
    assert producer.pending_state_receipt in storage.receipts
    assert history.tool_committed is not None
    from types import SimpleNamespace

    from incident_platform.experiments.benchmark_runner import _role_recovery
    # This pure projection needs only the ingestion receipt header; it does not
    # establish source/history ownership or claim a real PostgreSQL replay.
    ingestion_header = SimpleNamespace(snapshot_id="initial", history=SimpleNamespace(canonical_evidence_records=()))
    recovery = _role_recovery(history, ingestion_header, adapter.received[-1].context, (), producer, {})
    assert recovery.pending_state_receipt == producer.pending_state_receipt
    assert recovery.pending_state_receipt not in recovery.state_receipt_ids
    with pytest.raises(PersistenceError, match="unresolved"):
        await producer.invoke("execution")
    assert len(adapter.received) == 3


async def test_source_callback_external_head_advance_is_seen_after_snapshot(monkeypatch):
    from persistence_fixtures import counter_delta

    from incident_platform.experiments import benchmark_roles
    from incident_platform.persistence import role_tool_store
    from incident_platform.state.transition import apply_state_delta

    storage = None
    snapshot = None
    advanced = False

    async def publish(history):
        pass

    def construct(*args, **kwargs):
        factory = kwargs["source_factory"]

        async def source(connection, state, contexts):
            nonlocal advanced
            selected = await factory(connection, state, contexts)
            if snapshot is not None and not advanced:
                # Simulate a different connection committing during the awaited
                # source callback, invisible to this repeatable-read snapshot.
                storage.state = apply_state_delta(storage.state, counter_delta(
                    storage.state.state_version, delta_id="external-head",
                    run_id=storage.state.run_id, incident_id=storage.state.incident_id))
                advanced = True
            return selected

        kwargs["source_factory"] = source
        return BenchmarkRoleProducer(*args, publish_history=publish, **kwargs)

    producer, storage, _value, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=construct, reply_factory=neutral_reply)
    original_read = role_tool_store.read_transaction
    original_current = role_tool_store._current

    @asynccontextmanager
    async def read_snapshot(engine):
        nonlocal snapshot
        async with original_read(engine) as connection:
            snapshot = storage.state
            try:
                yield connection
            finally:
                snapshot = None

    async def current(connection, run_id, incident_id, *, lock):
        if snapshot is not None:
            assert not lock
            return snapshot
        return await original_current(connection, run_id, incident_id, lock=lock)

    monkeypatch.setattr(benchmark_roles, "read_transaction", read_snapshot)
    monkeypatch.setattr(role_tool_store, "_current", current)
    with pytest.raises(PersistenceError, match="no longer current"):
        await producer.run("execution")
    assert advanced and not adapter.received
    retained = await producer.inspect_structure("execution")
    assert retained.reservation is not None and retained.result is None
    with pytest.raises(PersistenceError):
        await producer.run("execution")
    assert not adapter.received
