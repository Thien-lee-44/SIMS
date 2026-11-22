"""Native B4 trace7 captures actual owner route transactions, not journal reconstructions.

These tests use existing scripted State/SQL doubles; they are not empirical
B3/B4 results or a real PostgreSQL integration verification.
"""

from datetime import UTC, datetime
from itertools import count

import pytest
from test_owned_adaptive_admission import installed

from incident_platform.experiments.b4_config_hash import B4ConfigHashV7
from incident_platform.experiments.b4_route_trace import inspect_b4_route_trace
from incident_platform.tracing.model import (
    ConfigRefV7,
    FinishedEvent,
    RoutingOperation,
    StartedEvent,
    TraceRecordV7,
)
from incident_platform.tracing.session import TraceSession


def install_v7_route_trace(store) -> TraceSession:
    original = store.verifier_trace
    run_id, trace_id, incident_id = original.context_ids
    ids = count()
    times = count()
    tracer = TraceSession(
        TraceRecordV7(
            schema_id="trace_record", schema_version="7.0.0",
            run_id=run_id, trace_id=trace_id, incident_id=incident_id,
            config=ConfigRefV7(
                schema_id="experiment_config", schema_version="7.0.0",
                config_id="b4-trace-fixture",
                config_hash=B4ConfigHashV7(
                    status="computed", value="0" * 64,
                    hash_algorithm="sha-256",
                    canonicalization_id="plan04-jcs-rfc8785-v1",
                    projection_id="b4-native-effective-r1",
                ),
            ),
            retry_of_run_id=None,
            capture_status="open", limits=store.profile.episode.trace_limits,
            events=(),
        ),
        new_id=lambda: f"b4-action-{next(ids)}",
        clock=lambda: datetime(2026, 10, 1, tzinfo=UTC),
        monotonic=lambda: float(next(times)),
    )
    store.verifier_trace = tracer
    store._installed = (
        store.sources, store.sources.engine, store.deriver, store.children,
        store.verifier_adapter, tracer,
    )
    return tracer


@pytest.mark.asyncio
async def test_owned_v7_route_is_traced_after_real_commit(monkeypatch) -> None:
    store, _storage, _value, _adapter, _children = await installed(monkeypatch)
    trace = install_v7_route_trace(store)
    history = await store.route("adaptive")
    original = trace.snapshot()
    actual = inspect_b4_route_trace(history, original)
    assert actual.status == "captured"
    assert not actual.missing_decision_ids
    assert actual.traced_decision_ids == actual.committed_decision_ids
    starts = [
        event for event in original.events
        if isinstance(event, StartedEvent)
        and isinstance(event.details.operation, RoutingOperation)
    ]
    finishes = [
        event for event in original.events
        if isinstance(event, FinishedEvent)
        and isinstance(event.details.operation, RoutingOperation)
    ]
    assert len(starts) == len(finishes) == 1
    assert starts[0].action_id == finishes[0].action_id

    # A journal-only trace is incomplete, not reconstructed into fake events.
    empty = original.model_copy(update={"events": ()})
    missing = inspect_b4_route_trace(history, empty)
    assert missing.status == "journal_only"
    assert missing.missing_decision_ids == actual.committed_decision_ids

    # Even a structurally valid finished routing event cannot misreport a3
    # as a terminal decision while retaining its original journal identity.
    finish = finishes[0]
    changed_result = finish.details.result.model_copy(
        update={"decision": "terminal_candidate"}
    )
    changed_details = finish.details.model_copy(update={"result": changed_result})
    forged_finish = finish.model_copy(update={"details": changed_details})
    forged = original.model_copy(update={
        "events": tuple(forged_finish if event is finish else event for event in original.events)
    })
    with pytest.raises(ValueError, match="differs from committed decision"):
        inspect_b4_route_trace(history, forged)


@pytest.mark.asyncio
async def test_native_b4_trace_does_not_claim_failed_route_commit(monkeypatch) -> None:
    def broken(_state):
        raise ValueError("injected route policy failure")

    store, _storage, _value, _adapter, _children = await installed(
        monkeypatch, derive=broken
    )
    trace = install_v7_route_trace(store)
    with pytest.raises(ValueError, match="injected"):
        await store.route("adaptive")
    history = await store.inspect("adaptive")
    assert not history.events
    actual = inspect_b4_route_trace(history, trace.snapshot())
    assert actual.status == "captured"  # No admitted actions; only a failed attempt.
    assert not actual.committed_decision_ids
    assert len(actual.failed_action_ids) == 1


@pytest.mark.asyncio
async def test_native_route_parent_and_verifier_recorders_are_isolated(monkeypatch) -> None:
    store, _storage, _value, _adapter, _children = await installed(monkeypatch)
    parent = install_v7_route_trace(store)
    await store.route("adaptive")
    routing_events = parent.snapshot().events
    assert len(routing_events) == 2

    verifier = parent.fresh_session()
    assert verifier is not parent
    assert verifier.context_ids == parent.context_ids
    assert verifier.snapshot().events == ()
    assert parent.snapshot().events == routing_events
