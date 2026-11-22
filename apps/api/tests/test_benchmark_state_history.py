"""Native State capture/replay over a storage-port double, not SQL durability."""

from dataclasses import replace

import pytest
from test_b1_pilot_runner import environment
from test_b2_durable_execution import MemoryStorageProbe
from test_source_bound_batch_runner import TRACE_LIMITS, configuration

from incident_platform.experiments.benchmark_state_history import (
    ActiveBenchmarkHistory,
    capture_active_history,
)
from incident_platform.experiments.paired_runner import InMemoryAttemptLogV3, run_attempt_v3
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.persistence.records import document_bytes
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.replay import StateReplayError
from incident_platform.state.snapshot import DeltaSnapshotCheckpoint, load_state_snapshot_json
from incident_platform.state.transition import apply_state_delta


async def history_fixture():
    store = MemoryStorageProbe()
    attempt = await run_attempt_v3(configuration("B2", "duplicate"),
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])), InMemoryAttemptLogV3(),
        trace_limits=TRACE_LIMITS, b2_store=store)
    snapshot_id, = store.snapshots
    history = await capture_active_history(store, snapshot_id, attempt.state_history.final_binding)
    return store, snapshot_id, history


async def test_actual_native_history_retains_original_base_and_rejects_gaps_or_wrong_scope():
    store, snapshot_id, history = await history_fixture()
    assert history.snapshot_json.encode() == document_bytes(store.snapshots[snapshot_id])
    assert history.deltas and history.target == bind_incident_state(store.states[(history.target.run_id, history.target.incident_id)])
    for changes in ({"deltas": history.deltas[1:]}, {"deltas": (*history.deltas, history.deltas[-1])},
                    {"target": history.target.model_copy(update={"run_id": "another-run"})}):
        with pytest.raises((ValueError, StateReplayError)):
            ActiveBenchmarkHistory.model_validate(history.model_copy(update=changes))


async def test_nonzero_actual_base_retains_its_original_versions_without_rebasing():
    store, _snapshot_id, history = await history_fixture()
    root = load_state_snapshot_json(history.snapshot_json)
    delta = history.deltas[0]
    state = apply_state_delta(root.state, delta)
    snapshot = root.model_copy(update={"snapshot_id": "later-base", "state": state,
        "state_binding": bind_incident_state(state), "checkpoint": DeltaSnapshotCheckpoint(kind="delta", delta_id=delta.delta_id)})
    store.snapshots[snapshot.snapshot_id] = snapshot
    suffix = await capture_active_history(store, snapshot.snapshot_id, history.target)
    assert suffix.snapshot_json.encode() == document_bytes(snapshot)
    assert suffix.deltas == history.deltas[1:] and suffix.target == history.target
    assert load_state_snapshot_json(suffix.snapshot_json).state.state_version == 1


@pytest.mark.parametrize("fault", ["missing", "target", "identity"])
async def test_capture_requires_exact_actual_owner_history(fault):
    store, snapshot_id, history = await history_fixture()
    original = store.load_history

    async def changed(identity, target):
        view = await original(identity, target)
        if fault == "missing":
            return replace(view, records=())
        if fault == "target":
            return replace(view, target=target.model_copy(update={"run_id": "other"}))
        return replace(view, snapshot_id="other")

    store.load_history = changed
    with pytest.raises(ValueError, match="actual owner"):
        await capture_active_history(store, snapshot_id, history.target)


@pytest.mark.parametrize("return_changed", [False, True])
async def test_installed_history_callback_cannot_rebind_mutable_selector(return_changed):
    from incident_platform.contracts.source_snapshot import source_snapshot
    from incident_platform.state.binding import StateBinding

    store, snapshot_id, history = await history_fixture()
    original = store.load_history
    caller = StateBinding.model_validate(source_snapshot(history.target))

    async def changed(identity, selector):
        protected = StateBinding.model_validate(source_snapshot(selector))
        retained = await original(identity, protected)
        object.__setattr__(selector, "incident_id", "other-incident")
        return replace(retained, target=selector) if return_changed else retained

    store.load_history = changed
    if return_changed:
        with pytest.raises(ValueError, match="actual owner"):
            await capture_active_history(store, snapshot_id, caller)
    else:
        result = await capture_active_history(store, snapshot_id, caller)
        assert result == history
    assert caller == history.target


async def test_capture_reuses_actual_committed_anchor_validation_not_only_snapshot_hash():
    store, snapshot_id, history = await history_fixture()
    original = store.load_history

    async def mismatched_anchor(identity, target):
        view = await original(identity, target)
        record, = view.records
        return replace(view, records=(replace(record, state_binding=record.state_binding.model_copy(update={"run_id": "other-run"})),))

    store.load_history = mismatched_anchor
    with pytest.raises(StateReplayError):
        await capture_active_history(store, snapshot_id, history.target)
