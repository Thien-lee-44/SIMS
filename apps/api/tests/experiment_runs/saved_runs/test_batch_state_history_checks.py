"""Save and rebuild incident state through a test store."""

from dataclasses import replace

import pytest
from test_batch_runs_with_sources import TRACE_LIMITS, configuration
from test_raw_evidence_runs import environment
from test_single_agent_state_recovery import MemoryTestStore

from incident_platform.contracts.baselines import B2
from incident_platform.experiments.runs.paired_runner import PairedAttemptLog, run_paired_attempt
from incident_platform.experiments.storage.benchmark_state_history import (
    ActiveBenchmarkHistory,
    read_active_state_history,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.persistence.records import document_bytes
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.replay import StateReplayError
from incident_platform.state.saved_state import DeltaStateCheckpoint, load_saved_state_json
from incident_platform.state.transition import apply_state_delta


async def build_saved_history():
    store = MemoryTestStore()
    attempt = await run_paired_attempt(configuration(B2, "duplicate"),
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])), PairedAttemptLog(),
        trace_limits=TRACE_LIMITS, b2_store=store)
    saved_state_id, = store.saved_states
    history = await read_active_state_history(store, saved_state_id, attempt.state_history.final_binding)
    return store, saved_state_id, history


async def test_actual_native_history_keeps_original_base_and_rejects_gaps_or_wrong_scope():
    store, saved_state_id, history = await build_saved_history()
    assert history.saved_state_bytes == document_bytes(store.saved_states[saved_state_id])
    assert history.deltas and history.target == bind_incident_state(store.states[(history.target.run_id, history.target.incident_id)])
    for changes in ({"deltas": history.deltas[1:]}, {"deltas": (*history.deltas, history.deltas[-1])},
                    {"target": history.target.model_copy(update={"run_id": "another-run"})}):
        with pytest.raises((ValueError, StateReplayError)):
            ActiveBenchmarkHistory.model_validate(history.model_copy(update=changes))


async def test_nonzero_actual_base_keeps_its_original_versions_without_rebasing():
    store, _saved_state_id, history = await build_saved_history()
    root = load_saved_state_json(history.saved_state_bytes)
    delta = history.deltas[0]
    state = apply_state_delta(root.state, delta)
    saved_state = root.model_copy(update={"saved_state_id": "later-base", "state": state,
        "state_binding": bind_incident_state(state), "checkpoint": DeltaStateCheckpoint(kind="delta", delta_id=delta.delta_id)})
    store.saved_states[saved_state.saved_state_id] = saved_state
    suffix = await read_active_state_history(store, saved_state.saved_state_id, history.target)
    assert suffix.saved_state_bytes == document_bytes(saved_state)
    assert suffix.deltas == history.deltas[1:] and suffix.target == history.target
    assert load_saved_state_json(suffix.saved_state_bytes).state.state_version == 1


@pytest.mark.parametrize("fault", ["missing", "target", "identity"])
async def test_saved_history_requires_state_changes_from_the_store(fault):
    store, saved_state_id, history = await build_saved_history()
    original = store.load_history

    async def changed(identity, target):
        view = await original(identity, target)
        if fault == "missing":
            return replace(view, records=())
        if fault == "target":
            return replace(view, target=target.model_copy(update={"run_id": "other"}))
        return replace(view, saved_state_id="other")

    store.load_history = changed
    with pytest.raises(ValueError, match="no saved history"):
        await read_active_state_history(store, saved_state_id, history.target)


@pytest.mark.parametrize("return_changed", [False, True])
async def test_installed_history_callback_cannot_rebind_mutable_selector(return_changed):
    from incident_platform.contracts.source_copy import copy_source_values
    from incident_platform.state.binding import StateBinding

    store, saved_state_id, history = await build_saved_history()
    original = store.load_history
    caller = StateBinding.model_validate(copy_source_values(history.target))

    async def changed(identity, selector):
        protected = StateBinding.model_validate(copy_source_values(selector))
        saved = await original(identity, protected)
        object.__setattr__(selector, "incident_id", "other-incident")
        return replace(saved, target=selector) if return_changed else saved

    store.load_history = changed
    if return_changed:
        with pytest.raises(ValueError, match="no saved history"):
            await read_active_state_history(store, saved_state_id, caller)
    else:
        result = await read_active_state_history(store, saved_state_id, caller)
        assert result == history
    assert caller == history.target


async def test_saved_history_checks_the_state_record_and_its_hash():
    store, saved_state_id, history = await build_saved_history()
    original = store.load_history

    async def mismatched_anchor(identity, target):
        view = await original(identity, target)
        record, = view.records
        return replace(view, records=(replace(record, state_binding=record.state_binding.model_copy(update={"run_id": "other-run"})),))

    store.load_history = mismatched_anchor
    with pytest.raises(StateReplayError):
        await read_active_state_history(store, saved_state_id, history.target)
