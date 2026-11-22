"""Actual filesystem reservations around original scripted port dispatch, no PG."""

from dataclasses import replace

import pytest
from neutral_benchmark_fixtures import configured
from test_action_trace_runtime import scope
from test_inference_port import make_request
from test_owned_common_calls import current, owner

from incident_platform.experiments.benchmark_archive import inspect_benchmark, write_benchmark
from incident_platform.experiments.benchmark_checkpoint import (
    BenchmarkCheckpointStore,
    benchmark_progress,
)
from incident_platform.experiments.benchmark_plan import (
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
)
from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.inference import FakeInferenceAdapter, FakeReply


async def installed(tmp_path):
    config, source = configured()
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    loader = lambda value: source
    store = BenchmarkCheckpointStore(tmp_path / "authority", source=loader)
    initial = await write_benchmark(tmp_path / "bundle-0", plan=plan, attempts=(), source=loader,
        export_id="export-0", created_at="2026-01-01T00:00:00.000000Z")
    parent = await store.commit(tmp_path / "bundle-0", plan=plan, parent=None)
    request = make_request()
    reservation = ReservedAttempt(run_id=request.context.run_id, trace_id=request.context.trace_id,
        config_id=config.config_id, retry_of_run_id=None, usage=_unknown_usage())
    pending = PendingBenchmarkAttempt(reservation=reservation, execution=None, action_trace=None,
        ingestion_trace=None, recovery=None, inputs={}, terminal_actions=())
    return plan, loader, store, initial, parent, pending


def execution(request, prefix):
    return CommonExecutionRecordV2(schema_id="common_execution", schema_version="2.0.0",
        run_id=request.context.run_id, trace_id=request.context.trace_id, incident_id=request.context.incident_id,
        adapter_id="owned-neutral-single-agent", adapter_version="1.0.0", scenario_run={}, call_prefix=prefix,
        payload_scopes=(), planning_call_id=None, payload_adaptation=None, candidate=None, verifier_call_id=None,
        acceptance=None, tools=(), tool_updates=(), role_execution=None, role_events=())


async def test_real_port_dispatch_has_owned_reservation_and_original_result(tmp_path):
    plan, source, store, _, parent, pending = await installed(tmp_path)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="original")])

    async def publish_snapshot():
        nonlocal parent
        path = tmp_path / f"bundle-{parent.sequence + 1}"
        await write_benchmark(path, plan=plan, attempts=(), source=source, export_id=f"export-{parent.sequence + 1}",
            created_at="2026-01-01T00:00:00.000000Z", checkpoint_sequence=parent.sequence + 1,
            parent_manifest_sha256=parent.manifest_sha256, in_flight=pending)
        parent = await store.commit(path, plan=plan, parent=parent)

    await publish_snapshot()
    request = make_request()

    async def publish_calls(prefix):
        nonlocal pending
        pending = pending.model_copy(update={"execution": execution(request, prefix)})
        await publish_snapshot()
        assert len(adapter.received) == (0 if prefix[-1].result is None else 1)

    calls = owner(adapter, publish_calls)
    actual = await calls.invoke(request, scope=scope(), verify_current=current)
    latest = await store.latest(plan)
    assert latest.sequence == 3
    assert latest.verified.manifest.in_flight.execution.calls == (actual,)
    # Structural import is a zero-provider operation, not semantic reassessment.
    inspected = await inspect_benchmark(latest.directory, source=source, expected_plan=plan)
    assert inspected.manifest.inspection == "structural-original-observations-only"
    assert len(adapter.received) == 1
    # A different installed owner cannot turn the observed imported bundle into
    # its initial checkpoint/resume authority.
    other = BenchmarkCheckpointStore(tmp_path / "other-owner", source=source)
    with pytest.raises(CheckpointConflictError, match="unexecuted plan"):
        await other.commit(latest.directory, plan=plan, parent=None)


async def test_unknown_reservation_cannot_be_cleared_or_replaced(tmp_path):
    plan, source, store, _initial, parent, pending = await installed(tmp_path)
    exported = await write_benchmark(tmp_path / "reserved", plan=plan, attempts=(), source=source,
        export_id="reserved", created_at="2026-01-01T00:00:00.000000Z", checkpoint_sequence=1,
        parent_manifest_sha256=parent.manifest_sha256, in_flight=pending)
    reserved = await store.commit(tmp_path / "reserved", plan=plan, parent=parent)
    next_manifest = exported.manifest.model_copy(update={"checkpoint_sequence": 2,
        "parent_manifest_sha256": reserved.manifest_sha256, "in_flight": None})
    with pytest.raises(CheckpointConflictError, match="cannot be dropped"):
        benchmark_progress(reserved, replace(exported, manifest=next_manifest))
    assert (await store.latest(plan)).manifest_sha256 == reserved.manifest_sha256


async def test_checkpoint_parent_plan_and_immutable_artifacts_are_required(tmp_path):
    plan, source, store, _initial, parent, pending = await installed(tmp_path)
    next_value = await write_benchmark(tmp_path / "reserved", plan=plan, attempts=(), source=source,
        export_id="reserved", created_at="2026-01-01T00:00:00.000000Z", checkpoint_sequence=1,
        parent_manifest_sha256=parent.manifest_sha256, in_flight=pending)
    benchmark_progress(parent, next_value)
    for changes in ({"checkpoint_sequence": 2}, {"parent_manifest_sha256": "f" * 64},
                    {"plan": plan.model_copy(update={"configs": ()})}):
        with pytest.raises(CheckpointConflictError, match="parent/plan"):
            benchmark_progress(parent, replace(next_value, manifest=next_value.manifest.model_copy(update=changes)))
    changed = dict(next_value.content)
    original = next(key for key in changed if key.startswith("configs/"))
    changed[original] = b"replaced original config"
    with pytest.raises(CheckpointConflictError, match="immutable"):
        benchmark_progress(parent, replace(next_value, content=changed))
    with pytest.raises(CheckpointConflictError, match="empty reserved attempt"):
        benchmark_progress(parent, replace(next_value, manifest=next_value.manifest.model_copy(update={"in_flight": None})))
    assert (await store.latest(plan)).manifest_sha256 == parent.manifest_sha256
