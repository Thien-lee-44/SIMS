"""Manifest5 accounting from original offline scripted archives, never quality."""

import asyncio
from pathlib import Path

import pytest
from neutral_matrix_fixtures import matrix
from test_benchmark_failures import retry_config
from test_neutral_benchmark import NeutralEngineeringReplies, raw_environment, selected_config

from incident_platform.evaluation.benchmark_accounting import inspect_benchmark_accounting
from incident_platform.experiments.benchmark_archive import write_benchmark
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import (
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
)
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.port import ProviderError


async def test_missing_and_pending_cells_keep_all_three_arms_and_unknown_usage(tmp_path: Path) -> None:
    plan, source = matrix()
    config = plan.configs[-1]
    reservation = ReservedAttempt(
        run_id="pending-b3", trace_id="pending-b3-trace", config_id=config.config_id,
        retry_of_run_id=None, usage=_unknown_usage(),
    )
    pending = PendingBenchmarkAttempt(
        reservation=reservation, execution=None, action_trace=None, ingestion_trace=None,
        recovery=None, inputs={}, terminal_actions=(),
    )
    await write_benchmark(
        tmp_path, plan=plan, attempts=(), source=lambda _: source,
        export_id="empty-accounting", created_at="2026-01-01T00:00:00.000000Z", in_flight=pending,
    )
    observed = await inspect_benchmark_accounting(
        tmp_path, expected_plan=plan, source=lambda _: source,
    )
    assert [cell.config.configuration for cell in observed.cells] == ["B1", "B2", "B3"]
    assert [cell.status for cell in observed.cells] == [
        "missing_or_unexecuted", "missing_or_unexecuted", "pending",
    ]
    assert all(not cell.attempts and cell.resolved_run_id is None for cell in observed.cells)
    assert observed.cells[-1].reservation == reservation
    assert observed.manifest_total_attempt_usage.llm_calls.value is None
    assert observed.manifest_total_attempt_usage.llm_calls.reason
    assert observed.inspection == "structural-original-observations-only"


async def test_retry_keeps_original_failures_and_pending_retry_supersedes_parent(tmp_path: Path) -> None:
    config = retry_config()
    adapter = FakeInferenceAdapter([
        FakeReply(error=ProviderError(provider_code="synthetic-unavailable")),
        FakeReply(completion_text="invalid semantic payload"),
    ])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(
        plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="accounting-owner",
    )
    completed = await owner.execute()
    first, second = completed.verified.attempts
    source = first.planned_scenario
    observed = await inspect_benchmark_accounting(
        completed.directory, expected_plan=plan, source=lambda _: source,
    )
    cell, = observed.cells
    assert cell.status == "failed" and cell.resolved_run_id == second.record.run_id
    assert cell.attempts == (first.record, second.record)
    assert cell.attempts[1].retry_of_run_id == cell.attempts[0].run_id
    assert [run.failure_class for run in cell.attempts] == ["provider_error", "invalid_output"]
    assert observed.manifest_sha256 == completed.manifest_sha256
    assert observed.manifest_total_attempt_usage.llm_calls.value == 2
    assert cell.attempts[0].usage.input_tokens.value is None
    assert cell.attempts[0].usage.input_tokens.reason
    assert observed.manifest_total_attempt_usage.provider_cost.amount is None
    assert observed.manifest_total_attempt_usage.provider_cost.reason

    # Retain the genuine first failure and the later original attempt's admission
    # as an unresolved prefix; it must not inherit its parent's failed status.
    pending = PendingBenchmarkAttempt(
        reservation=ReservedAttempt(
            run_id=second.record.run_id, trace_id=second.record.trace_id,
            config_id=config.config_id, retry_of_run_id=first.record.run_id, usage=_unknown_usage(),
        ),
        execution=None, action_trace=None, ingestion_trace=None, recovery=None,
        inputs={}, terminal_actions=(),
    )
    prefix = tmp_path / "reserved-prefix"
    await write_benchmark(
        prefix, plan=plan, attempts=(first,), source=lambda _: source,
        export_id="pending-prefix", created_at="2026-01-01T00:00:00.000000Z", in_flight=pending,
    )
    pending_report = await inspect_benchmark_accounting(
        prefix, expected_plan=plan, source=lambda _: source,
    )
    pending_cell, = pending_report.cells
    assert pending_cell.status == "pending" and pending_cell.resolved_run_id is None
    assert pending_cell.attempts == (first.record,)
    assert pending_cell.reservation == pending.reservation
    assert pending_report.manifest_total_attempt_usage.llm_calls.value is None
    assert len(adapter.received) == 2


async def test_completed_observations_are_not_reassessed_and_archive_drift_is_rejected(
    tmp_path: Path,
) -> None:
    config, source = selected_config()
    adapter = NeutralEngineeringReplies()
    environment, assessor = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(
        plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="complete-accounting",
    )
    completed = await owner.execute()
    calls = len(adapter.received)
    observed = await inspect_benchmark_accounting(
        completed.directory, expected_plan=plan, source=lambda _: source,
    )
    cell, = observed.cells
    assert cell.status == "completed"
    assert cell.attempts[0].terminal_outcome == "human_handoff"
    assert cell.attempts[0] == completed.verified.attempts[0].record
    assert len(adapter.received) == calls and assessor.calls == 0

    different, _ = selected_config("B2")
    wrong_plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(different,))
    with pytest.raises(ExportIntegrityError, match="installed frozen"):
        await inspect_benchmark_accounting(
            completed.directory, expected_plan=wrong_plan, source=lambda _: source,
        )
    source_path = completed.directory / f"sources/{config.config_id}.json"
    source_path.write_bytes(b"{}")
    with pytest.raises(ExportIntegrityError, match="byte inventory"):
        await inspect_benchmark_accounting(
            completed.directory, expected_plan=plan, source=lambda _: source,
        )
    assert len(adapter.received) == calls and assessor.calls == 0


@pytest.mark.parametrize("cancel", [False, True])
async def test_timeout_and_cancellation_remain_distinct(tmp_path: Path, cancel: bool) -> None:
    config, source = selected_config()
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(
        plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="interrupted-accounting",
    )
    task = asyncio.create_task(owner.execute())
    if cancel:
        await asyncio.wait_for(adapter.call_started(0).wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        completed = await owner.inspect()
        assert completed is not None
    else:
        completed = await asyncio.wait_for(task, 20)
    observed = await inspect_benchmark_accounting(
        completed.directory, expected_plan=plan, source=lambda _: source,
    )
    cell, = observed.cells
    assert cell.status == ("cancelled" if cancel else "timeout")
    assert cell.attempts[0].failure_class == cell.status
    assert cell.attempts[0].terminal_outcome is None
    assert cell.resolved_run_id == cell.attempts[0].run_id
    assert len(adapter.received) == 1
