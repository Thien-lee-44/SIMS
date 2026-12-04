"""Usage and results from saved runs with scripted replies."""

from pathlib import Path

from comparison_cases import matrix

from incident_platform.contracts.baselines import B1, B2, B3
from incident_platform.evaluation.benchmark_accounting import inspect_benchmark_accounting
from incident_platform.experiments.inputs.benchmark_plan import (
    UnfinishedBenchmarkAttempt,
)
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.paired_execution import _unknown_usage
from incident_platform.experiments.storage.benchmark_archive import write_benchmark
from incident_platform.experiments.storage.run_records import (
    SAVED_RUN_STRUCTURE,
)


async def test_missing_and_unconfirmed_runs_keep_all_three_groups_and_unknown_usage(tmp_path: Path) -> None:
    plan, source = matrix()
    config = plan.configs[-1]
    reservation = ReservedAttempt(
        run_id="unfinished-b3", trace_id="unfinished-b3-trace", config_id=config.config_id,
        retry_of_run_id=None, usage=_unknown_usage(),
    )
    unfinished_attempt = UnfinishedBenchmarkAttempt(
        reservation=reservation, execution=None, action_trace=None, ingestion_trace=None,
        recovery=None, inputs={}, finish_attempts=(),
    )
    await write_benchmark(
        tmp_path, plan=plan, attempts=(), source=lambda _: source,
        export_id="empty-accounting", created_at="2026-01-01T00:00:00.000000Z", in_flight=unfinished_attempt,
    )
    observed = await inspect_benchmark_accounting(
        tmp_path, expected_plan=plan, source=lambda _: source,
    )
    assert [cell.config.configuration for cell in observed.cells] == [B1, B2, B3]
    assert [cell.status for cell in observed.cells] == [
        "missing_or_unexecuted", "missing_or_unexecuted", "result_unconfirmed",
    ]
    assert all(not cell.attempts and cell.resolved_run_id is None for cell in observed.cells)
    assert observed.cells[-1].reservation == reservation
    assert observed.manifest_total_attempt_usage.llm_calls.value is None
    assert observed.manifest_total_attempt_usage.llm_calls.reason
    assert observed.inspection == SAVED_RUN_STRUCTURE
