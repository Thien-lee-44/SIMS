"""ADR0043 manifest5 accounting, not ADR0045 gold scoring or fresh assessment.

The public entry point always re-inspects the archive against an independently
installed plan and source. Its in-memory projection preserves original run and
reservation measurements; it adds no serialized artifact or quality metric.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from incident_platform.experiments.benchmark_archive import SourceLoader, inspect_benchmark
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.benchmark_run_record import RunRecordV6
from incident_platform.experiments.export import MANIFEST_PATH
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import ExecutionStatus, RunUsage

CellStatus = ExecutionStatus | Literal["pending", "missing_or_unexecuted"]


@dataclass(frozen=True)
class BenchmarkCellAccounting:
    """One planned config; all original attempts survive retry-tip selection."""

    config: ExperimentConfigV6
    attempts: tuple[RunRecordV6, ...]
    reservation: ReservedAttempt | None

    @property
    def status(self) -> CellStatus:
        if self.reservation is not None:
            return "pending"
        if self.attempts:
            return self.attempts[-1].execution_status
        return "missing_or_unexecuted"

    @property
    def resolved_run_id(self) -> str | None:
        # An admitted retry supersedes the previous observation for cell status;
        # its absence of a result cannot become that parent's failure or success.
        if self.reservation is not None or not self.attempts:
            return None
        return self.attempts[-1].run_id


@dataclass(frozen=True)
class BenchmarkAccounting:
    """Structural original observations only; no comparison/quality authority.

    ``manifest_total_attempt_usage`` includes an outstanding reservation, exactly
    as manifest5 specifies. Per-attempt usage and each unavailable reason remain
    on the original records; pending usage is never assigned to a completed run.
    """

    manifest_sha256: str
    inspection: Literal["structural-original-observations-only"]
    cells: tuple[BenchmarkCellAccounting, ...]
    manifest_total_attempt_usage: RunUsage


async def inspect_benchmark_accounting(
    directory: Path,
    *,
    expected_plan: FrozenBenchmarkPlan,
    source: SourceLoader,
) -> BenchmarkAccounting:
    """Project exact config6/run6/manifest5 observations without provider calls.

    This is an engineering accounting adapter for the existing shared B1/B2/B3
    lifecycle. It deliberately exposes no accuracy, gold, semantic support,
    current-permission, fresh-assessment or paired-comparability result.
    """
    inspected = await inspect_benchmark(directory, source=source, expected_plan=expected_plan)
    manifest = inspected.manifest
    grouped: dict[str, list[RunRecordV6]] = defaultdict(list)
    for attempt in inspected.attempts:
        grouped[attempt.record.config_id].append(attempt.record)
    pending = manifest.in_flight.reservation if manifest.in_flight is not None else None
    cells = tuple(
        BenchmarkCellAccounting(
            config=config,
            attempts=tuple(grouped[config.config_id]),
            reservation=pending if pending is not None and pending.config_id == config.config_id
            else None,
        )
        for config in manifest.plan.configs
    )
    return BenchmarkAccounting(
        manifest_sha256=sha256(inspected.content[MANIFEST_PATH]).hexdigest(),
        inspection=manifest.inspection,
        cells=cells,
        manifest_total_attempt_usage=manifest.total_attempt_usage,
    )
