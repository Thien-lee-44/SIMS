"""Count saved benchmark attempts, outcomes and model use."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from incident_platform.common.content_hash import hash_bytes
from incident_platform.experiments.inputs.benchmark_plan import BenchmarkPlan
from incident_platform.experiments.inputs.benchmark_settings import ModelBenchmarkRunSettings
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.storage.batch_export import MANIFEST_PATH
from incident_platform.experiments.storage.benchmark_archive import SourceLoader, inspect_benchmark
from incident_platform.experiments.storage.benchmark_records import ModelBenchmarkRunRecord
from incident_platform.experiments.storage.run_records import (
    ExecutionStatus,
    RunUsage,
    SavedRunStructure,
)

CellStatus = ExecutionStatus | Literal["result_unconfirmed", "missing_or_unexecuted"]


@dataclass(frozen=True)
class BenchmarkCellAccounting:
    """One planned config; all original attempts survive retry-tip selection."""

    config: ModelBenchmarkRunSettings
    attempts: tuple[ModelBenchmarkRunRecord, ...]
    reservation: ReservedAttempt | None

    @property
    def status(self) -> CellStatus:
        if self.reservation is not None:
            return "result_unconfirmed"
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
    as listed in the saved run index. Per-attempt usage and each unavailable reason remain
    on the original records; Usage from an unfinished attempt stays with that attempt.
    """

    manifest_sha256: str
    inspection: SavedRunStructure
    cells: tuple[BenchmarkCellAccounting, ...]
    manifest_total_attempt_usage: RunUsage


async def inspect_benchmark_accounting(
    directory: Path,
    *,
    expected_plan: BenchmarkPlan,
    source: SourceLoader,
) -> BenchmarkAccounting:
    """Read work and outcomes from verified benchmark run files.

    This report counts work and outcomes for the shared B1, B2 and B3
    lifecycle, including model use and saved outcomes.
    """
    inspected = await inspect_benchmark(directory, source=source, expected_plan=expected_plan)
    manifest = inspected.manifest
    grouped: dict[str, list[ModelBenchmarkRunRecord]] = defaultdict(list)
    for attempt in inspected.attempts:
        grouped[attempt.record.config_id].append(attempt.record)
    reservation = manifest.in_flight.reservation if manifest.in_flight is not None else None
    cells = tuple(
        BenchmarkCellAccounting(
            config=config,
            attempts=tuple(grouped[config.config_id]),
            reservation=reservation if reservation is not None and reservation.config_id == config.config_id
            else None,
        )
        for config in manifest.plan.configs
    )
    return BenchmarkAccounting(
        manifest_sha256=hash_bytes(inspected.content[MANIFEST_PATH]),
        inspection=manifest.inspection,
        cells=cells,
        manifest_total_attempt_usage=manifest.total_attempt_usage,
    )
