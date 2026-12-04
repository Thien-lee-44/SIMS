"""Report run counts and usage from a checked benchmark archive."""

import argparse
import asyncio
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.benchmark_accounting import inspect_benchmark_accounting
from incident_platform.experiments.inputs.benchmark_hashes import check_benchmark_hashes
from incident_platform.experiments.inputs.benchmark_plan import BenchmarkPlan
from incident_platform.experiments.inputs.benchmark_settings import ModelBenchmarkRunSettings
from incident_platform.experiments.inputs.case_inputs import copy_scenario_base
from incident_platform.scenario.catalog import (
    ValidatedCatalog,
    load_seed_catalog,
    select_scenario_inputs,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.variants import generate_variant


async def audit_archive(
    directory: Path, *, expected_plan: BenchmarkPlan,
    catalog: ValidatedCatalog, replay_origin: datetime,
) -> dict[str, object]:
    """Recheck exact sources and original observations without starting a run store."""

    def source(config: ModelBenchmarkRunSettings) -> ScenarioDefinition:
        (seed,) = select_scenario_inputs(
            catalog, ((config.scenario.scenario_id, config.scenario.scenario_input_id),)
        )
        scenario = generate_variant(
            copy_scenario_base(seed.base), config.scenario.evidence_variant
        ).instance
        check_benchmark_hashes(config, scenario, replay_origin=replay_origin)
        return scenario

    accounting = await inspect_benchmark_accounting(
        directory, expected_plan=expected_plan, source=source,
    )
    return {
        "inspection": accounting.inspection,
        "manifest_sha256": accounting.manifest_sha256,
        "planned_cells": len(accounting.cells),
        "cell_status_counts": dict(sorted(Counter(cell.status for cell in accounting.cells).items())),
        "cells": [
            {
                "config_id": cell.config.config_id,
                "configuration": cell.config.configuration,
                "status": cell.status,
                "resolved_run_id": cell.resolved_run_id,
                "attempts": [
                    {
                        "run_id": run.run_id,
                        "retry_of_run_id": run.retry_of_run_id,
                        "execution_status": run.execution_status,
                        "failure_class": run.failure_class,
                        "usage": run.usage.model_dump(mode="json"),
                    }
                    for run in cell.attempts
                ],
                "reservation": (
                    cell.reservation.model_dump(mode="json") if cell.reservation else None
                ),
            }
            for cell in accounting.cells
        ],
        "manifest_total_attempt_usage": accounting.manifest_total_attempt_usage.model_dump(mode="json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--scenarios", required=True, type=Path)
    parser.add_argument("--replay-origin", required=True, type=datetime.fromisoformat)
    args = parser.parse_args()
    try:
        plan = BenchmarkPlan.model_validate(strict_json_loads(args.plan.read_bytes()))
        result = asyncio.run(audit_archive(
            args.directory, expected_plan=plan,
            catalog=load_seed_catalog(args.scenarios), replay_origin=args.replay_origin,
        ))
    except (ArtifactRejectedError, OSError, TypeError, ValueError) as exc:
        # Imported content and paths must not be echoed into error messages.
        print(json.dumps({"status": "rejected", "exception_kind": type(exc).__name__}))
        raise SystemExit(1) from None
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
