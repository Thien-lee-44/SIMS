"""Offline config6/manifest5 accounting; no runtime installation or quality assessment.

Stdout is a diagnostic presentation, not a registered report/export artifact.
The expected plan, scenario catalog and replay origin must be supplied independently
of the archive. Inspection grants no execution or recovery ownership (ADR0043).
"""

import argparse
import asyncio
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.benchmark_accounting import inspect_benchmark_accounting
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import verify_identities_v6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.scenario_inputs import snapshot_scenario_base
from incident_platform.scenario.catalog import (
    ValidatedCatalog,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.variants import generate_variant


async def audit_archive(
    directory: Path, *, expected_plan: FrozenBenchmarkPlan,
    catalog: ValidatedCatalog, replay_origin: datetime,
) -> dict[str, object]:
    """Recheck exact sources and original observations without constructing an owner."""

    def source(config: ExperimentConfigV6) -> ScenarioDefinition:
        (seed,) = select_catalog_release(
            catalog, ((config.scenario.scenario_id, config.scenario.scenario_version),)
        )
        scenario = generate_variant(
            snapshot_scenario_base(seed.base), config.scenario.evidence_variant
        ).instance
        verify_identities_v6(config, scenario, replay_origin=replay_origin)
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
        plan = FrozenBenchmarkPlan.model_validate(strict_json_loads(args.plan.read_bytes()))
        result = asyncio.run(audit_archive(
            args.directory, expected_plan=plan,
            catalog=load_seed_catalog(args.scenarios), replay_origin=args.replay_origin,
        ))
    except (ArtifactRejectedError, OSError, TypeError, ValueError) as exc:
        # Imported content and paths must not be echoed into diagnostic error text.
        print(json.dumps({"status": "rejected", "exception_kind": type(exc).__name__}))
        raise SystemExit(1) from None
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
