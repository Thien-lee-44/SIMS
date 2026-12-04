"""Run the fixed B3 role sequence with test replies and inspect saved results."""

import argparse
import asyncio
import json
from pathlib import Path

from incident_platform.experiments.runs.role_execution import execute_role_batch
from incident_platform.experiments.runs.simulate_roles import (
    NOTICE,
    SimulatedRoleAdapter,
    simulated_environment,
    simulated_plan,
)
from incident_platform.experiments.storage.batch_export import MANIFEST_PATH
from incident_platform.experiments.storage.role_archive import verify_role_export
from incident_platform.experiments.storage.role_checkpoints import RoleCheckpointStore
from incident_platform.experiments.storage.role_records import FiveRoleManifest, load_role_record
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES, SMOKE_IN_ROOM
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.variants import EVIDENCE_VARIANTS


async def run(args: argparse.Namespace) -> dict[str, object]:
    catalog = load_seed_catalog(args.scenarios)
    adapter = SimulatedRoleAdapter()
    if args.command == "inspect":
        manifest = load_role_record((args.directory / MANIFEST_PATH).read_bytes(),
                                   FiveRoleManifest)
        if manifest.plan.execution_scope != "scripted_model":
            raise ValueError("this CLI installs only the explicit simulated source profile")
        environment = simulated_environment(manifest.plan, catalog, adapter)
        verified = await verify_role_export(args.directory, environment=environment)
        directory = args.directory
    else:
        plan = simulated_plan(args, catalog)
        environment = simulated_environment(plan, catalog, adapter)
        head = await execute_role_batch(plan, environment,
            checkpoint_store=RoleCheckpointStore(args.checkpoint_store, environment), bundle_directory=args.bundles)
        directory, verified = head.directory.parent / "result", head.verified
    return {"notice": NOTICE, "directory": str(directory), "actual_attempts": len(verified.attempts),
        "missing_or_unexecuted": len(verified.manifest.missing_or_unexecuted),
        "has_unfinished_attempt": verified.manifest.in_flight is not None,
        "runtime_provider_dispatches_this_process": adapter.dispatches,
        "recorded_calls_checked": verified.recorded_calls_checked,
        "new_claim_review_count": 0,
        "outcomes": [{"run_id": a.record.run_id, "status": a.record.execution_status,
            "final_outcome": a.record.final_outcome, "usage": a.record.usage.model_dump(mode="json")}
            for a in verified.attempts]}


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("directory", type=Path)
    inspect.add_argument("--scenarios", type=Path, required=True)
    smoke = sub.add_parser("simulate", help="Run or resume B3 with a scripted test model.")
    smoke.add_argument("--scenarios", type=Path, required=True)
    smoke.add_argument("--bundles", type=Path, required=True)
    smoke.add_argument("--checkpoint-store", type=Path, required=True)
    smoke.add_argument("--batch-id", default="scripted-b3-run")
    smoke.add_argument("--scenario-id", default=SMOKE_IN_ROOM)
    smoke.add_argument("--scenario-input-id", default=REPORTS_WITH_COPIES)
    smoke.add_argument("--variant", choices=EVIDENCE_VARIANTS, default=BASE_REPORTS)
    smoke.add_argument("--repetitions", type=int, choices=range(1, 11), default=1)
    smoke.add_argument("--origin", default="2026-10-24T00:00:00.000000Z")
    return root


def main(argv: list[str] | None = None) -> None:
    print(json.dumps(asyncio.run(run(parser().parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
