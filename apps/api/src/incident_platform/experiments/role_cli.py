"""Zero-spend fixed B3 execution and offline historical inspection (ADR 0024)."""

import argparse
import asyncio
import json
from pathlib import Path

from incident_platform.experiments.export import MANIFEST_PATH
from incident_platform.experiments.role_archive import verify_role_export
from incident_platform.experiments.role_checkpoint import RoleCheckpointStore
from incident_platform.experiments.role_execution import execute_role_batch
from incident_platform.experiments.role_records import ExportManifestV3, load_role_record
from incident_platform.experiments.role_simulated import (
    NOTICE,
    SimulatedRoleAdapter,
    simulated_environment,
    simulated_plan,
)
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.variants import EVIDENCE_VARIANTS


async def run(args: argparse.Namespace) -> dict[str, object]:
    catalog = load_seed_catalog(args.scenarios)
    adapter = SimulatedRoleAdapter()
    if args.command == "inspect":
        manifest = load_role_record((args.directory / MANIFEST_PATH).read_bytes(),
                                   ExportManifestV3, "export_manifest", "3.0.0")
        if manifest.plan.execution_scope != "simulated_engineering":
            raise ValueError("this CLI installs only the explicit simulated source profile")
        environment = simulated_environment(manifest.plan, catalog, adapter)
        verified = await verify_role_export(args.directory, environment=environment)
        directory = args.directory
    else:
        plan = simulated_plan(args, catalog)
        environment = simulated_environment(plan, catalog, adapter)
        head = await execute_role_batch(plan, environment,
            checkpoint_store=RoleCheckpointStore(args.checkpoint_store, environment), bundle_directory=args.bundles)
        directory, verified = head.directory, head.verified
    return {"notice": NOTICE, "directory": str(directory), "actual_attempts": len(verified.attempts),
        "missing_or_unexecuted": len(verified.manifest.missing_or_unexecuted),
        "pending_uncertain": verified.manifest.in_flight is not None,
        "runtime_provider_dispatches_this_process": adapter.dispatches,
        "offline_recorded_calls_replayed_for_final_inspection": verified.offline_replayed_calls,
        "fresh_semantic_verifications": 0,
        "outcomes": [{"run_id": a.record.run_id, "status": a.record.execution_status,
            "terminal_outcome": a.record.terminal_outcome, "usage": a.record.usage.model_dump(mode="json")}
            for a in verified.attempts]}


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("directory", type=Path)
    inspect.add_argument("--scenarios", type=Path, required=True)
    smoke = sub.add_parser("simulate", help="execute or resume the same installed simulated DEV plan")
    smoke.add_argument("--scenarios", type=Path, required=True)
    smoke.add_argument("--bundles", type=Path, required=True)
    smoke.add_argument("--checkpoint-store", type=Path, required=True)
    smoke.add_argument("--batch-id", default="simulated-b3-r1")
    smoke.add_argument("--scenario-id", default="fire-smoke-room-01")
    smoke.add_argument("--scenario-version", default="r2")
    smoke.add_argument("--variant", choices=EVIDENCE_VARIANTS, default="clean")
    smoke.add_argument("--repetitions", type=int, choices=range(1, 11), default=1)
    smoke.add_argument("--origin", default="2026-10-24T00:00:00.000000Z")
    return root


def main() -> None:
    print(json.dumps(asyncio.run(run(parser().parse_args())), indent=2))


if __name__ == "__main__":
    main()
