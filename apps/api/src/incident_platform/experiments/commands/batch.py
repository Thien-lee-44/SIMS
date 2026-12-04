"""Plan a comparison or inspect saved batch results."""

import argparse
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel

from incident_platform.experiments.inputs.build_plan import (
    ObservedCampaignTemplate,
    build_observed_plans,
    load_observed_template,
    read_observed_plans,
    validate_observed_plans,
    write_observed_plans,
)
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_CONDITIONS
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.runs.batches import SavedCampaignReader
from incident_platform.experiments.runs.set_up_case import (
    B4RunApproval,
    ObservedRuntimeConfig,
    install_observed_campaign,
    plan_budget,
)
from incident_platform.experiments.storage.batch_checkpoints import observed_checkpoint_directory


def _allocation(plan: ObservedNativePlan) -> dict[str, str | int]:
    budget = plan_budget(plan)
    return {
        "condition": plan.configs[0].dt_condition, "planned_cells": len(plan.configs),
        "plan_sha256": budget.plan_sha256, "max_attempts": budget.max_attempts,
        "max_model_calls": budget.max_model_calls,
        "max_reserved_output_tokens": budget.max_reserved_output_tokens,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    schema = commands.add_parser("schema")
    schema.add_argument("--kind", choices=("template", "runtime", "b4-approval"), required=True)
    planning = commands.add_parser("plan")
    planning.add_argument("--template", type=Path, required=True)
    planning.add_argument("--repository-root", type=Path, required=True)
    planning.add_argument("--plans", type=Path, required=True)
    command = commands.add_parser("inspect")
    command.add_argument("--plans", type=Path, required=True)
    command.add_argument("--condition", choices=DIGITAL_TWIN_CONDITIONS, required=True)
    command.add_argument("--repository-root", type=Path, required=True)
    command.add_argument("--runtime-config", type=Path, required=True)
    command.add_argument("--authority-directory", type=Path, required=True)
    command.add_argument("--bundle-directory", type=Path, required=True)
    return result


async def _operate(arguments: argparse.Namespace) -> dict[str, object]:
    plans = read_observed_plans(arguments.plans)
    validate_observed_plans(arguments.repository_root, plans)
    plan = next(value for value in plans if value.configs[0].dt_condition == arguments.condition)
    if not observed_checkpoint_directory(arguments.authority_directory, plan).exists():
        return {"status": "not-started", "allocation": _allocation(plan)}
    installation = await install_observed_campaign(plan=plan, repository_root=arguments.repository_root,
        authority_directory=arguments.authority_directory, bundle_directory=arguments.bundle_directory,
        runtime_config=arguments.runtime_config, inspection_only=True)
    try:
        reader = SavedCampaignReader(installation, authority_directory=arguments.authority_directory)
        checkpoint = await reader.inspect()
        if checkpoint is None:
            return {"status": "not-started", "allocation": _allocation(plan)}
        manifest = checkpoint.verified.manifest
        return {"status": "unfinished" if manifest.in_flight is not None else "saved",
                "directory": str(checkpoint.directory), "checkpoint_sequence": checkpoint.sequence,
                "manifest_sha256": checkpoint.manifest_sha256, "planned_cells": manifest.planned_run_count,
                "saved_attempts": len(checkpoint.verified.attempts),
                "missing_cells": len(manifest.missing_or_unexecuted),
                "unfinished_run_id": manifest.in_flight.reservation.run_id if manifest.in_flight else None,
                "usage": manifest.total_attempt_usage.model_dump(mode="json")}
    finally:
        await installation.close()


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        if arguments.command == "schema":
            schemas: dict[str, type[BaseModel]] = {
                "template": ObservedCampaignTemplate, "runtime": ObservedRuntimeConfig,
                "b4-approval": B4RunApproval,
            }
            result = schemas[arguments.kind].model_json_schema()
        elif arguments.command == "plan":
            plans = build_observed_plans(arguments.repository_root,
                load_observed_template(arguments.template.read_bytes()))
            write_observed_plans(arguments.plans, root=arguments.repository_root, plans=plans)
            result = {"status": "plan_saved", "allocations": [_allocation(plan) for plan in plans]}
        else:
            result = asyncio.run(_operate(arguments))
    # Keep private error details out of the command output.
    except Exception as error:  # noqa: BLE001
        # Never expose exception text, validation inputs, SQL URLs or credentials.
        print(json.dumps({"status": "blocked", "code": "OBSERVED_CAMPAIGN_OPERATION_FAILED",
                          "error_type": type(error).__name__}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
