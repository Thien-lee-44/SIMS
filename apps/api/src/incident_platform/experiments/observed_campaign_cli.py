"""Concrete four-arm DEV30 planner, original-owner executor and recovery CLI."""

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path

from incident_platform.experiments.observed_campaign_runner import OwnedObservedCampaignProducer
from incident_platform.experiments.observed_campaign_checkpoint import observed_checkpoint_directory
from incident_platform.experiments.observed_native_plan import (
    ObservedCampaignTemplate, build_observed_plans, load_observed_template,
    read_observed_plans, validate_observed_plans, write_observed_plans,
)
from incident_platform.experiments.observed_native_records import ObservedNativePlan, exact
from incident_platform.experiments.observed_runtime_installation import (
    ObservedB4Admission, ObservedRuntimeConfig, install_observed_campaign,
)


def _allocation(plan: ObservedNativePlan) -> dict[str, str | int]:
    attempts = calls = tokens = 0
    for config in plan.configs:
        resources = config.common_factors.resources
        maximum = resources.settings.max_output_tokens
        if maximum is None:
            raise ValueError("explicit output bound required")
        count = config.common_factors.inference.retry.max_attempts
        attempts += count
        calls += count * resources.max_calls
        tokens += count * resources.max_calls * maximum
    return {"condition": plan.configs[0].dt_condition, "plan_sha256": sha256(exact(plan)).hexdigest(),
            "planned_cells": len(plan.configs), "max_attempts": attempts,
            "max_model_calls": calls, "max_reserved_output_tokens": tokens}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    schema = commands.add_parser("schema")
    schema.add_argument("--kind", choices=("template", "runtime", "b4-admission"), required=True)
    planning = commands.add_parser("plan")
    planning.add_argument("--template", type=Path, required=True)
    planning.add_argument("--repository-root", type=Path, required=True)
    planning.add_argument("--plans", type=Path, required=True)
    for name in ("execute", "resume", "inspect"):
        command = commands.add_parser(name)
        command.add_argument("--plans", type=Path, required=True)
        command.add_argument("--condition", choices=("on", "off"), required=True)
        command.add_argument("--repository-root", type=Path, required=True)
        command.add_argument("--runtime-config", type=Path, required=True)
        command.add_argument("--authority-directory", type=Path, required=True)
        command.add_argument("--bundle-directory", type=Path, required=True)
        command.add_argument("--b4-admission", type=Path)
    return result


async def _operate(arguments: argparse.Namespace) -> dict[str, object]:
    plans = read_observed_plans(arguments.plans)
    validate_observed_plans(arguments.repository_root, plans)
    plan = next(value for value in plans if value.configs[0].dt_condition == arguments.condition)
    if arguments.command == "inspect" and not observed_checkpoint_directory(arguments.authority_directory, plan).exists():
        return {"status": "not-started", "allocation": _allocation(plan)}
    installation = await install_observed_campaign(plan=plan, repository_root=arguments.repository_root,
        authority_directory=arguments.authority_directory, bundle_directory=arguments.bundle_directory,
        runtime_config=arguments.runtime_config, b4_admission=arguments.b4_admission,
        inspection_only=arguments.command == "inspect")
    try:
        producer = OwnedObservedCampaignProducer(installation, authority_directory=arguments.authority_directory,
                                                 bundle_directory=arguments.bundle_directory)
        checkpoint = (await producer.inspect() if arguments.command == "inspect"
                      else await producer.run(resume=arguments.command == "resume"))
        if checkpoint is None:
            return {"status": "not-started", "allocation": _allocation(plan)}
        manifest = checkpoint.verified.manifest
        return {"status": "pending" if manifest.in_flight is not None else "retained",
                "directory": str(checkpoint.directory), "checkpoint_sequence": checkpoint.sequence,
                "manifest_sha256": checkpoint.manifest_sha256, "planned_cells": manifest.planned_run_count,
                "retained_attempts": len(checkpoint.verified.attempts),
                "missing_cells": len(manifest.missing_or_unexecuted),
                "pending_run_id": manifest.in_flight.reservation.run_id if manifest.in_flight else None,
                "usage": manifest.total_attempt_usage.model_dump(mode="json")}
    finally:
        await installation.close()


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        if arguments.command == "schema":
            selected = {"template": ObservedCampaignTemplate, "runtime": ObservedRuntimeConfig,
                        "b4-admission": ObservedB4Admission}[arguments.kind]
            result = selected.model_json_schema()
        elif arguments.command == "plan":
            plans = build_observed_plans(arguments.repository_root,
                load_observed_template(arguments.template.read_bytes()))
            write_observed_plans(arguments.plans, root=arguments.repository_root, plans=plans)
            result = {"status": "frozen-not-executed", "allocations": [_allocation(plan) for plan in plans]}
        else:
            result = asyncio.run(_operate(arguments))
    except Exception as error:
        # Never expose exception text, validation inputs, SQL URLs or credentials.
        print(json.dumps({"status": "blocked", "code": "OBSERVED_CAMPAIGN_OPERATION_FAILED",
                          "error_type": type(error).__name__}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
