"""Opt-in config6 fixed-role CLI; preparation never authorizes inference."""

import argparse
import asyncio
import json
import os
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from pydantic import JsonValue

from incident_platform.contracts.errors import ContractViolation
from incident_platform.experiments.benchmark_checkpoint import BenchmarkCheckpoint
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.local_common_cli import (
    DispatchBudget,
    _deadline,
    _exclusive,
    _json,
)
from incident_platform.experiments.local_common_cli import (
    provenance as common_provenance,
)
from incident_platform.experiments.local_common_environment import (
    installed_benchmark_environment,
)
from incident_platform.experiments.local_common_profile import (
    frozen_plan as common_plan,
)
from incident_platform.experiments.local_common_profile import installed_sources
from incident_platform.experiments.local_fixed_role_profile import (
    ASSESSOR_TIMEOUT_MS,
    MAX_CALLS,
    MAX_PROPOSALS_PER_RESPONSE,
    MAX_ROUNDS_PER_ROLE,
    MAX_TOOL_ROUNDS,
    PROFILE_ID,
    fixed_role_rendering_identity,
    fixed_role_settings_version,
    frozen_fixed_role_plan,
)
from incident_platform.inference import _local_tool_worker
from incident_platform.inference.model import AdapterResponse, InferenceRequest
from incident_platform.inference.port import InferenceRequestError
from incident_platform.inference.shared_native_adapter import SharedNativeDispatcher
from incident_platform.inference.shared_native_codec import CODEC_VERSION
from incident_platform.persistence.store import PostgresStore


def provenance(root: Path) -> dict[str, object]:
    """Return the frozen B3 activation packet without reading runtime credentials."""
    document = common_provenance(root)
    document.update(
        {
            "application_rendering": fixed_role_rendering_identity(),
            "codec": CODEC_VERSION,
            "effective_settings_version": fixed_role_settings_version(),
            "assessor_timeout_ms": ASSESSOR_TIMEOUT_MS,
            "profile": PROFILE_ID,
            "scope": "proposed config6 fixed-role engineering smoke; not semantic quality",
            "max_calls": MAX_CALLS,
            "original_attempts": 1,
            "configuration": "B3",
            "role_order": [
                "situation_assessment",
                "evidence_checking",
                "sop_context_retrieval",
                "planning",
                "verification",
            ],
            "fixed_role_policy": {
                "max_rounds_per_role": MAX_ROUNDS_PER_ROLE,
                "max_tool_rounds": MAX_TOOL_ROUNDS,
                "max_proposals_per_response": MAX_PROPOSALS_PER_RESPONSE,
                "failure_policy": "stop_on_failure",
            },
        }
    )
    return document


class BudgetedFixedRoleAdapter:
    """One B3 attempt allowance over the approved shared-native projection design."""

    provider = "local-transformers"

    def __init__(
        self,
        adapter: SharedNativeDispatcher,
        budget: DispatchBudget,
        expected_rendering: dict[str, JsonValue],
    ) -> None:
        self.adapter = adapter
        self.budget = budget
        self.expected_rendering = deepcopy(expected_rendering)

    def _check_rendering(self) -> None:
        if (
            fixed_role_rendering_identity() != self.expected_rendering
            or self.adapter.settings_version != fixed_role_settings_version()
        ):
            raise InferenceRequestError((
                ContractViolation(
                    "INVALID_REQUEST", (),
                    "B3 native role/verifier transport differs from the frozen packet",
                ),
            ))

    def input_size(self, request: InferenceRequest) -> int:
        self._check_rendering()
        self.budget.check()
        return self.adapter.input_size(request)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.input_size(request)
        self.budget.admit()
        return await self.adapter.generate(request)


def retained_b3_model_allowance(checkpoint: BenchmarkCheckpoint) -> int:
    """Reconcile observed calls and reserve one slot for an unknown in-flight call.

    A returned inference result can establish actual adapter invocation. A call
    with no result might already have crossed the adapter boundary; its original
    reservation therefore consumes one remaining local dispatch permit until
    the genuine owner can reconcile it. Never treat it as zero on restart.
    """
    observed = sum(
        int(call.adapter_invoked)
        for attempt in checkpoint.verified.attempts
        for call in attempt.execution.calls
    )
    pending = checkpoint.verified.manifest.in_flight
    if pending is None or pending.execution is None:
        return observed
    pending_usage = sum(
        int(call.result.adapter_invoked) if call.result is not None else 1
        for call in pending.execution.call_prefix
    )
    return observed + pending_usage


def prepare(root: Path, directory: Path, batch_id: str) -> None:
    plan = frozen_fixed_role_plan(root, batch_id)
    directory.mkdir(parents=True, exist_ok=False)
    _exclusive(directory / "plan.json", _json(plan.model_dump(mode="json")))
    _exclusive(directory / "preregistration.json", _json(provenance(root)))


async def operate(
    *,
    root: Path,
    directory: Path,
    batch_id: str,
    python: Path,
    snapshot: Path,
    execute: bool,
    confirmed: bool,
) -> dict[str, object]:
    if execute and not confirmed:
        raise ValueError("execution requires separate authorization and explicit confirmation")
    plan = frozen_fixed_role_plan(root, batch_id)
    _, catalog = common_plan(root, batch_id)
    if (directory / "plan.json").read_bytes() != _json(plan.model_dump(mode="json")):
        raise ValueError("prepared plan differs from installed fixed-role profile")
    if (directory / "preregistration.json").read_bytes() != _json(provenance(root)):
        raise ValueError("prepared producer provenance differs")
    expected_rendering = fixed_role_rendering_identity()
    if execute:
        _local_tool_worker.check_snapshot(snapshot)
        deadline = _deadline(directory)
        budget = DispatchBudget(deadline, max_calls=MAX_CALLS)
        budget.check()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise ValueError("an explicitly authorized PostgreSQL environment is required")
    store = PostgresStore.from_url(url)
    try:
        environment = installed_benchmark_environment(
            root=root,
            plan=plan,
            catalog=catalog,
            store=store,
            python=python,
            snapshot=snapshot,
            owner_id=PROFILE_ID,
        )
        if execute:
            factory = environment.common.adapter_factory

            def budgeted() -> BudgetedFixedRoleAdapter:
                adapter = factory()
                if not isinstance(adapter, SharedNativeDispatcher):
                    raise TypeError("B3 requires its exact installed shared-native dispatcher")
                return BudgetedFixedRoleAdapter(adapter, budget, expected_rendering)

            environment = replace(
                environment,
                common=replace(environment.common, adapter_factory=budgeted),
            )
        producer = OwnedBenchmarkProducer(
            plan,
            environment,
            authority_directory=directory / "authority",
            bundle_directory=directory / "bundles",
            owner_id=PROFILE_ID,
        )
        head: BenchmarkCheckpoint | None
        if execute:
            assert environment.common.store is not None
            for case in installed_sources(root):
                await environment.common.store.retain_source(
                    "local-" + case.sop.sop_id, case.sop_bytes
                )
            await store.retain_source(
                "local-synthetic-dt",
                (root / "digital_twin/seed/dev-campus/r1.json").read_bytes(),
            )
            previous = await producer.inspect()
            if previous is not None:
                budget.used = retained_b3_model_allowance(previous)
                budget.check()
            remaining = max(0.0, budget.monotonic_deadline - time.monotonic())
            async with asyncio.timeout(remaining):
                head = await producer.execute()
        else:
            head = await producer.inspect()
        if head is None:
            return {
                "scope": "engineering_only",
                "status": "not_started",
                "model_quality": "not_assessed",
            }
        manifest = head.verified.manifest
        return {
            "scope": "engineering_only",
            "status": "inspected",
            "manifest_sha256": head.manifest_sha256,
            "planned": manifest.planned_run_count,
            "attempts": len(head.verified.attempts),
            "missing": len(manifest.missing_or_unexecuted),
            "in_flight": manifest.in_flight is not None,
            "offline_model_calls": 0,
            "model_quality": "not_assessed",
        }
    finally:
        await store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "inspect", "execute"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--confirm-authorized-local-execution", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.directory, args.batch_id)
        print(json.dumps({"status": "prepared_not_authorized_not_started", "planned_attempts": 1}))
        return
    if args.python is None or args.snapshot is None:
        parser.error("inspect/execute require explicit optional interpreter and snapshot")
    try:
        result = asyncio.run(
            operate(
                root=args.root,
                directory=args.directory,
                batch_id=args.batch_id,
                python=args.python,
                snapshot=args.snapshot,
                execute=args.command == "execute",
                confirmed=args.confirm_authorized_local_execution,
            )
        )
    except Exception as exc:  # noqa: BLE001 - never expose DB/provider exception text.
        print(
            json.dumps(
                {
                    "status": "failed",
                    "exception_kind": type(exc).__name__,
                    "action": "inspect retained evidence; do not redispatch uncertain attempts",
                }
            )
        )
        raise SystemExit(1) from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
