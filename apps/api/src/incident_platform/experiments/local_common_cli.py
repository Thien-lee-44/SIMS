"""Opt-in engineering profile CLI; preparation does not authorize or start inference."""

import argparse
import asyncio
import json
import os
import time
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

from pydantic import JsonValue

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.common_checkpoint import (
    CommittedCommonCheckpoint,
    CommonCheckpointStore,
)
from incident_platform.experiments.common_execution import execute_common_batch
from incident_platform.experiments.local_common_environment import (
    installed_environment,
)
from incident_platform.experiments.local_common_profile import (
    DECLARATIONS,
    PROFILE_ID,
    SOURCE_SHA256,
    frozen_plan,
    installed_sources,
    transport_registry,
)
from incident_platform.inference import _local_tool_worker
from incident_platform.inference.local_tool_codec import CODEC_VERSION
from incident_platform.inference.local_tool_identity import native_rendering_identity
from incident_platform.inference.local_tool_transformers import (
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    LocalToolTransformersAdapter,
)
from incident_platform.inference.model import AdapterResponse, InferenceRequest
from incident_platform.inference.port import InferenceRequestError
from incident_platform.persistence.store import PostgresStore

MAX_CALLS = 12
CAMPAIGN_SECONDS = 1800


def _json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _exclusive(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def rendering_provenance() -> dict[str, JsonValue]:
    return native_rendering_identity(transport_registry(), DECLARATIONS)


def provenance(root: Path) -> dict[str, object]:
    package = Path(__file__).resolve().parents[1]
    return {
        "application_rendering": rendering_provenance(),
        "profile": PROFILE_ID,
        "codec": CODEC_VERSION,
        "execution_authorized": False,
        "execution_started": False,
        "scope": "proposed engineering transport/runner smoke; not semantic quality",
        "model_file_sha256": _local_tool_worker.MODEL_FILES,
        "runtime_packages": _local_tool_worker.RUNTIME,
        "python": "3.12.14",
        "device": "cpu",
        "dtype": "bfloat16",
        "threads": 2,
        "interop_threads": 1,
        "max_calls": MAX_CALLS,
        "original_attempts": 4,
        "repetitions": 1,
        "retries": 0,
        "max_input_tokens_per_call": MAX_INPUT_TOKENS,
        "max_generated_tokens_per_call": MAX_OUTPUT_TOKENS,
        "max_input_tokens_total": MAX_CALLS * MAX_INPUT_TOKENS,
        "max_generated_tokens_total": MAX_CALLS * MAX_OUTPUT_TOKENS,
        "per_call_deadline_ms": 120000,
        "per_tool_deadline_ms": 5000,
        "campaign_dispatch_window_seconds": CAMPAIGN_SECONDS,
        "per_attempt_wall_deadline": None,
        "storage_cleanup_limitations": "No separate hard storage/cleanup deadline; preserve cancellation and unresolved reservations.",
        "paid_provider_requests": 0,
        "compute_cost": None,
        "compute_cost_reason": "local compute is not free and has not been measured",
        "source_sha256": SOURCE_SHA256,
        "implementation_sha256": {
            str(p.relative_to(package)): sha256(p.read_bytes()).hexdigest()
            for p in sorted(package.rglob("*.py"))
        },
    }


def prepare(root: Path, directory: Path, batch_id: str) -> None:
    plan, _ = frozen_plan(root, batch_id)
    directory.mkdir(parents=True, exist_ok=False)
    _exclusive(directory / "plan.json", _json(plan.model_dump(mode="json")))
    _exclusive(directory / "preregistration.json", _json(provenance(root)))


class DispatchBudget:
    def __init__(
        self, deadline: datetime, used: int = 0, *, max_calls: int = MAX_CALLS
    ) -> None:
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("positive explicit dispatch ceiling required")
        self.max_calls = max_calls
        self.deadline = deadline
        self.monotonic_deadline = time.monotonic() + max(
            0.0, (deadline - datetime.now(UTC)).total_seconds()
        )
        self.used = used

    def check(self) -> None:
        if (
            self.used >= self.max_calls
            or datetime.now(UTC) >= self.deadline
            or time.monotonic() >= self.monotonic_deadline
        ):
            raise InferenceRequestError(
                (
                    ContractViolation(
                        "INVALID_REQUEST",
                        (),
                        "the frozen local campaign dispatch allowance is exhausted",
                    ),
                )
            )

    def admit(self) -> None:
        self.check()
        self.used += 1


class BudgetedAdapter:
    provider = "local-transformers"

    def __init__(
        self,
        adapter: LocalToolTransformersAdapter,
        budget: DispatchBudget,
        expected_rendering: dict[str, JsonValue],
    ) -> None:
        self.adapter, self.budget = adapter, budget
        self.expected_rendering = deepcopy(expected_rendering)

    def _check_rendering(self) -> None:
        if (
            rendering_provenance() != self.expected_rendering
            or self.adapter.tool_schema_json != self.expected_rendering["tool_schema_json"]
        ):
            raise InferenceRequestError(
                (
                    ContractViolation(
                        "INVALID_REQUEST",
                        (),
                        "installed native rendering differs from the preregistered profile",
                    ),
                )
            )

    def input_size(self, request: InferenceRequest) -> int:
        self._check_rendering()
        self.budget.check()
        return self.adapter.input_size(request)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self._check_rendering()
        self.budget.admit()
        return await self.adapter.generate(request)


def _deadline(directory: Path) -> datetime:
    path = directory / "dispatch-window.json"
    if not path.exists():
        start = datetime.now(UTC)
        _exclusive(
            path,
            _json(
                {
                    "started_at": start.isoformat(),
                    "deadline": (start + timedelta(seconds=CAMPAIGN_SECONDS)).isoformat(),
                }
            ),
        )
    record = strict_json_loads(path.read_bytes())
    if not isinstance(record, dict) or set(record) != {"started_at", "deadline"}:
        raise ValueError("invalid persisted dispatch window")
    start, deadline = (
        datetime.fromisoformat(record["started_at"]),
        datetime.fromisoformat(record["deadline"]),
    )
    if (
        start.utcoffset() is None
        or deadline.utcoffset() is None
        or deadline - start != timedelta(seconds=CAMPAIGN_SECONDS)
    ):
        raise ValueError("dispatch window differs from frozen bound")
    return deadline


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
        raise ValueError("execution requires separate authorization and an explicit confirmation")
    plan, catalog = frozen_plan(root, batch_id)
    # Recompute original sources, exact profile and installed implementation before any DB effect.
    if (directory / "plan.json").read_bytes() != _json(plan.model_dump(mode="json")):
        raise ValueError("prepared plan differs from installed profile")
    if (directory / "preregistration.json").read_bytes() != _json(provenance(root)):
        raise ValueError("prepared producer provenance differs")
    expected_rendering = rendering_provenance()
    if execute:
        _local_tool_worker.check_snapshot(snapshot)
        deadline = _deadline(directory)
        budget = DispatchBudget(deadline)
        budget.check()
    # No database URL is copied into a plan, artifact, error message or subprocess.
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise ValueError("an explicitly authorized PostgreSQL environment is required")
    store = PostgresStore.from_url(url)
    try:
        env = installed_environment(
            root=root, plan=plan, catalog=catalog, store=store, python=python, snapshot=snapshot
        )
        if execute:
            actual_factory = env.adapter_factory

            def factory() -> BudgetedAdapter:
                adapter = actual_factory()
                if not isinstance(adapter, LocalToolTransformersAdapter):
                    raise TypeError("installed profile requires the pinned local adapter")
                return BudgetedAdapter(adapter, budget, expected_rendering)

            env = replace(env, adapter_factory=factory)
        head: CommittedCommonCheckpoint | None
        checkpoints = CommonCheckpointStore(directory / "authority", env)
        if execute:
            remaining = max(0.0, (deadline - datetime.now(UTC)).total_seconds())
            async with asyncio.timeout(remaining):
                # Sources are retained unchanged by the real DB owner, never generic audit import.
                assert env.store is not None
                for case in installed_sources(root):
                    await env.store.retain_source("local-" + case.sop.sop_id, case.sop_bytes)
                await store.retain_source(
                    "local-synthetic-dt",
                    (root / "digital_twin/seed/dev-campus/r1.json").read_bytes(),
                )
                previous = await checkpoints.latest(plan)
                if previous is not None:
                    budget.used = sum(
                        c.adapter_invoked
                        for a in previous.verified.attempts
                        for c in a.execution.calls
                    )
                head = await execute_common_batch(
                    plan, env, checkpoint_store=checkpoints, bundle_directory=directory / "bundles"
                )
        else:
            head = await checkpoints.latest(plan)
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
            "offline_assessments": head.verified.offline_assessments,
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
        print(json.dumps({"status": "prepared_not_authorized_not_started", "planned_attempts": 4}))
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
    except Exception as exc:  # noqa: BLE001 - CLI exception strings may contain DB credentials.
        # DB/OS exceptions can contain credentials or input. Preserve artifacts and
        # expose only the exception type, never exception strings or connection URLs.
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
