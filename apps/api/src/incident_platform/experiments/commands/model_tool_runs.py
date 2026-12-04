"""Prepare or run the model and tool checks."""

import argparse
import asyncio
import json
import time
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.files import write_new_file
from incident_platform.common.json_data import formatted_json_bytes
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.model_tool_settings import (
    PROFILE_ID,
    build_model_tool_plan,
    installed_sources,
    model_tool_source_hashes,
    transport_registry,
)
from incident_platform.experiments.inputs.runtime_keys import read_run_database_url
from incident_platform.experiments.runs.call_limits import MODEL_WORKER_RUN_SECONDS
from incident_platform.experiments.runs.model_tool_setup import (
    installed_environment,
)
from incident_platform.experiments.runs.tool_run import execute_common_batch
from incident_platform.experiments.storage.tool_run_checkpoints import (
    CommittedCommonCheckpoint,
    CommonCheckpointStore,
)
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.model import (
    INFERENCE_REQUEST_INVALID,
    AdapterResponse,
    InferenceRequest,
)
from incident_platform.inference.port import InferenceRequestError
from incident_platform.inference.transformers_tool_adapter import (
    TransformersToolAdapter,
)
from incident_platform.inference.transformers_tool_settings import native_rendering_identity
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.sop.source_profile import install_case_sources
from incident_platform.tools.source_contracts import SOURCE_TOOL_DECLARATIONS

MAX_CALLS = 12


MODEL_RUN_FAILED: Final = "failed"
CHECK_MODEL_RUN_RESULT: Final = (
    "Review the saved evidence. Confirm how the first attempt ended before starting another."
)


def rendering_settings() -> dict[str, JsonValue]:
    return native_rendering_identity(transport_registry(), SOURCE_TOOL_DECLARATIONS)


def run_setup(root: Path) -> dict[str, object]:
    package = Path(__file__).resolve().parents[2]
    return {
        "application_rendering": rendering_settings(),
        "profile": PROFILE_ID,
        "execution_authorized": False,
        "execution_started": False,
        "scope": "Check model requests and source tool calls.",
        "model_file_sha256": _transformers_tool_worker.MODEL_FILES,
        "runtime_packages": _transformers_tool_worker.RUNTIME,
        "python": _transformers_tool_worker.PYTHON_VERSION,
        "device": "cpu",
        "dtype": "bfloat16",
        "threads": 2,
        "interop_threads": 1,
        "max_calls": MAX_CALLS,
        "original_attempts": 4,
        "repetitions": 1,
        "retries": 0,
        "max_input_tokens_per_call": _transformers_tool_worker.MAX_INPUT_TOKENS,
        "max_generated_tokens_per_call": _transformers_tool_worker.MAX_OUTPUT_TOKENS,
        "max_input_tokens_total": MAX_CALLS * _transformers_tool_worker.MAX_INPUT_TOKENS,
        "max_generated_tokens_total": MAX_CALLS * _transformers_tool_worker.MAX_OUTPUT_TOKENS,
        "per_call_deadline_ms": 120000,
        "per_tool_deadline_ms": 5000,
        "campaign_dispatch_window_seconds": MODEL_WORKER_RUN_SECONDS,
        "per_attempt_wall_deadline": None,
        "storage_cleanup_limitations": "No separate hard storage/cleanup deadline; let the original cancellation reach the caller and unresolved reservations.",
        "paid_provider_requests": 0,
        "compute_cost": None,
        "compute_cost_reason": "compute cost was not measured",
        "source_sha256": model_tool_source_hashes(root),
        "implementation_sha256": {
            str(p.relative_to(package)): hash_bytes(p.read_bytes())
            for p in sorted(package.rglob("*.py"))
        },
    }


def prepare(root: Path, directory: Path, batch_id: str) -> None:
    plan, _ = build_model_tool_plan(root, batch_id)
    directory.mkdir(parents=True, exist_ok=False)
    write_new_file(directory / "plan.json", formatted_json_bytes(plan.model_dump(mode="json")))
    write_new_file(directory / "preregistration.json", formatted_json_bytes(run_setup(root)))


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
                        INFERENCE_REQUEST_INVALID,
                        (),
                        "the run has reached its model call limit",
                    ),
                )
            )

    def admit(self) -> None:
        self.check()
        self.used += 1


class BudgetedAdapter:
    provider = "transformers-worker"

    def __init__(
        self,
        adapter: TransformersToolAdapter,
        budget: DispatchBudget,
        expected_rendering: dict[str, JsonValue],
    ) -> None:
        self.adapter, self.budget = adapter, budget
        self.expected_rendering = deepcopy(expected_rendering)

    def _check_rendering(self) -> None:
        if (
            rendering_settings() != self.expected_rendering
            or self.adapter.tool_schema_json != self.expected_rendering["tool_schema_json"]
        ):
            raise InferenceRequestError(
                (
                    ContractViolation(
                        INFERENCE_REQUEST_INVALID,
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
        write_new_file(
            path,
            formatted_json_bytes(
                {
                    "started_at": start.isoformat(),
                    "deadline": (start + timedelta(seconds=MODEL_WORKER_RUN_SECONDS)).isoformat(),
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
        or deadline - start != timedelta(seconds=MODEL_WORKER_RUN_SECONDS)
    ):
        raise ValueError("The dispatch window does not match the saved limit.")
    return deadline


async def operate(
    *,
    root: Path,
    directory: Path,
    batch_id: str,
    python: Path,
    model_files: Path,
    execute: bool,
    confirmed: bool,
) -> dict[str, object]:
    if execute and not confirmed:
        raise ValueError("execution requires separate authorization and an explicit confirmation")
    plan, catalog = build_model_tool_plan(root, batch_id)
    # Recompute original sources, exact profile and installed implementation before any DB effect.
    if (directory / "plan.json").read_bytes() != formatted_json_bytes(plan.model_dump(mode="json")):
        raise ValueError("prepared plan differs from installed profile")
    if (directory / "preregistration.json").read_bytes() != formatted_json_bytes(run_setup(root)):
        raise ValueError("The saved setup record does not match the installed settings.")
    expected_rendering = rendering_settings()
    if execute:
        _transformers_tool_worker.check_model_files(model_files)
        deadline = _deadline(directory)
        budget = DispatchBudget(deadline)
        budget.check()
    # No database URL is copied into a plan, artifact, error message or subprocess.
    store = PostgresStore.from_url(read_run_database_url())
    try:
        env = installed_environment(
            root=root, plan=plan, catalog=catalog, store=store, python=python, model_files=model_files
        )
        if execute:
            actual_factory = env.adapter_factory

            def factory() -> BudgetedAdapter:
                adapter = actual_factory()
                if not isinstance(adapter, TransformersToolAdapter):
                    raise TypeError("the profile requires the installed model adapter")
                return BudgetedAdapter(adapter, budget, expected_rendering)

            env = replace(env, adapter_factory=factory)
        head: CommittedCommonCheckpoint | None
        checkpoints = CommonCheckpointStore(directory / "authority", env)
        if execute:
            remaining = max(0.0, (deadline - datetime.now(UTC)).total_seconds())
            async with asyncio.timeout(remaining):
                # Sources are saved unchanged by the database service that reads them.
                assert env.store is not None
                for case in installed_sources(root):
                    await env.store.register_source("case_procedure_" + case.sop.sop_id, case.sop_bytes)
                await store.register_source(
                    "sample-campus-map",
                    install_case_sources(root).map_bytes,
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
                "scope": "workflow_check",
                "status": "not_started",
                "model_quality": "not_assessed",
            }
        manifest = head.verified.manifest
        return {
            "scope": "workflow_check",
            "status": "inspected",
            "manifest_sha256": head.manifest_sha256,
            "planned": manifest.planned_run_count,
            "attempts": len(head.verified.attempts),
            "missing": len(manifest.missing_or_unexecuted),
            "in_flight": manifest.in_flight is not None,
            "output_reviews_during_check": head.verified.output_reviews_during_check,
            "model_calls_during_check": 0,
            "model_quality": "not_assessed",
        }
    finally:
        await store.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "inspect", "execute"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--model-files", metavar="DIRECTORY", type=Path)
    parser.add_argument("--confirm-model-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.root, args.directory, args.batch_id)
        print(json.dumps({"status": "prepared_not_authorized_not_started", "planned_attempts": 4}))
        return
    if args.python is None or args.model_files is None:
        parser.error("inspect and execute require --python and --model-files")
    try:
        result = asyncio.run(
            operate(
                root=args.root,
                directory=args.directory,
                batch_id=args.batch_id,
                python=args.python,
                model_files=args.model_files,
                execute=args.command == "execute",
                confirmed=args.confirm_model_run,
            )
        )
    # Database errors can contain passwords, so report only the error type.
    except Exception as exc:  # noqa: BLE001
        # DB/OS exceptions can contain credentials or input. Keep the files already saved and
        # expose only the exception type, never exception strings or connection URLs.
        print(
            json.dumps(
                {
                    "status": MODEL_RUN_FAILED,
                    "exception_kind": type(exc).__name__,
                    "action": CHECK_MODEL_RUN_RESULT,
                }
            )
        )
        raise SystemExit(1) from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
