"""Explicit config6 B1/B2/B3 local composition; preparation does not authorize execution."""

import argparse
import asyncio
import json
import os
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from incident_platform.contracts.errors import ContractViolation
from incident_platform.experiments.benchmark_config_identity import verify_identities_v6
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.local_benchmark_profiles import (
    DEFAULT_PROFILE,
    LOCAL_PROFILES,
    LocalBenchmarkProfile,
    index_profiles,
)
from incident_platform.experiments.local_benchmark_transport import (
    benchmark_projections,
    benchmark_rendering_identity,
)
from incident_platform.experiments.local_common_cli import (
    DispatchBudget,
    _deadline,
    _exclusive,
    _json,
)
from incident_platform.experiments.local_common_cli import provenance as common_provenance
from incident_platform.experiments.local_common_environment import installed_benchmark_environment
from incident_platform.experiments.local_common_profile import ORIGIN, resources
from incident_platform.experiments.local_fixed_role_cli import retained_b3_model_allowance
from incident_platform.experiments.scenario_inputs import snapshot_scenario_base
from incident_platform.inference import _local_tool_worker
from incident_platform.inference.local_tool_transformers import (
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_TIMEOUT_MS,
    MODEL,
)
from incident_platform.inference.model import AdapterResponse, InferenceRequest
from incident_platform.inference.port import InferenceRequestError
from incident_platform.inference.shared_native_adapter import (
    SharedNativeDispatcher,
    shared_settings_version,
)
from incident_platform.inference.shared_native_codec import CODEC_VERSION
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.variants import generate_variant

OWNER_ID = DEFAULT_PROFILE.profile_id


def validate_plan(
    root: Path,
    plan: FrozenBenchmarkPlan,
    *,
    profile: LocalBenchmarkProfile = DEFAULT_PROFILE,
) -> ValidatedCatalog:
    """Check installed sources, effective identities and supported transport before any dispatch."""
    catalog = load_seed_catalog(root / "scenarios")
    cases = {case.scenario_id: case for case in profile.sources(root)}
    version = shared_settings_version(benchmark_rendering_identity(plan))
    for config in plan.configs:
        case = cases.get(config.scenario.scenario_id)
        seed = catalog.find(config.scenario.scenario_id, config.scenario.scenario_version)
        if case is None or seed is None:
            raise ValueError("plan requires sources outside the installed local source owner")
        verify_identities_v6(
            config, generate_variant(snapshot_scenario_base(seed.base), config.scenario.evidence_variant).instance,
            replay_origin=datetime.fromisoformat(ORIGIN),
        )
        common = config.common_factors
        settings = common.verifier.settings
        if (common.resources.source_profile != resources(case).source_profile
            or common.model != MODEL or settings.settings_version != version
            or settings.temperature != 0.0 or settings.top_p is not None or settings.seed is not None
            or settings.max_output_tokens is None
            or not 1 <= settings.max_output_tokens <= MAX_OUTPUT_TOKENS
            or common.inference.timeout_ms > MAX_TIMEOUT_MS):
            raise ValueError("plan differs from installed shared-native resources or settings")
    return catalog


def provenance(
    root: Path,
    plan: FrozenBenchmarkPlan,
    max_calls: int,
    *,
    profile: LocalBenchmarkProfile = DEFAULT_PROFILE,
) -> dict[str, object]:
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("positive explicit dispatch ceiling required")
    document = common_provenance(root)
    for field in ("repetitions", "retries", "per_call_deadline_ms", "per_tool_deadline_ms"):
        document.pop(field)
    document.update(
        profile=profile.profile_id, scope="explicit config6 engineering execution; no quality oracle",
        application_rendering=benchmark_rendering_identity(plan), codec=CODEC_VERSION,
        effective_settings_version=shared_settings_version(benchmark_rendering_identity(plan)),
        max_calls=max_calls, original_attempts=len(plan.configs),
        max_input_tokens_total=max_calls * MAX_INPUT_TOKENS,
        max_generated_tokens_total=max_calls * MAX_OUTPUT_TOKENS,
        configurations=sorted({config.configuration for config in plan.configs}),
        retry_policies=[config.common_factors.inference.retry.model_dump(mode="json")
                        for config in plan.configs],
        plan_status="explicit_input_not_approval",
    )
    if profile != DEFAULT_PROFILE:
        document["source_scope"] = sorted(profile.scenario_ids)
    return document


def prepare(
    root: Path,
    directory: Path,
    plan: FrozenBenchmarkPlan,
    max_calls: int,
    *,
    profile: LocalBenchmarkProfile = DEFAULT_PROFILE,
) -> None:
    validate_plan(root, plan, profile=profile)
    packet = provenance(root, plan, max_calls, profile=profile)
    directory.mkdir(parents=True, exist_ok=False)
    _exclusive(directory / "plan.json", _json(plan.model_dump(mode="json")))
    _exclusive(directory / "preregistration.json", _json(packet))


class BudgetedBenchmarkAdapter:
    """Shared reasoning/verifier allowance, including the original unresolved call reservation."""

    provider = "local-transformers"

    def __init__(self, adapter: SharedNativeDispatcher, budget: DispatchBudget,
                 plan: FrozenBenchmarkPlan) -> None:
        self.adapter, self.budget, self.plan = adapter, budget, plan
        self.expected_version = shared_settings_version(benchmark_rendering_identity(plan))

    def input_size(self, request: InferenceRequest) -> int:
        if (self.adapter.settings_version != self.expected_version
            or shared_settings_version(benchmark_rendering_identity(self.plan)) != self.expected_version):
            raise InferenceRequestError((ContractViolation(
                "INVALID_REQUEST", (), "native benchmark transport changed after preparation",
            ),))
        self.budget.check()
        return self.adapter.input_size(request)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.input_size(request)
        self.budget.admit()
        return await self.adapter.generate(request)


async def operate(*, root: Path, directory: Path, plan: FrozenBenchmarkPlan, max_calls: int,
                  python: Path, snapshot: Path, execute: bool, confirmed: bool,
                  profile: LocalBenchmarkProfile = DEFAULT_PROFILE) -> dict[str, object]:
    if execute and not confirmed:
        raise ValueError("execution requires separate authorization and explicit confirmation")
    catalog = validate_plan(root, plan, profile=profile)
    if (directory / "plan.json").read_bytes() != _json(plan.model_dump(mode="json")):
        raise ValueError("prepared plan differs from explicit expected plan")
    if (directory / "preregistration.json").read_bytes() != _json(provenance(root, plan, max_calls, profile=profile)):
        raise ValueError("prepared producer provenance or dispatch allowance differs")
    if execute:
        _local_tool_worker.check_snapshot(snapshot)
        budget = DispatchBudget(_deadline(directory), max_calls=max_calls)
        budget.check()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise ValueError("an explicitly authorized PostgreSQL environment is required")
    store = PostgresStore.from_url(url)
    try:
        environment = installed_benchmark_environment(
            root=root, plan=plan, catalog=catalog, store=store, python=python, snapshot=snapshot,
            owner_id=profile.profile_id, projections=benchmark_projections(plan), profile=profile,
        )
        if execute:
            factory = environment.common.adapter_factory

            def budgeted() -> BudgetedBenchmarkAdapter:
                adapter = factory()
                if not isinstance(adapter, SharedNativeDispatcher):
                    raise TypeError("common benchmark requires its exact native dispatcher")
                return BudgetedBenchmarkAdapter(adapter, budget, plan)

            environment = replace(environment, common=replace(environment.common, adapter_factory=budgeted))
        producer = OwnedBenchmarkProducer(
            plan, environment, authority_directory=directory / "authority",
            bundle_directory=directory / "bundles", owner_id=profile.profile_id,
        )
        head = await producer.inspect()
        if execute:
            assert environment.common.store is not None
            for case in profile.sources(root):
                await environment.common.store.retain_source("local-" + case.sop.sop_id, case.sop_bytes)
            await store.retain_source("local-synthetic-dt", (root / "digital_twin/seed/dev-campus/r1.json").read_bytes())
            if head is not None:
                budget.used = retained_b3_model_allowance(head)
                budget.check()
            async with asyncio.timeout(max(0.0, budget.monotonic_deadline - time.monotonic())):
                head = await producer.execute()
        if head is None:
            return {"scope": "engineering_only", "status": "not_started", "model_quality": "not_assessed"}
        manifest = head.verified.manifest
        return {
            "scope": "engineering_only", "status": "inspected", "manifest_sha256": head.manifest_sha256,
            "planned": manifest.planned_run_count, "attempts": len(head.verified.attempts),
            "missing": len(manifest.missing_or_unexecuted), "in_flight": manifest.in_flight is not None,
            "model_quality": "not_assessed",
        }
    finally:
        await store.close()


def main() -> None:
    profiles = index_profiles(LOCAL_PROFILES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "inspect", "execute"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument(
        "--profile", choices=profiles, default=OWNER_ID,
        help="select one registered local runtime profile (does not authorize execution)",
    )
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--max-calls", required=True, type=int)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--confirm-authorized-local-execution", action="store_true")
    args = parser.parse_args()
    plan = FrozenBenchmarkPlan.model_validate_json(args.plan.read_bytes())
    profile = profiles[args.profile]
    if args.command == "prepare":
        prepare(args.root, args.directory, plan, args.max_calls, profile=profile)
        print(json.dumps({"status": "prepared_not_authorized_not_started", "planned_attempts": len(plan.configs)}))
        return
    if args.python is None or args.snapshot is None:
        parser.error("inspect/execute require explicit interpreter and snapshot")
    try:
        result = asyncio.run(operate(
            root=args.root, directory=args.directory, plan=plan, max_calls=args.max_calls,
            python=args.python, snapshot=args.snapshot, execute=args.command == "execute",
            confirmed=args.confirm_authorized_local_execution, profile=profile,
        ))
    except Exception as exc:  # noqa: BLE001 - never expose DB/provider exception text.
        print(json.dumps({"status": "failed", "exception_kind": type(exc).__name__,
                          "action": "inspect retained evidence; do not redispatch uncertain attempts"}))
        raise SystemExit(1) from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
