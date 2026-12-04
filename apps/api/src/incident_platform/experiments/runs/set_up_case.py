"""Open storage, case sources and model access for a comparison."""

from asyncio import CancelledError
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import BaseModel, Field, model_validator

from incident_platform.agents.role_settings import SavedToolDefinition
from incident_platform.agents.router import FindRoutingFactsInState
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.environment import read_process_secret
from incident_platform.common.json_bytes import write_model_json
from incident_platform.common.validation import build_rule_pipeline
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import ALL_SAVED_EVIDENCE, RawSelectionKey
from incident_platform.contracts.run_names import is_routing_check
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.runtime_keys import RuntimeEnvironment
from incident_platform.experiments.inputs.settings import ObservedNativeConfig, ObservedNativePlan
from incident_platform.experiments.inputs.transport_settings import ObservedWorkerTransport
from incident_platform.experiments.runs.b4_progress import (
    B4ProgressReader,
    B4RoutingTestPlan,
    check_b4_routing_test_settings,
)
from incident_platform.experiments.runs.model_adapters import (
    ModelAdapterInputs,
    ModelHttpProgress,
    ModelWorkerInstall,
    guidance_generation_settings,
    make_model_adapter,
)
from incident_platform.experiments.runs.run_dependencies import (
    ObservedAttemptIds,
    ObservedCampaignInstallation,
    RunEvidenceInput,
)
from incident_platform.experiments.runs.selected_cases import MAX_CASE_WORKERS
from incident_platform.experiments.runs.setup import RunnerFactory
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.setup_case_sources import (
    CaseSourceSetup,
    RunCaseSelection,
)
from incident_platform.experiments.sources.source_read_log import CaseSourceLog
from incident_platform.experiments.storage.archive import (
    ObservedNativeAttempt,
)
from incident_platform.experiments.storage.run_records import Sha256Hex, path_safe_id
from incident_platform.guidance.model_choice import ChooseWithModel
from incident_platform.guidance.service import GuidanceChoice, GuidanceService
from incident_platform.guidance.settings import GuidanceSettings
from incident_platform.guidance.store import GuideRequest, Passage
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    PositiveInt,
    RunContext,
)
from incident_platform.inference.port import InferenceAdapter, InferencePort
from incident_platform.ingestion.service import EvidenceIngestionService
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.raw_evidence_store import RawEvidenceFileStore
from incident_platform.persistence.roles.source_role_history_store import ReadStateRoutingFacts
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.source_contracts import (
    CASE_SOURCE_TOOL_DECLARATIONS,
    case_source_tool_definition,
)

EnvironmentName = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]*$")]


class ObservedBatchAllocation(FullRecord):
    plan_sha256: Sha256Hex
    max_attempts: PositiveInt
    max_model_calls: PositiveInt
    max_reserved_output_tokens: PositiveInt


ComparisonRuntimeKind = Literal["comparison_runtime"]
COMPARISON_RUNTIME: Final = get_args(ComparisonRuntimeKind)[0]


class ObservedRuntimeConfig(FullRecord):
    schema_id: ComparisonRuntimeKind
    service_id: StableId
    database_url_env: EnvironmentName
    provider_key_env: EnvironmentName | None
    allocations: tuple[ObservedBatchAllocation, ...]
    max_total_attempts: PositiveInt
    max_total_model_calls: PositiveInt
    max_total_reserved_output_tokens: PositiveInt

    @model_validator(mode="after")
    def _allocations(self) -> Self:
        problems = _check_runtime_settings(self, None)
        if problems:
            raise ValueError(" ".join(problems))
        return self


def _check_credential_names(config: ObservedRuntimeConfig, _context: None) -> tuple[str, ...]:
    if config.database_url_env == config.provider_key_env:
        return ("Use different environment variables for the database and the model service.",)
    return ()


def _check_plan_keys(config: ObservedRuntimeConfig, _context: None) -> tuple[str, ...]:
    if not config.allocations or len({item.plan_sha256 for item in config.allocations}) != len(config.allocations):
        return ("Use one budget entry for each saved plan.",)
    return ()


def _check_total_budget(config: ObservedRuntimeConfig, _context: None) -> tuple[str, ...]:
    budgets = (
        (sum(item.max_attempts for item in config.allocations), config.max_total_attempts, "attempts"),
        (sum(item.max_model_calls for item in config.allocations), config.max_total_model_calls, "model calls"),
        (sum(item.max_reserved_output_tokens for item in config.allocations),
         config.max_total_reserved_output_tokens, "output tokens"),
    )
    return tuple(f"The saved plans exceed the run budget for {name}." for total, limit, name in budgets if total > limit)


_check_runtime_settings = build_rule_pipeline(
    _check_credential_names, _check_plan_keys, _check_total_budget, stop_on_error=False,
)


class B4RunApproval(FullRecord):
    """The operator approves the B4 inputs, sources and routing rules."""

    schema_id: Literal["b4_run_approval"]
    plan_sha256: Sha256Hex
    reviewer_id: StableId
    review_path: Annotated[str, Field(min_length=1)]
    review_sha256: Sha256Hex
    b4_config_hashes: dict[StableId, Sha256Hex]


def check_b4_plan_approval(plan: ObservedNativePlan, approval_file: Path) -> None:
    decision = B4RunApproval.model_validate(strict_json_loads(approval_file.read_bytes()))
    if decision.plan_sha256 != hash_bytes(write_model_json(plan)):
        raise ValueError("B4 approval does not match the saved plan")
    expected = {item.config_id: item.config_hash.value for item in plan.configs if item.configuration == B4}
    if not expected or decision.b4_config_hashes != expected:
        raise ValueError("B4 approval must select the exact routing configurations")
    review = approval_file.parent / decision.review_path
    if hash_bytes(review.read_bytes()) != decision.review_sha256:
        raise ValueError("the B4 review differs from the approved file")


def plan_budget(plan: ObservedNativePlan) -> ObservedBatchAllocation:
    attempts = calls = tokens = 0
    for config in plan.configs:
        common = config.common_factors
        count = common.inference.retry.max_attempts
        output_tokens = common.resources.settings.max_output_tokens
        if output_tokens is None:
            raise ValueError("campaign reservation requires an explicit per-call output token cap")
        attempts += count
        calls += count * common.resources.max_calls
        tokens += count * common.resources.max_calls * output_tokens
    return ObservedBatchAllocation(
        plan_sha256=hash_bytes(write_model_json(plan)), max_attempts=attempts,
        max_model_calls=calls, max_reserved_output_tokens=tokens,
    )


def _allocation(plan: ObservedNativePlan, runtime: ObservedRuntimeConfig) -> None:
    needed = plan_budget(plan)
    selected = next((item for item in runtime.allocations if item.plan_sha256 == needed.plan_sha256), None)
    if selected is None:
        raise ValueError("the saved plan has no run budget")
    if (needed.max_attempts > selected.max_attempts or needed.max_model_calls > selected.max_model_calls
            or needed.max_reserved_output_tokens > selected.max_reserved_output_tokens):
        raise ValueError("the planned runs and retries exceed the run budget")


async def _schema_only(context: RunContext, arguments: BaseModel) -> object:
    raise RuntimeError("transport schema registry cannot execute source observations")


def installed_case_tool_registry() -> ToolRegistry:
    return ToolRegistry(case_source_tool_definition(tool.name, _schema_only)
                        for tool in CASE_SOURCE_TOOL_DECLARATIONS)


def transport_registry(config: ObservedNativeConfig) -> ToolRegistry:
    registry = installed_case_tool_registry()
    for saved_tool in config.common_factors.resources.tools:
        definition = registry.resolve(saved_tool.declaration)
        if definition is None or saved_tool != SavedToolDefinition(
            declaration=definition.declaration, input_contract=definition.input_contract,
            output_contract=definition.output_contract, effects=definition.effects,
        ):
            raise ValueError("the selected model tool differs from the installed source tool")
    return registry


async def install_observed_campaign(
    *, plan: ObservedNativePlan, repository_root: Path, authority_directory: Path,
    bundle_directory: Path, runtime_config: Path,
    inspection_only: bool = False,
    http_progress: ModelHttpProgress | None = None,
    b4_test_plan: B4RoutingTestPlan | None = None,
    runner_factory: RunnerFactory | None = None,
    guidance_settings: GuidanceSettings | None = None,
    worker: ModelWorkerInstall | None = None,
) -> ObservedCampaignInstallation:
    checked = ObservedNativePlan.model_validate(plan)
    if b4_test_plan is not None:
        if inspection_only or not is_routing_check(checked.configs[0].suite_id):
            raise ValueError("routing test cases require a new selected B4 run")
        for config in checked.configs:
            if config.configuration == B4:
                check_b4_routing_test_settings(config, b4_test_plan)
    if guidance_settings is not None and inspection_only:
        raise ValueError("Guidance requires a new selected B4 run.")
    runtime = ObservedRuntimeConfig.model_validate(strict_json_loads(runtime_config.read_bytes()))
    _allocation(checked, runtime)
    root = repository_root.resolve(strict=True)
    authority, bundles = authority_directory.absolute(), bundle_directory.absolute()
    if authority.resolve() == bundles.resolve() or authority.resolve() in bundles.resolve().parents or bundles.resolve() in authority.resolve().parents:
        raise ValueError("private runtime authority and export bundles must be separate")
    if any(parent.is_symlink() for directory in (authority, bundles) for parent in (directory, *directory.parents)):
        raise ValueError("runtime authority and export paths cannot contain symbolic links")
    cases = {case.case_id: case for case in load_comparison_cases(root)}
    for config in checked.configs:
        selected = cases.get(config.scenario.scenario_instance_id)
        if selected is None or (selected.scenario_id, selected.scenario_input_id) != (
            config.scenario.scenario_id, config.scenario.scenario_input_id,
        ):
            raise ValueError("plan selects a case outside the original case set")
        transport_registry(config)
    uses_worker = isinstance(checked.configs[0].common_factors.transport, ObservedWorkerTransport)
    if not inspection_only:
        if uses_worker != (worker is not None) or uses_worker != (runtime.provider_key_env is None):
            raise ValueError("The model setup must match the saved transport.")
        if worker is not None:
            _transformers_tool_worker.check_model_files(worker.model_files)
    # Store creation does not connect or migrate. All later State operations use
    # this real installation. Keep the URL entirely outside plans and arguments.
    private = RuntimeEnvironment(root, runtime.database_url_env, runtime.provider_key_env,
                                 checked.configs[0].common_factors.transport.kind,
                                 process_read=read_process_secret)

    def adapter_factory(
        config: ObservedNativeConfig, *, guide_generation: GenerationSettings | None = None,
    ) -> InferenceAdapter:
        if inspection_only:
            raise RuntimeError("read-only inspection cannot construct an inference adapter")
        if config not in checked.configs:
            raise ValueError("inference configuration is outside the independently installed plan")
        transport = config.common_factors.transport
        key = None if uses_worker else replace(private, transport=transport.kind).provider()
        return make_model_adapter(ModelAdapterInputs(
            config, key, transport_registry(config),
            http_progress=http_progress,
            guide_generation=guide_generation,
            worker=worker,
        ))

    def source_checkpoint(config: ObservedNativeConfig, ids: ObservedAttemptIds, *, reopen_only: bool = False) -> CaseSourceLog:
        if config not in checked.configs or ids.config_id != config.config_id:
            raise ValueError("source checkpoint configuration differs from the installed plan")
        binding = load_case_sources(root, config.scenario.scenario_instance_id, config.dt_condition)
        context = RunContext(run_id=ids.run_id, incident_id=ids.incident_id,
                             trace_id=ids.ingestion_trace_id, state_version=None, role=None)
        return CaseSourceLog(
            authority_directory=authority / "sources" / path_safe_id(ids.run_id),
            artifact_directory=bundles / "source-observations" / path_safe_id(ids.run_id),
            binding=binding, ingestion_context=context, create=not (inspection_only or reopen_only),
        )

    def sources_for(config: ObservedNativeConfig, ids: ObservedAttemptIds, *, reopen_only: bool = False) -> CaseSourceSetup:
        if config not in checked.configs or ids.config_id != config.config_id:
            raise ValueError("The source reader settings differ from the run plan.")
        return CaseSourceSetup(root, (RunCaseSelection(
            ids.run_id, ids.incident_id, ids.ingestion_trace_id,
            config.scenario.scenario_instance_id, config.dt_condition,
        ),), checkpoints={ids.run_id: source_checkpoint(config, ids, reopen_only=reopen_only)})

    def raw_for(context: RunContext, *, reopen_only: bool = False) -> RunEvidenceInput:
        if context.state_version is not None:
            raise ValueError("The evidence-only reader needs a run without incident state.")
        key = RawSelectionKey(run_id=context.run_id, incident_id=context.incident_id,
                              selection_id="initial_evidence_selection", selection_policy_id=ALL_SAVED_EVIDENCE)
        source = RawEvidenceFileStore(authority / "intake_evidence" / path_safe_id(context.run_id), key,
                                          create=not (inspection_only or reopen_only))
        return RunEvidenceInput(EvidenceIngestionService(source), source, key)

    async def check_recorded_attempt(config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
        from incident_platform.experiments.storage.check_original_run import (
            check_original_run_artifacts,
        )
        await check_original_run_artifacts(
            store=store, config=config, attempt=attempt,
            sources_for=lambda selected, ids: sources_for(selected, ids, reopen_only=True),
            raw_for=lambda context: raw_for(context, reopen_only=True),
            source_checkpoint=lambda selected, ids: source_checkpoint(selected, ids, reopen_only=True),
            authority_directory=authority,
            service_id=runtime.service_id,
        )

    async def check_run_artifacts(config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
        from incident_platform.experiments.storage.batch_checkpoints import (
            verify_private_observed_origin,
        )
        await verify_private_observed_origin(authority, checked, config, attempt)
        await check_recorded_attempt(config, attempt)

    resources = AsyncExitStack()
    try:
        store = PostgresStore.from_url(private.database().get_secret_value())
        resources.push_async_callback(store.close)
        routing = (B4ProgressReader(suite_id=checked.configs[0].suite_id)
                   if b4_test_plan is not None else ReadStateRoutingFacts(FindRoutingFactsInState()))
        guidance = None
        if guidance_settings is not None:
            guidance_config = next(config for config in checked.configs if config.configuration == B4)
            guidance_store = guidance_settings.open_store()
            resources.push_async_callback(guidance_store.engine.dispose)

            async def choose(request: GuideRequest, passages: tuple[Passage, ...]) -> GuidanceChoice | None:
                # Construct the adapter on first use, after the source and access are checked.
                common = guidance_config.common_factors.resources
                generation = common.settings.model_copy(update={
                    "max_output_tokens": min(common.settings.max_output_tokens or 128, 128),
                })
                adapter = adapter_factory(guidance_config, guide_generation=generation)
                generation = guidance_generation_settings(adapter, generation)
                port = InferencePort(adapter, limits=InferenceLimits(
                    max_input_chars=8192, max_output_chars=512, max_tools=1,
                    max_tool_requests=1, max_timeout_ms=400,
                ))
                return await ChooseWithModel(port, common.model, generation, 400)(request, passages)

            guidance = GuidanceService(
                guidance_store, words=guidance_settings.words,
                choose=choose if guidance_settings.mode == "model" else None,
            )

        return (runner_factory or RunnerFactory()).create(
            checked, repository_root=root, catalog=load_seed_catalog(root / "scenarios"), store=store,
            adapter_factory=adapter_factory, sources_for=sources_for, raw_for=raw_for,
            routing_facts_reader=routing, service_id=runtime.service_id, verify_artifacts=check_run_artifacts,
            check_recorded_attempt=check_recorded_attempt,
            # Each case gets new attempt IDs, an adapter, a source reader and a state session.
            parallel_case_limit=1 if inspection_only or uses_worker else MAX_CASE_WORKERS,
            guidance=guidance, close=resources.aclose,
        )
    # Return resources if setup fails or stops before an installation can close them.
    except BaseException as error:
        try:
            await resources.aclose()
        # Keep the setup error when a resource fails to close.
        except (Exception, CancelledError):  # noqa: BLE001
            error.add_note("Could not close all campaign resources.")
        raise
