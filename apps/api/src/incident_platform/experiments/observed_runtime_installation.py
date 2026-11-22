"""Concrete local installation for the observed DEV30 operator runner.

Public requested factors live in the independently frozen plans. This private
installation selects existing credentials by environment-variable name, original
canonical storage and source owners. It neither provisions services nor certifies
that a provider applied requested settings. Inspection never selects or uses a provider key.
"""

import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

from incident_platform.agents.router import StateV1RoutingDeriver
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import RawSelectionKey
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_environment import (
    RuntimeEnvironment,
)
from incident_platform.experiments.dev30_environment import (
    process_value as _private_environment,
)
from incident_platform.experiments.b4_sandbox_routing import (
    B4SandboxFixture, B4SandboxRoutingDeriver, require_b4_sandbox_config,
)
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.experiments.dev30_source_checkpoint import OwnedDev30SourceCheckpoint
from incident_platform.experiments.dev30_source_installation import (
    Dev30RunBinding,
    Dev30SourceInstallation,
)
from incident_platform.experiments.observed_native_archive import (
    InspectedObservedArchive,
    ObservedNativeAttempt,
)
from incident_platform.experiments.observed_native_records import (
    ObservedNativeConfig,
    ObservedNativePlan,
    exact,
)
from incident_platform.experiments.observed_raw_store import OwnedRawEvidenceStore
from incident_platform.experiments.b4_deferred_sop import enabled as b4_deferred_sop_enabled
from incident_platform.experiments.observed_requests import (
    required_owned_sop_tools,
    reserved_b4_a3_sop_tools,
    source_tool_round_limit,
    source_tools_exhausted,
)
from incident_platform.experiments.observed_runtime_types import (
    ObservedAttemptEnvironment,
    ObservedAttemptIds,
    ObservedCampaignInstallation,
    RawIngestionOwner,
)
from incident_platform.experiments.observed_transport import (
    OPENAI_BOUNDED_TOOLS_POLICIES,
    OPENAI_BOUNDED_TOOLS_REUSE_SOP_POLICY,
    OPENAI_FINAL_JSON_POLICY,
    OPENAI_VERIFIER_JSON_POLICY,
    OPENAI_OWNED_SOP_CHOICE,
    OPENAI_SOURCE_EXPOSURE_POLICY,
    ObservedGeminiTransport,
    ObservedModalTransport,
    ObservedResponsesTransport,
)
from incident_platform.experiments.records import Sha256Hex, path_safe_id
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_model import (
    SOURCE_TOOL_DECLARATIONS_V2,
    source_tool_definition_v2,
)
from incident_platform.inference.gemini_generate_content import GeminiGenerateContentAdapter
from incident_platform.inference.modal_chat import ModalChatAdapter
from incident_platform.inference.model import PositiveInt, RunContext
from incident_platform.inference.openai_responses import OpenAIResponsesAdapter
from incident_platform.inference.port import InferenceAdapter
from incident_platform.ingestion.service import EvidenceIngestionService
from incident_platform.output.full_model import FullRecord
from incident_platform.output.observed_verifier import is_observed_verifier_request
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.tools.executor import ToolRegistry

EnvironmentName = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]*$")]


class ObservedBatchAllocation(FullRecord):
    plan_sha256: Sha256Hex
    max_attempts: PositiveInt
    max_model_calls: PositiveInt
    max_reserved_output_tokens: PositiveInt


class ObservedRuntimeConfig(FullRecord):
    schema_id: Literal["observed_runtime_installation"]
    schema_version: Literal["1.0.0"]
    owner_id: StableId
    database_url_env: EnvironmentName
    provider_key_env: EnvironmentName
    allocations: tuple[ObservedBatchAllocation, ...]
    max_total_attempts: PositiveInt
    max_total_model_calls: PositiveInt
    max_total_reserved_output_tokens: PositiveInt

    @model_validator(mode="after")
    def _allocations(self) -> Self:
        if self.database_url_env == self.provider_key_env:
            raise ValueError("database and provider credentials require distinct environment selections")
        if not self.allocations or len({item.plan_sha256 for item in self.allocations}) != len(self.allocations):
            raise ValueError("runtime allocations require distinct immutable plan hashes")
        for field, bound in (("max_attempts", self.max_total_attempts),
                             ("max_model_calls", self.max_total_model_calls),
                             ("max_reserved_output_tokens", self.max_total_reserved_output_tokens)):
            if sum(getattr(item, field) for item in self.allocations) > bound:
                raise ValueError("batch reservations exceed the explicit whole-campaign bound")
        return self


class ReviewedOriginalAttempt(FullRecord):
    run_id: StableId
    config_id: StableId
    record_sha256: Sha256Hex


class ObservedB4Admission(FullRecord):
    """An operator's explicit decision, not a generated readiness flag.

    The operator supplies a retained failure-analysis document after inspecting
    original B1–B3 results. This binds that decision to the exact planned B4
    configurations and original attempts; it does not invent a routing policy.
    """

    schema_id: Literal["observed_b4_stage_admission"]
    schema_version: Literal["1.0.0"]
    plan_sha256: Sha256Hex
    reviewer_id: StableId
    failure_analysis_path: str
    failure_analysis_sha256: Sha256Hex
    prerequisite_attempts: tuple[ReviewedOriginalAttempt, ...]
    b4_config_hashes: dict[StableId, Sha256Hex]


def _allocation(plan: ObservedNativePlan, runtime: ObservedRuntimeConfig) -> None:
    digest = sha256(exact(plan)).hexdigest()
    selected = next((item for item in runtime.allocations if item.plan_sha256 == digest), None)
    if selected is None:
        raise ValueError("runtime has no explicit reservation for this exact frozen plan")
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
    if (attempts > selected.max_attempts or calls > selected.max_model_calls
            or tokens > selected.max_reserved_output_tokens):
        raise ValueError("complete frozen plan and retries exceed the allocated runtime reservation")


async def _schema_only(context: RunContext, arguments: BaseModel) -> object:
    raise RuntimeError("transport schema registry cannot execute source observations")


def transport_registry(config: ObservedNativeConfig) -> ToolRegistry:
    registry = ToolRegistry(source_tool_definition_v2(tool.name, _schema_only)
                            for tool in SOURCE_TOOL_DECLARATIONS_V2)
    for frozen in config.common_factors.resources.tools:
        definition = registry.resolve(frozen.declaration)
        if definition is None or frozen != FrozenTool(
            declaration=definition.declaration, input_contract=definition.input_contract,
            output_contract=definition.output_contract, effects=definition.effects,
        ):
            raise ValueError("frozen observed transport tool differs from the installed source2 schema")
    return registry


def openai_hidden_source_tools(config: ObservedNativeConfig) -> frozenset[str]:
    """Derive wire exposure from the same frozen resources used by the source owner."""
    common = config.common_factors
    transport = common.transport
    if (
        isinstance(transport, ObservedResponsesTransport)
        and transport.source_tool_exposure == OPENAI_SOURCE_EXPOSURE_POLICY
        and not common.resources.source_profile.digital_twin
    ):
        return frozenset({"source.dt.retrieve"})
    return frozenset()


async def install_observed_campaign(
    *, plan: ObservedNativePlan, repository_root: Path, authority_directory: Path,
    bundle_directory: Path, runtime_config: Path, b4_admission: Path | None = None,
    inspection_only: bool = False,
    openai_http_progress: Callable[[int | None], None] | None = None,
    b4_sandbox_fixture: B4SandboxFixture | None = None,
) -> ObservedCampaignInstallation:
    checked = ObservedNativePlan.model_validate(plan)
    if b4_sandbox_fixture is not None:
        if inspection_only or b4_admission is not None or not checked.configs[0].suite_id.startswith(
            "dev30-b4-diagnostic-plan-r1-"
        ):
            raise ValueError("sandbox routing only supports fresh standalone B4 diagnostics")
        for config in checked.configs:
            if config.configuration == "B4":
                require_b4_sandbox_config(config, b4_sandbox_fixture)
    runtime = ObservedRuntimeConfig.model_validate(strict_json_loads(runtime_config.read_bytes()))
    _allocation(checked, runtime)
    root = repository_root.resolve(strict=True)
    authority, bundles = authority_directory.absolute(), bundle_directory.absolute()
    if authority.resolve() == bundles.resolve() or authority.resolve() in bundles.resolve().parents or bundles.resolve() in authority.resolve().parents:
        raise ValueError("private runtime authority and export bundles must be separate")
    if any(parent.is_symlink() for directory in (authority, bundles) for parent in (directory, *directory.parents)):
        raise ValueError("runtime authority and export paths cannot contain symbolic links")
    cases = {case.case_id: case for case in load_dev30_catalog(root)}
    for config in checked.configs:
        selected = cases.get(config.scenario.scenario_instance_id)
        if selected is None or (selected.scenario_id, selected.scenario_version) != (
            config.scenario.scenario_id, config.scenario.scenario_version,
        ):
            raise ValueError("observed plan is outside the original DEV30 catalog")
        transport_registry(config)
    # Store creation does not connect or migrate. All later State operations use
    # this real installation. Keep the URL entirely outside plans and arguments.
    private = RuntimeEnvironment(root, runtime.database_url_env, runtime.provider_key_env,
                                 checked.configs[0].common_factors.transport.kind,
                                 process_read=_private_environment)
    store = PostgresStore.from_url(private.database().get_secret_value())

    def adapter_factory(config: ObservedNativeConfig) -> InferenceAdapter:
        if inspection_only:
            raise RuntimeError("read-only inspection cannot construct an inference adapter")
        if config not in checked.configs:
            raise ValueError("inference configuration is outside the independently installed plan")
        transport = config.common_factors.transport
        key = replace(private, transport=transport.kind).provider()
        registry = transport_registry(config)
        if isinstance(transport, ObservedModalTransport):
            return ModalChatAdapter(
                endpoint_url=transport.endpoint_url, allowed_endpoint_urls=transport.allowed_endpoint_urls,
                api_key=key, model=config.common_factors.model, output_token_field=transport.output_token_field,
                allowed_resolved_model_ids=transport.allowed_resolved_model_ids, registry=registry,
                catalog=tuple(tool.declaration for tool in config.common_factors.resources.tools),
                limits=transport.limits, enable_thinking=transport.enable_thinking,
                reasoning_effort=transport.reasoning_effort, endpoint_kind=transport.endpoint_kind,
                transport_security=transport.transport_security,
            )
        if isinstance(transport, ObservedGeminiTransport):
            return GeminiGenerateContentAdapter(
                api_key=key, registry=registry, controls=transport.limits,
                model_id=config.common_factors.model.model_id,
                frozen_settings=config.common_factors.resources.settings,
                expected_resolved_model_id=(
                    transport.expected_resolved_model_id or config.common_factors.model.model_id
                ),
            )
        return OpenAIResponsesAdapter(
            api_key=key, registry=registry, http_limits=transport.limits,
            http_progress=openai_http_progress,
            parallel_tool_calls=transport.parallel_tool_calls,
            hidden_tool_names=openai_hidden_source_tools(config),
            no_tools_json_object=(is_observed_verifier_request
                                  if transport.verifier_json_policy == OPENAI_VERIFIER_JSON_POLICY else None),
            terminal_json_object=(transport.final_json_policy == OPENAI_FINAL_JSON_POLICY
                                  and config.configuration in ("B1", "B2")),
            source_tools_exhausted=(
                partial(source_tools_exhausted, max_tool_rounds=source_tool_round_limit(config),
                        max_tool_attempts=config.source_tool_attempt_limit,
                        reuse_sop_without_dt=(
                            transport.tool_choice_policy == OPENAI_BOUNDED_TOOLS_REUSE_SOP_POLICY
                            and config.configuration in ("B1", "B2") and config.dt_condition == "off"
                            and not config.common_factors.resources.source_profile.digital_twin
                        ))
                if transport.tool_choice_policy in OPENAI_BOUNDED_TOOLS_POLICIES else None
            ),
            required_source_tools=(
                partial(required_owned_sop_tools, max_tool_attempts=config.source_tool_attempt_limit)
                if (transport.single_agent_sop_policy == OPENAI_OWNED_SOP_CHOICE
                    and config.configuration in ("B1", "B2"))
                else partial(reserved_b4_a3_sop_tools, max_tool_rounds=source_tool_round_limit(config),
                             max_tool_attempts=config.source_tool_attempt_limit)
                if (config.configuration == "B4" and config.dt_condition == "on"
                    and b4_deferred_sop_enabled(config.suite_id)
                    and transport.tool_choice_policy == OPENAI_BOUNDED_TOOLS_POLICY)
                else None
            ),
        )

    def source_checkpoint(config: ObservedNativeConfig, ids: ObservedAttemptIds, *, reopen_only: bool = False) -> OwnedDev30SourceCheckpoint:
        if config not in checked.configs or ids.config_id != config.config_id:
            raise ValueError("source checkpoint configuration differs from the installed plan")
        binding = bind_dev30_sources(root, config.scenario.scenario_instance_id, config.dt_condition)
        context = RunContext(run_id=ids.run_id, incident_id=ids.incident_id,
                             trace_id=ids.ingestion_trace_id, state_version=None, role=None)
        return OwnedDev30SourceCheckpoint(
            authority_directory=authority / "sources" / path_safe_id(ids.run_id),
            artifact_directory=bundles / "source-observations" / path_safe_id(ids.run_id),
            binding=binding, ingestion_context=context, create=not (inspection_only or reopen_only),
        )

    def sources_for(config: ObservedNativeConfig, ids: ObservedAttemptIds, *, reopen_only: bool = False) -> Dev30SourceInstallation:
        if config not in checked.configs or ids.config_id != config.config_id:
            raise ValueError("source owner configuration differs from the installed plan")
        return Dev30SourceInstallation(root, (Dev30RunBinding(
            ids.run_id, ids.incident_id, ids.ingestion_trace_id,
            config.scenario.scenario_instance_id, config.dt_condition,
        ),), checkpoints={ids.run_id: source_checkpoint(config, ids, reopen_only=reopen_only)})

    def raw_for(context: RunContext, *, reopen_only: bool = False) -> RawIngestionOwner:
        if context.state_version is not None:
            raise ValueError("raw canonical owner cannot be installed on a State basis")
        key = RawSelectionKey(run_id=context.run_id, incident_id=context.incident_id,
                              selection_id="original-canonical-ingestion", selection_policy_id="all-accepted-evidence",
                              selection_policy_version="1.0.0")
        canonical = OwnedRawEvidenceStore(authority / "raw-evidence" / path_safe_id(context.run_id), key,
                                          create=not (inspection_only or reopen_only))
        return RawIngestionOwner(EvidenceIngestionService(canonical), canonical, key)

    async def verify_live_artifacts(config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
        from incident_platform.experiments.observed_owned_verification import (
            verify_owned_observed_artifacts,
        )
        await verify_owned_observed_artifacts(
            store=store, config=config, attempt=attempt,
            sources_for=lambda selected, ids: sources_for(selected, ids, reopen_only=True),
            raw_for=lambda context: raw_for(context, reopen_only=True),
            source_checkpoint=lambda selected, ids: source_checkpoint(selected, ids, reopen_only=True),
            authority_directory=authority,
            owner_id=runtime.owner_id,
        )

    async def verify_owned_artifacts(config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
        from incident_platform.experiments.observed_campaign_checkpoint import (
            verify_private_observed_origin,
        )
        await verify_private_observed_origin(authority, checked, config, attempt)
        await verify_live_artifacts(config, attempt)

    async def admit_b4(config: ObservedNativeConfig, checkpoint: InspectedObservedArchive) -> None:
        if inspection_only or b4_admission is None:
            raise ValueError("B4 requires the operator's exact reviewed B1–B3 stage admission")
        decision = ObservedB4Admission.model_validate(strict_json_loads(b4_admission.read_bytes()))
        if decision.plan_sha256 != sha256(exact(checked)).hexdigest() or checkpoint.manifest.plan != checked:
            raise ValueError("B4 admission differs from the independently frozen batch")
        if checkpoint.manifest.in_flight is not None:
            raise ValueError("B4 cannot start while an original operation remains pending")
        required = {item.config_id for item in checked.configs if item.configuration != "B4"}
        originals = tuple(item for item in checkpoint.attempts if item.record.configuration != "B4")
        if {item.record.config_id for item in originals} != required:
            raise ValueError("B4 prerequisite B1–B3 matrix is incomplete")
        if any(item.record.execution_status == "unresolved" or item.record.state_commit_status == "unresolved"
               for item in originals):
            raise ValueError("B4 prerequisite contains an unresolved original operation")
        observed = tuple(ReviewedOriginalAttempt(run_id=item.record.run_id, config_id=item.record.config_id,
                                                record_sha256=sha256(exact(item.record)).hexdigest()) for item in originals)
        if decision.prerequisite_attempts != observed:
            raise ValueError("B4 failure analysis is not bound to every original prerequisite attempt")
        analysis = Path(decision.failure_analysis_path)
        if not analysis.is_absolute():
            analysis = b4_admission.parent / analysis
        if sha256(analysis.read_bytes()).hexdigest() != decision.failure_analysis_sha256:
            raise ValueError("retained B1–B3 failure analysis differs from the reviewed original")
        expected = {item.config_id: item.config_hash.value for item in checked.configs if item.configuration == "B4"}
        if decision.b4_config_hashes != expected or config.config_id not in expected:
            raise ValueError("B4 admission does not select the exact unchanged routing configurations")

    environment = ObservedAttemptEnvironment(
        repository_root=root, catalog=load_seed_catalog(root / "scenarios"), store=store,
        adapter_factory=adapter_factory, sources_for=sources_for, raw_for=raw_for,
        routing_deriver=(B4SandboxRoutingDeriver(suite_id=checked.configs[0].suite_id) if b4_sandbox_fixture is not None else StateV1RoutingDeriver()),
        owner_id=runtime.owner_id,
        new_id=lambda: "observed-" + uuid.uuid4().hex,
        clock=lambda: datetime.now(UTC), monotonic=time.monotonic,
    )
    return ObservedCampaignInstallation(checked, environment, verify_owned_artifacts, admit_b4, store.close,
        verify_live_artifacts=verify_live_artifacts if not inspection_only else None)
