"""Build an inference adapter for the selected comparison transport."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial, singledispatch
from pathlib import Path

from pydantic import SecretStr

from incident_platform.contracts.baselines import B1, B2, B4
from incident_platform.contracts.source_operations import DIGITAL_TWIN_SOURCE_TOOL
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import ObservedNativeConfig
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_FINAL_JSON_POLICY,
    OPENAI_SOURCE_CALL_LIMIT_POLICY,
    OPENAI_SOURCE_EXPOSURE_POLICY,
    OPENAI_SOURCE_LIMIT_POLICIES,
    OPENAI_SOURCE_LIMITS_WITH_SOP_REUSE,
    OPENAI_VERIFIER_JSON_POLICY,
    RESPONSES_REQUIRED_SOP_POLICY,
    ObservedGeminiTransport,
    ObservedModalTransport,
    ObservedResponsesTransport,
    ObservedWorkerTransport,
)
from incident_platform.experiments.runs.b4_wait_for_context import (
    enabled as b4_deferred_sop_enabled,
)
from incident_platform.experiments.runs.call_limits import (
    BudgetedInferenceAdapter,
    SharedDispatchBudget,
)
from incident_platform.experiments.runs.model_requests import (
    required_sop_tools,
    reserved_b4_a3_sop_tools,
    source_tool_round_limit,
    source_tools_exhausted,
)
from incident_platform.inference.comparison_worker import ComparisonWorkerAdapter
from incident_platform.inference.gemini_generate_content import GeminiGenerateContentAdapter
from incident_platform.inference.modal_chat import ModalChatAdapter
from incident_platform.inference.model import GenerationSettings, InferenceRequest
from incident_platform.inference.openai_responses import OpenAIResponsesAdapter
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.check_source_claims import is_observed_verifier_request
from incident_platform.tools.executor import ToolRegistry

type ModelHttpProgress = Callable[[str, int | None], None]


@dataclass(frozen=True, slots=True)
class ModelWorkerInstall:
    python: Path
    model_files: Path
    budget: SharedDispatchBudget


@dataclass(frozen=True, slots=True)
class ModelAdapterInputs:
    config: ObservedNativeConfig
    key: SecretStr | None
    tools: ToolRegistry
    http_progress: ModelHttpProgress | None = None
    guide_generation: GenerationSettings | None = None
    worker: ModelWorkerInstall | None = None


def make_model_adapter(inputs: ModelAdapterInputs) -> InferenceAdapter:
    """Select an adapter using the checked transport settings."""
    return _build_for_transport(inputs.config.common_factors.transport, inputs)


def _show_status_for(
    kind: str, inputs: ModelAdapterInputs,
) -> Callable[[int | None], None] | None:
    if inputs.http_progress is None or inputs.guide_generation is not None:
        return None
    return partial(inputs.http_progress, kind)


@singledispatch
def _build_for_transport(transport: object, inputs: ModelAdapterInputs) -> InferenceAdapter:
    raise ValueError("The selected model transport is unsupported.")


def _provider_key(inputs: ModelAdapterInputs) -> SecretStr:
    if inputs.key is None:
        raise ValueError("Supply the key for the selected model service.")
    return inputs.key


@_build_for_transport.register
def _make_worker_adapter(
    transport: ObservedWorkerTransport, inputs: ModelAdapterInputs,
) -> InferenceAdapter:
    if inputs.worker is None:
        raise ValueError("Supply the Python executable and model files for the worker.")
    adapter = ComparisonWorkerAdapter(
        python=inputs.worker.python, model_files=inputs.worker.model_files, registry=inputs.tools,
        declarations=tuple(tool.declaration for tool in inputs.config.common_factors.resources.tools),
    )
    if adapter.settings_id != inputs.config.common_factors.resources.settings.settings_id:
        raise ValueError("The installed worker does not match the reviewed model settings.")
    return BudgetedInferenceAdapter(adapter, inputs.worker.budget)


@_build_for_transport.register
def _make_chat_adapter(
    transport: ObservedModalTransport, inputs: ModelAdapterInputs,
) -> InferenceAdapter:
    common = inputs.config.common_factors
    return ModalChatAdapter(
        endpoint_url=transport.endpoint_url,
        allowed_endpoint_urls=transport.allowed_endpoint_urls,
        api_key=_provider_key(inputs),
        model=common.model,
        output_token_field=transport.output_token_field,
        allowed_resolved_model_ids=transport.allowed_resolved_model_ids,
        registry=inputs.tools,
        catalog=tuple(tool.declaration for tool in common.resources.tools),
        limits=transport.limits,
        enable_thinking=transport.enable_thinking,
        reasoning_effort=transport.reasoning_effort,
        endpoint_kind=transport.endpoint_kind,
        transport_security=transport.transport_security,
        http_progress=_show_status_for(transport.kind, inputs),
    )


@_build_for_transport.register
def _make_generate_content_adapter(
    transport: ObservedGeminiTransport, inputs: ModelAdapterInputs,
) -> InferenceAdapter:
    common = inputs.config.common_factors
    return GeminiGenerateContentAdapter(
        api_key=_provider_key(inputs),
        registry=inputs.tools,
        controls=transport.limits,
        model_id=common.model.model_id,
        expected_settings=inputs.guide_generation or common.resources.settings,
        expected_resolved_model_id=transport.expected_resolved_model_id or common.model.model_id,
        http_progress=_show_status_for(transport.kind, inputs),
    )


def hidden_source_tools(config: ObservedNativeConfig) -> frozenset[str]:
    """Use the approved source tools to build the model request."""
    common = config.common_factors
    transport = common.transport
    if (
        isinstance(transport, ObservedResponsesTransport)
        and transport.source_tool_exposure == OPENAI_SOURCE_EXPOSURE_POLICY
        and not common.resources.source_profile.digital_twin
    ):
        return frozenset({DIGITAL_TWIN_SOURCE_TOOL})
    return frozenset()


def _is_guidance_request(request: InferenceRequest) -> bool:
    return request.context.role == "guidance"


@_build_for_transport.register
def _make_responses_adapter(
    transport: ObservedResponsesTransport, inputs: ModelAdapterInputs,
) -> InferenceAdapter:
    config = inputs.config
    return OpenAIResponsesAdapter(
        api_key=_provider_key(inputs), registry=inputs.tools, http_limits=transport.limits,
        http_progress=_show_status_for(transport.kind, inputs),
        parallel_tool_calls=transport.parallel_tool_calls,
        hidden_tool_names=hidden_source_tools(config),
        no_tools_json_object=(
            _is_guidance_request if inputs.guide_generation is not None
            else is_observed_verifier_request
            if transport.verifier_json_policy == OPENAI_VERIFIER_JSON_POLICY else None
        ),
        request_json_when_tools_stop=(
            transport.final_json_policy == OPENAI_FINAL_JSON_POLICY
            and config.configuration in (B1, B2)
        ),
        source_tools_exhausted=(
            partial(source_tools_exhausted, max_tool_rounds=source_tool_round_limit(config),
                    max_tool_attempts=config.source_tool_attempt_limit,
                    reuse_sop_without_dt=(
                        transport.tool_choice_policy == OPENAI_SOURCE_LIMITS_WITH_SOP_REUSE
                        and config.configuration in (B1, B2) and config.dt_condition == DIGITAL_TWIN_OFF
                        and not config.common_factors.resources.source_profile.digital_twin
                    ))
            if transport.tool_choice_policy in OPENAI_SOURCE_LIMIT_POLICIES else None
        ),
        required_source_tools=(
            partial(required_sop_tools, max_tool_attempts=config.source_tool_attempt_limit)
            if (transport.single_agent_sop_policy == RESPONSES_REQUIRED_SOP_POLICY
                and config.configuration in (B1, B2))
            else partial(reserved_b4_a3_sop_tools, max_tool_rounds=source_tool_round_limit(config),
                         max_tool_attempts=config.source_tool_attempt_limit)
            if (config.configuration == B4 and config.dt_condition == DIGITAL_TWIN_ON
                and b4_deferred_sop_enabled(config.suite_id)
                and transport.tool_choice_policy == OPENAI_SOURCE_CALL_LIMIT_POLICY)
            else None
        ),
    )


def guidance_generation_settings(
    adapter: InferenceAdapter, settings: GenerationSettings,
) -> GenerationSettings:
    # The Modal settings ID includes the exact request options and tool list.
    if isinstance(adapter, ModalChatAdapter):
        return settings.model_copy(update={"settings_id": adapter.settings_id(settings, ())})
    return settings
