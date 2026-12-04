"""Explicit public transport factors, separate from private runtime credentials.

These settings describe what to request. The runner checks what the provider applied
and checks run approval separately.
"""

from typing import Annotated, Final, Literal, Self, get_args

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from incident_platform.inference.gemini_generate_content import GeminiControls
from incident_platform.inference.modal_chat import (
    EndpointKind,
    ModalChatLimits,
    OutputTokenField,
    ReasoningEffort,
    TransportSecurity,
)
from incident_platform.inference.model import ModelName, PositiveInt
from incident_platform.inference.openai_responses import ResponsesHTTPLimits
from incident_platform.output.full_model import FullRecord


class ObservedModalTransport(FullRecord):
    kind: Literal["modal_chat"]

    endpoint_url: str
    allowed_endpoint_urls: tuple[str, ...]
    endpoint_kind: EndpointKind
    transport_security: TransportSecurity
    output_token_field: OutputTokenField
    allowed_resolved_model_ids: tuple[ModelName, ...]
    enable_thinking: bool | None
    reasoning_effort: ReasoningEffort | None
    limits: ModalChatLimits

    @model_validator(mode="after")
    def _selection(self) -> Self:
        if self.endpoint_url not in self.allowed_endpoint_urls:
            raise ValueError("transport endpoint must be explicitly allowlisted")
        if not self.allowed_resolved_model_ids or len(set(self.allowed_resolved_model_ids)) != len(
            self.allowed_resolved_model_ids
        ):
            raise ValueError("resolved model aliases must be explicit and distinct")
        if len(set(self.allowed_endpoint_urls)) != len(self.allowed_endpoint_urls):
            raise ValueError("endpoint allowlist cannot repeat")
        # Full URL/security validation remains in the actual installed adapter.
        return self


OPENAI_DEFAULTS_POLICY = "allow-standard-sampling-defaults"
OPENAI_MODEL_DEFAULTS_POLICY = "allow-model-sampling-defaults"
OPENAI_REQUIRED_CLAIMS_POLICY = "check-required-claims"
OPENAI_SOURCE_CALL_LIMIT_POLICY = "limit-source-tool-calls"
OPENAI_SOURCE_LIMITS_WITH_SOP_REUSE = "source-limits-with-sop-reuse"
OPENAI_SOURCE_LIMIT_POLICIES = frozenset({
    OPENAI_SOURCE_CALL_LIMIT_POLICY, OPENAI_SOURCE_LIMITS_WITH_SOP_REUSE,
})
RESPONSES_REQUIRED_SOP_POLICY = "require-sop-result"
OPENAI_PAIRED_SOURCE_BUDGET = "sop-and-digital-twin"
OPENAI_SOURCE_EXPOSURE_POLICY = "available-digital-twin-sources"


OPENAI_VERIFIER_JSON_POLICY = "verifier-json-without-tools"
OPENAI_FINAL_JSON_POLICY = "final-json-after-source-tools"


class ObservedResponsesTransport(FullRecord):
    kind: Literal["openai_responses"]
    endpoint_url: Literal["https://api.openai.com/v1/responses"]
    limits: ResponsesHTTPLimits
    settings_evidence_policy: Literal["allow-standard-sampling-defaults", "allow-model-sampling-defaults", "check-required-claims"] | None = None
    parallel_tool_calls: Literal[False] | None = None
    tool_choice_policy: Literal["limit-source-tool-calls", "source-limits-with-sop-reuse"] | None = None
    source_tool_exposure: Literal["available-digital-twin-sources"] | None = None
    source_budget_policy: Literal["sop-and-digital-twin"] | None = None
    final_json_policy: Literal["final-json-after-source-tools"] | None = None
    verifier_json_policy: Literal["verifier-json-without-tools"] | None = None
    single_agent_sop_policy: Literal["require-sop-result"] | None = None

    @model_validator(mode="after")
    def _mandatory_sop_controls(self) -> Self:
        if self.final_json_policy is not None and self.tool_choice_policy not in OPENAI_SOURCE_LIMIT_POLICIES:
            raise ValueError("To return JSON, set limits on source tool calls.")
        if self.single_agent_sop_policy is not None and (
            self.parallel_tool_calls is not False
            or self.tool_choice_policy not in OPENAI_SOURCE_LIMIT_POLICIES
            or self.source_tool_exposure != OPENAI_SOURCE_EXPOSURE_POLICY
            or self.source_budget_policy != OPENAI_PAIRED_SOURCE_BUDGET
        ):
            raise ValueError("mandatory SOP requires the paired serial source budget")
        return self

    @model_serializer(mode="wrap")
    def _dump_without_unused_options(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.settings_evidence_policy is None:
            data.pop("settings_evidence_policy", None)
        if self.parallel_tool_calls is None:
            data.pop("parallel_tool_calls", None)
        if self.tool_choice_policy is None:
            data.pop("tool_choice_policy", None)
        if self.source_tool_exposure is None:
            data.pop("source_tool_exposure", None)
        if self.source_budget_policy is None:
            data.pop("source_budget_policy", None)
        if self.single_agent_sop_policy is None:
            data.pop("single_agent_sop_policy", None)
        if self.final_json_policy is None:
            data.pop("final_json_policy", None)
        if self.verifier_json_policy is None:
            data.pop("verifier_json_policy", None)
        return data


MATCH_REQUESTED_SETTINGS_POLICY = "check_requested_settings"


class ObservedGeminiTransport(FullRecord):
    kind: Literal["gemini_generate_content"]
    settings_evidence_policy: Literal["check_requested_settings"]
    expected_resolved_model_id: ModelName | None = None
    limits: GeminiControls


class ObservedWorkerLimits(FullRecord):
    max_request_bytes: PositiveInt
    max_response_bytes: PositiveInt


WorkerTransportKind = Literal["installed_model_worker"]
INSTALLED_MODEL_WORKER: Final = get_args(WorkerTransportKind)[0]


class ObservedWorkerTransport(FullRecord):
    kind: WorkerTransportKind
    limits: ObservedWorkerLimits
    max_model_calls: PositiveInt


ObservedTransportDeclaration = Annotated[
    ObservedModalTransport | ObservedResponsesTransport | ObservedGeminiTransport | ObservedWorkerTransport,
    Field(discriminator="kind"),
]
