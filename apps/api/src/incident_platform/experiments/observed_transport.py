"""Explicit public transport factors, separate from private runtime credentials.

These nested declarations freeze requested behavior; they do not attest applied
settings, select a provider by default or authorize an inference campaign.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from incident_platform.inference.gemini_generate_content import GeminiControls
from incident_platform.inference.modal_chat import (
    EndpointKind,
    ModalChatLimits,
    OutputTokenField,
    ReasoningEffort,
    TransportSecurity,
)
from incident_platform.inference.model import ModelName
from incident_platform.inference.openai_responses import ResponsesHTTPLimits
from incident_platform.output.full_model import FullRecord


class ObservedModalTransport(FullRecord):
    kind: Literal["modal_chat"]
    codec_version: Literal["modal-chat-stateless-r2"]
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


OPENAI_DEFAULTS_POLICY = "openai-defaults-r1"
OPENAI_MODEL_DEFAULTS_POLICY = "openai-model-defaults-r1"
OPENAI_REQUIRED_CLAIMS_POLICY = "openai-model-defaults-r2"
OPENAI_BOUNDED_TOOLS_POLICY = "bounded-source-tools-r1"
OPENAI_BOUNDED_TOOLS_REUSE_SOP_POLICY = "bounded-source-tools-reuse-sop-off-r2"
OPENAI_BOUNDED_TOOLS_POLICIES = frozenset({
    OPENAI_BOUNDED_TOOLS_POLICY, OPENAI_BOUNDED_TOOLS_REUSE_SOP_POLICY,
})
OPENAI_OWNED_SOP_CHOICE = "require-owned-sop-r1"
OPENAI_PAIRED_SOURCE_BUDGET = "sop-and-dt-r1"
OPENAI_SOURCE_EXPOSURE_POLICY = "available-dt-resources-r1"


OPENAI_VERIFIER_JSON_POLICY = "owned-verifier-json-object-r1"
OPENAI_FINAL_JSON_POLICY = "single-agent-exhausted-json-object-r1"


class ObservedResponsesTransport(FullRecord):
    kind: Literal["openai_responses"]
    endpoint_url: Literal["https://api.openai.com/v1/responses"]
    limits: ResponsesHTTPLimits
    settings_evidence_policy: Literal["openai-defaults-r1", "openai-model-defaults-r1", "openai-model-defaults-r2"] | None = None
    parallel_tool_calls: Literal[False] | None = None
    tool_choice_policy: Literal["bounded-source-tools-r1", "bounded-source-tools-reuse-sop-off-r2"] | None = None
    source_tool_exposure: Literal["available-dt-resources-r1"] | None = None
    source_budget_policy: Literal["sop-and-dt-r1"] | None = None
    final_json_policy: Literal["single-agent-exhausted-json-object-r1"] | None = None
    verifier_json_policy: Literal["owned-verifier-json-object-r1"] | None = None
    single_agent_sop_policy: Literal["require-owned-sop-r1"] | None = None

    @model_validator(mode="after")
    def _mandatory_sop_controls(self) -> Self:
        if self.final_json_policy is not None and self.tool_choice_policy not in OPENAI_BOUNDED_TOOLS_POLICIES:
            raise ValueError("terminal JSON mode requires bounded source tools")
        if self.single_agent_sop_policy is not None and (
            self.parallel_tool_calls is not False
            or self.tool_choice_policy not in OPENAI_BOUNDED_TOOLS_POLICIES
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


GEMINI_MATCHED_REQUEST_POLICY = "gemini-matched-request-r1"


class ObservedGeminiTransport(FullRecord):
    kind: Literal["gemini_generate_content"]
    settings_evidence_policy: Literal["gemini-matched-request-r1"]
    expected_resolved_model_id: ModelName | None = None
    limits: GeminiControls


ObservedTransportDeclaration = Annotated[
    ObservedModalTransport | ObservedResponsesTransport | ObservedGeminiTransport,
    Field(discriminator="kind"),
]
