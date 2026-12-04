"""Record model calls, tool calls and the output review."""

from collections.abc import Mapping
from typing import Final, Literal, Self, get_args

from pydantic import JsonValue, StrictBool, field_validator, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.storage.run_records import SingleAgentWithTools
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import _json_arrays
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.output.semantic_payload import PayloadAdaptation, PayloadScope
from incident_platform.output.tool_run_acceptance import CommonAcceptanceRecord
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED
from incident_platform.tools.source_updates import SourceToolUpdate
from incident_platform.tracing.model import InputRef


class ObservedToolExecution(FullRecord):
    action_id: StableId
    status: Literal["succeeded", "rejected", "error", "timeout", "cancelled"]
    result_ref: InputRef | None
    error_code: StableId | None
    handler_invoked: StrictBool

    @model_validator(mode="after")
    def _result(self) -> Self:
        if (self.status == TOOL_CALL_SUCCEEDED) != (self.result_ref is not None):
            raise ValueError("tool output reference requires an actual successful result")
        if self.result_ref is not None and (
            self.result_ref.representation != "tool_result" or not self.handler_invoked
            or self.error_code is not None
        ):
            raise ValueError("successful tool metadata differs from its actual output")
        if self.status != TOOL_CALL_SUCCEEDED and self.error_code is None:
            raise ValueError("unsuccessful tool execution requires its observed error code")
        return self


ToolRunDetailsKind = Literal["tool_run_details"]
TOOL_RUN_DETAILS: Final = get_args(ToolRunDetailsKind)[0]


class CommonExecutionRecord(FullRecord):
    schema_id: ToolRunDetailsKind
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    run_method: SingleAgentWithTools
    scenario_run: dict[str, JsonValue]
    requests: tuple[InferenceRequest, ...]
    calls: tuple[InferenceResult, ...]
    request_contexts: tuple[CommonOutputContext, ...]
    payload_scopes: tuple[PayloadScope, ...]
    payload_adaptation: PayloadAdaptation | None
    tools: tuple[ObservedToolExecution, ...]
    tool_updates: tuple[SourceToolUpdate, ...]
    acceptance: CommonAcceptanceRecord | None

    @property
    def reasoning_input(self) -> InferenceRequest | None:
        """Shared scenario-prefix checker: inference exists iff an actual request exists."""
        return self.requests[0] if self.requests else None

    @field_validator("scenario_run", mode="before")
    @classmethod
    def _arrays(cls, value: object) -> object:
        return _json_arrays(value)

    @model_validator(mode="after")
    def _scope(self) -> Self:
        expected = self.run_id, self.trace_id, self.incident_id
        observations: tuple[InferenceRequest | InferenceResult, ...] = (*self.requests, *self.calls)
        for value in observations:
            call_context = value.context
            if (call_context.run_id, call_context.trace_id, call_context.incident_id) != expected:
                raise ValueError("observed call belongs to another attempt")
        request_ids = [r.call_id for r in self.requests]
        call_ids = [r.call_id for r in self.calls]
        if len(set(request_ids)) != len(request_ids) or len(set(call_ids)) != len(call_ids):
            raise ValueError("call observation identity cannot repeat")
        if call_ids != request_ids[:len(call_ids)]:
            raise ValueError("call observations must be the actual ordered request prefix")
        if len(self.request_contexts) != len(self.requests):
            raise ValueError("each original request requires its original source context")
        if len(self.payload_scopes) != len(self.requests):
            raise ValueError("each original request requires its immutable payload mapping scope")
        for context, scope in zip(self.request_contexts, self.payload_scopes, strict=True):
            if context.model_dump_json() != scope.context.model_dump_json():
                raise ValueError("payload scope differs from original request context")
        if self.payload_adaptation is not None:
            mapping = self.payload_adaptation
            if not self.calls or self.calls[-1].tool_requests or not self.payload_scopes:
                raise ValueError("payload mapping requires an actual final model response")
            if (mapping.raw_payload != self.calls[-1].completion_text
                or mapping.scope.model_dump_json() != self.payload_scopes[-1].model_dump_json()):
                raise ValueError("payload mapping differs from actual final call and pre-call scope")
        for context in self.request_contexts:
            if (context.run_id, context.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("original source context belongs to another attempt")
        if len({t.action_id for t in self.tools}) != len(self.tools):
            raise ValueError("tool observation identity cannot repeat")
        if len({u.action_id for u in self.tool_updates}) != len(self.tool_updates):
            raise ValueError("compound tool continuation cannot repeat")
        for update in self.tool_updates:
            observed = next((t for t in self.tools if t.action_id == update.action_id), None)
            if observed is None or observed.status != TOOL_CALL_SUCCEEDED or not observed.handler_invoked:
                raise ValueError("compound continuation needs an actual successful tool observation")
        if self.acceptance is not None:
            if self.payload_adaptation is None or self.payload_adaptation.output is None:
                raise ValueError("acceptance requires exact saved semantic payload mapping")
            if (self.acceptance.run_id, self.acceptance.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("acceptance observation belongs to another attempt")
            if not self.calls or self.calls[-1].completion_text is None or self.calls[-1].tool_requests:
                raise ValueError("acceptance requires an actual final completion, including empty text")
        return self


def parse_common_execution_record(value: object) -> CommonExecutionRecord:
    document = copy_source_values(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected execution observation object")
    return CommonExecutionRecord.model_validate(document)


def load_common_execution_record(raw: str | bytes) -> CommonExecutionRecord:
    return parse_common_execution_record(strict_json_loads(raw))
