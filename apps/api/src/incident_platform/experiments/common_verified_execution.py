"""Original multi-call lineage including a separately bound neutral-verifier tail."""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, JsonValue, RootModel, field_validator, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.benchmark_config import exact
from incident_platform.experiments.common_acceptance_record import CommonAcceptanceRecord
from incident_platform.experiments.common_execution_record import ObservedToolExecution
from incident_platform.experiments.owned_common_calls import PendingCallCapture
from incident_platform.experiments.semantic_payload import PayloadAdaptation, PayloadScope
from incident_platform.experiments.source_tool_update import SourceToolUpdate
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.output.common_model import CommonAction, CommonClaim, CommonStructuredOutput
from incident_platform.output.common_validator import CommonVerificationClaim
from incident_platform.output.full_model import FullRecord
from incident_platform.output.neutral_verifier import (
    VERIFIER_PROMPT,
    NeutralVerifierInput,
    NeutralVerifierResponse,
    verifier_system_message,
)
from incident_platform.output.policy import _json_arrays
from incident_platform.output.verifier import judgment_scope_violations
from incident_platform.persistence.five_role_records import FiveRoleCallReserved
from incident_platform.persistence.neutral_role_records import (
    NeutralAcceptanceObserved,
    NeutralRoleEvent,
    NeutralRoleExecution,
)
from incident_platform.persistence.role_tool_history import replay_neutral_roles
from incident_platform.persistence.role_tool_records import SourceToolObserved, ToolCallObserved


def _optional_exact(value: BaseModel | None) -> bytes | None:
    return None if value is None else exact(value)


def _check_original_acceptance(record: CommonAcceptanceRecord, candidate: CommonStructuredOutput) -> None:
    """Pure consistency of retained observations; not fresh source/semantic approval."""
    result = record.result
    verification = result.restored().verification
    outcomes = {"recommend_action": "accepted_recommendation", "request_information": "information_required",
                "human_handoff": "human_handoff"}
    if result.output is not None:
        if (exact(result.output) != exact(candidate) or result.violations or verification is None
            or not verification.all_supported or result.outcome != outcomes[candidate.recommended_decision]
            or result.operator_decision_requested != candidate.terminal.operator_decision_requested):
            raise ValueError("retained accepted content contradicts original candidate/verification/outcome")
    else:
        if result.operator_decision_requested != record.context.bundle.handoff_decision_requested:
            raise ValueError("fallback must retain original installed operator decision request")
        if result.outcome == "human_handoff":
            if (verification is None or verification.all_supported
                or tuple(v.to_dict() for v in verification.violations) != tuple(v.model_dump(mode="json") for v in result.violations)):
                raise ValueError("fallback handoff contradicts original verification")
        elif result.outcome == "rejected":
            if not result.violations:
                raise ValueError("rejected original acceptance requires retained violations")
        elif result.outcome in {"failed", "cancelled"}:
            if verification is not None or (result.outcome == "cancelled" and result.violations):
                raise ValueError("failed/cancelled acceptance cannot retain semantic approval")
        else:
            raise ValueError("accepted original outcome requires its actual candidate output")


class _OriginalClaim(RootModel[CommonClaim | CommonAction]):
    """Typed original component, with both existing exact schemas preserved."""


def _check_judgment_observation(delivered: NeutralVerifierInput, record: CommonAcceptanceRecord) -> None:
    verification = record.result.verification
    if verification is None:
        return
    claims = []
    material = strict_json_loads(delivered.claim_material_json)
    if not isinstance(material, list):
        raise TypeError("original verifier material requires a claim list")
    for item in material:
        if not isinstance(item, dict):
            raise TypeError("original verifier claim material requires typed components")
        original = _OriginalClaim.model_validate(item.get("original")).root
        statement = original.statement if isinstance(original, CommonClaim) else original.description
        if item.get("claim_id") != original.claim_id or item.get("statement") != statement:
            raise ValueError("original verifier claim identity differs from its component")
        # Scope checking uses only original selected references, not imported source
        # bytes as authority. No source retrieval or semantic assessment occurs.
        claims.append(CommonVerificationClaim(original.claim_id, statement, original, (), (), ()))
    violations = judgment_scope_violations(tuple(claims), verification.judgments)
    if tuple(v.to_dict() for v in violations) != tuple(v.model_dump(mode="json") for v in verification.violations):
        raise ValueError("retained verifier violations differ from original judgment/reference scope")


class RequestPayloadScope(FullRecord):
    call_id: StableId
    scope: PayloadScope


class CommonExecutionRecordV2(FullRecord):
    schema_id: Literal["common_execution"]
    schema_version: Literal["2.0.0"]
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    adapter_id: Literal["owned-neutral-single-agent", "owned-neutral-fixed-roles"]
    adapter_version: Literal["1.0.0"]
    scenario_run: dict[str, JsonValue]
    call_prefix: tuple[PendingCallCapture, ...]
    payload_scopes: tuple[RequestPayloadScope, ...]
    planning_call_id: StableId | None
    payload_adaptation: PayloadAdaptation | None
    candidate: CommonStructuredOutput | None
    verifier_call_id: StableId | None
    acceptance: CommonAcceptanceRecord | None
    tools: tuple[ObservedToolExecution, ...]
    tool_updates: tuple[SourceToolUpdate, ...]
    role_execution: NeutralRoleExecution | None
    role_events: tuple[NeutralRoleEvent, ...]

    @field_validator("scenario_run", mode="before")
    @classmethod
    def _arrays(cls, value: object) -> object:
        return _json_arrays(value)

    @property
    def requests(self) -> tuple[InferenceRequest, ...]:
        return tuple(item.request for item in self.call_prefix)

    @property
    def calls(self) -> tuple[InferenceResult, ...]:
        return tuple(item.result for item in self.call_prefix if item.result is not None)

    @property
    def reasoning_input(self) -> InferenceRequest | None:
        return self.requests[0] if self.requests else None

    @model_validator(mode="after")
    def _lineage(self) -> Self:
        identity = self.run_id, self.trace_id, self.incident_id
        ids = [request.call_id for request in self.requests]
        if len(set(ids)) != len(ids):
            raise ValueError("original request identities cannot repeat")
        for index, capture in enumerate(self.call_prefix):
            context = capture.request.context
            if (context.run_id, context.trace_id, context.incident_id) != identity:
                raise ValueError("original request belongs to another attempt")
            if capture.result is None and index != len(self.call_prefix) - 1:
                raise ValueError("unknown dispatch blocks every later original call")
        scopes = {item.call_id: item.scope for item in self.payload_scopes}
        if len(scopes) != len(self.payload_scopes) or any(key not in ids for key in scopes):
            raise ValueError("payload scope requires its distinct original request")
        if self.planning_call_id is not None and self.planning_call_id not in scopes:
            raise ValueError("planner must retain original pre-call payload scope")
        if self.verifier_call_id is not None:
            if not ids or self.verifier_call_id != ids[-1] or self.verifier_call_id == self.planning_call_id:
                raise ValueError("neutral verifier must be its distinct original final tail")
            if self.requests[-1].context.role != "verification" or self.requests[-1].allowed_tools:
                raise ValueError("neutral verifier cannot become a reasoning/tool continuation")
        if self.acceptance is not None:
            if self.candidate is None or self.planning_call_id is None:
                raise ValueError("acceptance requires actual original planner candidate")
            if (self.acceptance.run_id, self.acceptance.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("acceptance belongs to another attempt")
            if exact(self.acceptance.context.basis) != exact(self.candidate.basis):
                raise ValueError("acceptance cannot rebase the original candidate")
            _check_original_acceptance(self.acceptance, self.candidate)
            if (self.acceptance.result.outcome in {"accepted_recommendation", "human_handoff"}
                and (self.verifier_call_id is None or self.call_prefix[-1].result is None)):
                raise ValueError("accepted terminal decision needs original verifier observation")
        if self.acceptance is not None and self.verifier_call_id is not None:
            request = self.requests[-1]
            if (len(request.messages) != 2 or request.prompt != VERIFIER_PROMPT
                or tuple(message.role for message in request.messages) != ("system", "user")
                or request.messages[0].content != verifier_system_message()):
                raise ValueError("actual neutral verifier projection differs")
            delivered = NeutralVerifierInput.model_validate(strict_json_loads(request.messages[1].content))
            if exact(delivered.context) != exact(self.acceptance.context) or delivered.candidate != self.candidate:
                raise ValueError("verifier did not see the original acceptance entry/candidate")
            _check_judgment_observation(delivered, self.acceptance)
            observed = self.call_prefix[-1].result
            verification = self.acceptance.result.verification
            if verification is not None:
                if observed is None or observed.status != "completed" or observed.completion_text is None:
                    raise ValueError("judgments require the original completed verifier result")
                response = NeutralVerifierResponse.model_validate(strict_json_loads(observed.completion_text))
                if response.basis != delivered.context.basis or response.judgments != verification.judgments:
                    raise ValueError("acceptance judgments differ from actual verifier bytes")
        if self.adapter_id == "owned-neutral-single-agent":
            if self.acceptance is not None:
                reasoning = tuple(item for item in self.call_prefix if item.request.call_id != self.verifier_call_id)
                if any(item.result is None for item in reasoning):
                    raise ValueError("unknown reasoning work cannot enter acceptance")
                counts = self.acceptance.context.counts
                if (counts.agent_call_count != sum(item.result.adapter_invoked for item in reasoning if item.result is not None)
                    or counts.retrieval_count != sum(tool.handler_invoked for tool in self.tools)
                    or counts.replan_count != 0):
                    raise ValueError("acceptance prefix counts differ from actual original calls/tools")
            if self.role_execution is not None or self.role_events:
                raise ValueError("single-agent execution cannot import role ownership")
            if self.payload_adaptation is not None:
                if self.planning_call_id is None:
                    raise ValueError("native payload mapping requires original planner call")
                call = next((item for item in self.calls if item.call_id == self.planning_call_id), None)
                if call is None or call.completion_text != self.payload_adaptation.raw_payload:
                    raise ValueError("native mapping differs from actual original completion bytes")
                if exact(self.payload_adaptation.scope) != exact(scopes[self.planning_call_id]):
                    raise ValueError("native mapping changed original pre-call scope")
                if self.payload_adaptation.output != self.candidate:
                    raise ValueError("native mapping differs from retained candidate")
        else:
            if self.role_execution is None:
                if self.call_prefix or self.role_events or self.candidate is not None or self.acceptance is not None or self.payload_scopes or self.tools or self.tool_updates:
                    raise ValueError("nonempty role observations require their exact original journal")
                return self
            if self.payload_adaptation is not None:
                raise ValueError("role observations cannot import single-agent payload mapping")
            history = replay_neutral_roles(self.role_execution, self.role_events)
            if (history.execution.initial_basis.run_id, history.execution.trace_id,
                history.execution.initial_basis.incident_id) != identity:
                raise ValueError("role journal belongs to another attempt")
            reserved = [event.observation for event in history.events
                        if isinstance(event.observation, FiveRoleCallReserved)]
            results = {event.observation.result.call_id: event.observation.result
                       for event in history.events if isinstance(event.observation, ToolCallObserved)}
            if len(reserved) != len(self.call_prefix):
                raise ValueError("role call inventory differs from original journal")
            for original, captured in zip(reserved, self.call_prefix, strict=True):
                if (exact(original.request) != exact(captured.request)
                    or _optional_exact(results.get(original.request.call_id)) != _optional_exact(captured.result)
                    or _optional_exact(scopes.get(original.request.call_id)) != exact(original.payload_scope)
                    or captured.scope.basis.kind != "incident_state"
                    or exact(captured.scope.basis.state) != exact(original.material.selection.state)):
                    raise ValueError("role original call/material differs from captured prefix")
            observed_tools = [event.observation for event in history.events
                              if isinstance(event.observation, SourceToolObserved)]
            if len(observed_tools) != len(self.tools) or self.tool_updates:
                raise ValueError("role tool inventory differs from original journal")
            for original_tool, captured_tool in zip(observed_tools, self.tools, strict=True):
                if (original_tool.action_id != captured_tool.action_id
                    or original_tool.status != captured_tool.status
                    or original_tool.handler_invoked != captured_tool.handler_invoked
                    or original_tool.error_code != captured_tool.error_code):
                    raise ValueError("role tool observation differs from original journal")
            completion = history.completion
            original_acceptance = completion.original_acceptance if isinstance(completion, NeutralAcceptanceObserved) else None
            if _optional_exact(original_acceptance) != _optional_exact(self.acceptance):
                raise ValueError("role acceptance differs from original journal completion")
            if history.acceptance is not None and (self.candidate != history.acceptance.candidate
                or self.planning_call_id != history.acceptance.planning_call_id):
                raise ValueError("role planner binding differs from original owned entry")
        return self


def load_common_execution_v2(raw: str | bytes) -> CommonExecutionRecordV2:
    value = source_snapshot(strict_json_loads(raw))
    if not isinstance(value, Mapping):
        raise TypeError("exact common execution2 object required")
    check_envelope(value, "common_execution", frozenset({"2.0.0"}))
    return CommonExecutionRecordV2.model_validate(value)
