"""Read the original model calls and the separate verifier call."""

from collections.abc import Mapping
from typing import Final, Literal, Self, get_args

from pydantic import BaseModel, JsonValue, RootModel, field_validator, model_validator

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.runs.call_history import ModelCallRecord
from incident_platform.experiments.storage.run_records import (
    SINGLE_AGENT_WITH_SOURCES,
    SourceRunMethod,
)
from incident_platform.experiments.storage.tool_run_records import ObservedToolExecution
from incident_platform.inference.model import CALL_COMPLETED, InferenceRequest, InferenceResult
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.output.check_output_references import CommonVerificationClaim
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import _json_arrays
from incident_platform.output.reference_output import (
    CommonAction,
    CommonClaim,
    CommonStructuredOutput,
)
from incident_platform.output.semantic_payload import PayloadAdaptation, PayloadScope
from incident_platform.output.shared_verifier import (
    VERIFIER_PROMPT,
    NeutralVerifierInput,
    NeutralVerifierResponse,
    verifier_system_message,
)
from incident_platform.output.tool_run_acceptance import CommonAcceptanceRecord
from incident_platform.output.verifier import claim_check_scope_violations
from incident_platform.persistence.roles.five_role_records import FiveRoleCallReserved
from incident_platform.persistence.roles.role_tool_history import replay_neutral_roles
from incident_platform.persistence.roles.role_tool_records import (
    SourceToolObserved,
    ToolCallObserved,
)
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralAcceptanceObserved,
    NeutralRoleEvent,
    NeutralRoleExecution,
)
from incident_platform.tools.source_updates import SourceToolUpdate
from incident_platform.tracing.model import INCIDENT_STATE_TRACE_BASIS


def _optional_exact(value: BaseModel | None) -> bytes | None:
    return None if value is None else write_model_json(value)


def _check_original_acceptance(record: CommonAcceptanceRecord, candidate: CommonStructuredOutput) -> None:
    """Check that the saved observations agree with each other."""
    result = record.result
    verification = result.restored().verification
    outcomes = {"recommend_action": ACCEPTED_RECOMMENDATION, "request_information": INFORMATION_REQUIRED,
                HUMAN_HANDOFF: HUMAN_HANDOFF}
    if result.output is not None:
        if (write_model_json(result.output) != write_model_json(candidate) or result.violations or verification is None
            or not verification.all_supported or result.outcome != outcomes[candidate.recommended_decision]
            or result.operator_decision_requested != candidate.outcome.operator_decision_requested):
            raise ValueError("saved accepted content contradicts original candidate/verification/outcome")
    else:
        if result.operator_decision_requested != record.context.bundle.handoff_decision_requested:
            raise ValueError("The fallback needs the original request for an operator decision.")
        if result.outcome == HUMAN_HANDOFF:
            if (verification is None or verification.all_supported
                or tuple(v.to_dict() for v in verification.violations) != tuple(v.model_dump(mode="json") for v in result.violations)):
                raise ValueError("fallback handoff contradicts original verification")
        elif result.outcome == ACCEPTANCE_REJECTED:
            if not result.violations:
                raise ValueError("rejected original acceptance requires saved violations")
        elif result.outcome in {ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED}:
            if verification is not None or (result.outcome == ACCEPTANCE_CANCELLED and result.violations):
                raise ValueError("A failed or cancelled output check cannot approve the output.")
        else:
            raise ValueError("accepted original outcome requires its actual candidate output")


class _OriginalClaim(RootModel[CommonClaim | CommonAction]):
    """Read the original component using its matching record type."""


def _check_recorded_claim_checks(delivered: NeutralVerifierInput, record: CommonAcceptanceRecord) -> None:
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
    violations = claim_check_scope_violations(tuple(claims), verification.claim_checks)
    if tuple(v.to_dict() for v in violations) != tuple(v.model_dump(mode="json") for v in verification.violations):
        raise ValueError("saved verifier violations differ from original claim check/reference scope")


class RequestPayloadScope(FullRecord):
    call_id: StableId
    scope: PayloadScope


ModelTestRunDetailsKind = Literal["model_test_run_details"]
MODEL_TEST_RUN_DETAILS: Final = get_args(ModelTestRunDetailsKind)[0]


class BenchmarkExecutionRecord(FullRecord):
    schema_id: ModelTestRunDetailsKind
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    run_method: SourceRunMethod
    scenario_run: dict[str, JsonValue]
    call_prefix: tuple[ModelCallRecord, ...]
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
        for index, call_record in enumerate(self.call_prefix):
            context = call_record.request.context
            if (context.run_id, context.trace_id, context.incident_id) != identity:
                raise ValueError("original request belongs to another attempt")
            if call_record.result is None and index != len(self.call_prefix) - 1:
                raise ValueError("unknown dispatch blocks every later original call")
        scopes = {item.call_id: item.scope for item in self.payload_scopes}
        if len(scopes) != len(self.payload_scopes) or any(key not in ids for key in scopes):
            raise ValueError("payload scope requires its distinct original request")
        if self.planning_call_id is not None and self.planning_call_id not in scopes:
            raise ValueError("The planning reply must use the same scope as its request.")
        if self.verifier_call_id is not None:
            if not ids or self.verifier_call_id != ids[-1] or self.verifier_call_id == self.planning_call_id:
                raise ValueError("neutral verifier must be its distinct original final tail")
            if self.requests[-1].context.role != ROLE_VERIFICATION or self.requests[-1].allowed_tools:
                raise ValueError("neutral verifier cannot become a reasoning/tool continuation")
        if self.acceptance is not None:
            if self.candidate is None or self.planning_call_id is None:
                raise ValueError("acceptance requires actual original planner candidate")
            if (self.acceptance.run_id, self.acceptance.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("acceptance belongs to another attempt")
            if write_model_json(self.acceptance.context.basis) != write_model_json(self.candidate.basis):
                raise ValueError("acceptance cannot rebase the original candidate")
            _check_original_acceptance(self.acceptance, self.candidate)
            if (self.acceptance.result.outcome in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF}
                and (self.verifier_call_id is None or self.call_prefix[-1].result is None)):
                raise ValueError("accepted final decision needs original verifier observation")
        if self.acceptance is not None and self.verifier_call_id is not None:
            request = self.requests[-1]
            if (len(request.messages) != 2 or request.prompt != VERIFIER_PROMPT
                or tuple(message.role for message in request.messages) != ("system", "user")
                or request.messages[0].content != verifier_system_message()):
                raise ValueError("the shared verifier inputs are different")
            delivered = NeutralVerifierInput.model_validate(strict_json_loads(request.messages[1].content))
            if write_model_json(delivered.context) != write_model_json(self.acceptance.context) or delivered.candidate != self.candidate:
                raise ValueError("verifier did not see the original acceptance entry/candidate")
            _check_recorded_claim_checks(delivered, self.acceptance)
            observed = self.call_prefix[-1].result
            verification = self.acceptance.result.verification
            if verification is not None:
                if observed is None or observed.status != CALL_COMPLETED or observed.completion_text is None:
                    raise ValueError("claim checks require the original completed verifier result")
                response = NeutralVerifierResponse.model_validate(strict_json_loads(observed.completion_text))
                if response.basis != delivered.context.basis or response.claim_checks != verification.claim_checks:
                    raise ValueError("acceptance claim checks differ from actual verifier bytes")
        if self.run_method == SINGLE_AGENT_WITH_SOURCES:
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
                raise ValueError("A single-agent run cannot load another run's role records.")
            if self.payload_adaptation is not None:
                if self.planning_call_id is None:
                    raise ValueError("native payload mapping requires original planner call")
                call = next((item for item in self.calls if item.call_id == self.planning_call_id), None)
                if call is None or call.completion_text != self.payload_adaptation.raw_payload:
                    raise ValueError("native mapping differs from actual original completion bytes")
                if write_model_json(self.payload_adaptation.scope) != write_model_json(scopes[self.planning_call_id]):
                    raise ValueError("native mapping changed original pre-call scope")
                if self.payload_adaptation.output != self.candidate:
                    raise ValueError("native mapping differs from saved candidate")
        else:
            if self.role_execution is None:
                if self.call_prefix or self.role_events or self.candidate is not None or self.acceptance is not None or self.payload_scopes or self.tools or self.tool_updates:
                    raise ValueError("Role observations need the exact saved role history.")
                return self
            if self.payload_adaptation is not None:
                raise ValueError("role observations cannot import single-agent payload mapping")
            history = replay_neutral_roles(self.role_execution, self.role_events)
            if (history.execution.initial_basis.run_id, history.execution.trace_id,
                history.execution.initial_basis.incident_id) != identity:
                raise ValueError("The role history belongs to a different attempt.")
            reserved = [event.observation for event in history.events
                        if isinstance(event.observation, FiveRoleCallReserved)]
            results = {event.observation.result.call_id: event.observation.result
                       for event in history.events if isinstance(event.observation, ToolCallObserved)}
            if len(reserved) != len(self.call_prefix):
                raise ValueError("The model calls differ from the saved role history.")
            for original, recorded_call in zip(reserved, self.call_prefix, strict=True):
                if (write_model_json(original.request) != write_model_json(recorded_call.request)
                    or _optional_exact(results.get(original.request.call_id)) != _optional_exact(recorded_call.result)
                    or _optional_exact(scopes.get(original.request.call_id)) != write_model_json(original.payload_scope)
                    or recorded_call.scope.basis.kind != INCIDENT_STATE_TRACE_BASIS
                    or write_model_json(recorded_call.scope.basis.state) != write_model_json(original.material.selection.state)):
                    raise ValueError("the saved call or source data differs from the role record")
            observed_tools = [event.observation for event in history.events
                              if isinstance(event.observation, SourceToolObserved)]
            if len(observed_tools) != len(self.tools) or self.tool_updates:
                raise ValueError("The tool calls differ from the saved role history.")
            for original_tool, recorded_tool in zip(observed_tools, self.tools, strict=True):
                if (original_tool.action_id != recorded_tool.action_id
                    or original_tool.status != recorded_tool.status
                    or original_tool.handler_invoked != recorded_tool.handler_invoked
                    or original_tool.error_code != recorded_tool.error_code):
                    raise ValueError("The tool result differs from the saved role history.")
            completion = history.completion
            original_acceptance = completion.original_acceptance if isinstance(completion, NeutralAcceptanceObserved) else None
            if _optional_exact(original_acceptance) != _optional_exact(self.acceptance):
                raise ValueError("The output check differs from the role history's saved result.")
            if history.acceptance is not None and (self.candidate != history.acceptance.candidate
                or self.planning_call_id != history.acceptance.planning_call_id):
                raise ValueError("The planner's state and run reference differ from the original entry.")
        return self


def load_benchmark_execution(raw: str | bytes) -> BenchmarkExecutionRecord:
    value = copy_source_values(strict_json_loads(raw))
    if not isinstance(value, Mapping):
        raise TypeError("expected a source tool run record")
    return BenchmarkExecutionRecord.model_validate(value)
