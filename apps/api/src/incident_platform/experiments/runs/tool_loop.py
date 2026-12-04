"""Limit tool calls for agents using evidence or incident state."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from typing import Final, Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.experiments.inputs.tool_execution_settings import SingleAgentResources
from incident_platform.experiments.runs.check_tool_output import observe_common_acceptance
from incident_platform.inference.model import (
    CALL_COMPLETED,
    GenerationSettings,
    InferenceRequest,
    InferenceResult,
    Message,
    ModelIdentity,
    RunContext,
)
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.operator_response import operator_response_instructions
from incident_platform.output.payload_scope import check_payload_scope
from incident_platform.output.policy import ExecutionCounts, _json_arrays
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceResult,
    CommonRecorder,
)
from incident_platform.output.reference_output import RawEvidenceScopeBasis
from incident_platform.output.reference_output_context import (
    CommonAcceptancePolicy,
    CommonOutputContext,
    common_policy_hash,
    parse_common_policy,
)
from incident_platform.output.semantic_payload import (
    PayloadAdaptation,
    PayloadScope,
    SemanticPayload,
    bind_semantic_payload,
)
from incident_platform.output.tool_run_acceptance import (
    CommonAcceptanceRecord,
    common_acceptance_record,
)
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import parse_incident_state
from incident_platform.tools.application import ToolApplication, ToolTurn
from incident_platform.tools.executor import ToolExecutor
from incident_platform.tools.model import (
    TOOL_CALL_SUCCEEDED,
    CancelledToolExecution,
    ToolExecution,
    ToolScope,
    tool_result_id,
)
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    RAW_EVIDENCE_TRACE_BASIS,
    AgentActor,
    AvailableInput,
    ExecutionBasis,
    InputRef,
    RawEvidenceBasis,
    StateBasis,
)
from incident_platform.tracing.session import TraceSession

TOOL_LOOP_COMPLETED: Final = "completed"
TOOL_LOOP_FAILED: Final = "failed"


@dataclass(frozen=True)
class ToolLoopResult:
    status: Literal["completed", "failed", "limit_reached"]
    acceptance: CommonAcceptanceResult | None
    completion_text: str | None
    reason: str | None


class _ObservedAcceptance:
    def __init__(self, context: CommonOutputContext, downstream: CommonRecorder) -> None:
        self.context, self.downstream = context, downstream
        self.value: CommonAcceptanceRecord | None = None

    def record(self, result: CommonAcceptanceResult) -> None:
        if self.value is not None:
            raise ValueError("original acceptance observation already recorded")
        self.value = common_acceptance_record(self.context, result)
        self.downstream.record(result)


def _copy_tool(execution: ToolExecution | CancelledToolExecution) -> ToolExecution | CancelledToolExecution:
    if isinstance(execution, CancelledToolExecution):
        return replace(execution)
    return replace(execution, result=(None if execution.result is None else
        type(execution.result).model_validate(copy_source_values(execution.result))))


def common_user_message(reasoning_input: dict[str, JsonValue], transcript: list[dict[str, JsonValue]],
                        payload_scope: PayloadScope) -> str:
    """Build the same view for production and recovery. The model supplies all fields that carry meaning."""
    return write_stable_json({
        "reasoning_input": reasoning_input,
        "within_run_tool_transcript": transcript,
        "semantic_response_contract": SemanticPayload.model_json_schema(),
        "available_sop_steps": [{"evaluation_id": r.evaluation.evaluation_id,
                                 "step_id": r.step_ref.step_id} for r in payload_scope.sop_steps],
        "available_raw_findings": [{"evaluation_id": r.evaluation.evaluation_id,
            "step_id": r.step_id, "requirement_id": r.finding.requirement_id,
            "status": r.finding.status} for r in payload_scope.raw_findings],
    }).decode("utf-8")


class CommonToolLoop:
    """One-use execution. Original observations remain available even after failure.

    The transcript records tool calls and replies from this attempt. The model
    sees source findings as tool replies. The runner keeps the exact inputs
    and outputs for later checks.
    """

    def __init__(
        self, *, configuration: Literal["B1", "B2"], context: RunContext,
        resources: SingleAgentResources, model: ModelIdentity, settings: GenerationSettings,
        acceptance_policy: CommonAcceptancePolicy,
        timeout_ms: int, adapter: InferenceAdapter, application: ToolApplication,
        trace: TraceSession, recorder: CommonRecorder, new_id: Callable[[], str],
        clock: Callable[[], datetime], monotonic: Callable[[], float],
    ) -> None:
        self._configuration, self._context = configuration, RunContext.model_validate(context)
        self._resources = SingleAgentResources.model_validate(resources)
        self._model = ModelIdentity.model_validate(copy_source_values(model))
        self._settings = GenerationSettings.model_validate(copy_source_values(settings))
        self._policy = parse_common_policy(acceptance_policy)
        self._timeout = timeout_ms
        self._application, self._trace, self._recorder = application, trace, recorder
        self._new_id = new_id
        self._port = TracedInferencePort(
            adapter, limits=self._resources.inference_limits, session=trace,
            clock=clock, monotonic=monotonic, recorder=self,
        )
        self._requests: list[InferenceRequest] = []
        self._contexts: list[CommonOutputContext] = []
        self._payload_scopes: list[PayloadScope] = []
        self._adaptation: PayloadAdaptation | None = None
        self._acceptance: _ObservedAcceptance | None = None
        self._results: list[InferenceResult] = []
        self._tools: list[ToolExecution | CancelledToolExecution] = []
        self._inputs: dict[str, bytes] = {}
        self._used = False

    def record(self, result: InferenceResult) -> None:
        self._results.append(InferenceResult.model_validate(copy_source_values(result)))

    def result_for(self, call_id: str) -> object | None:
        return next((r for r in self._results if r.call_id == call_id), None)

    @property
    def requests(self) -> tuple[InferenceRequest, ...]:
        return tuple(InferenceRequest.model_validate(copy_source_values(r)) for r in self._requests)

    @property
    def results(self) -> tuple[InferenceResult, ...]:
        return tuple(InferenceResult.model_validate(copy_source_values(r)) for r in self._results)

    @property
    def tools(self) -> tuple[ToolExecution | CancelledToolExecution, ...]:
        return tuple(_copy_tool(tool) for tool in self._tools)

    @property
    def request_contexts(self) -> tuple[CommonOutputContext, ...]:
        return tuple(CommonOutputContext.model_validate(copy_source_values(c)) for c in self._contexts)

    @property
    def payload_scopes(self) -> tuple[PayloadScope, ...]:
        return tuple(PayloadScope.model_validate(copy_source_values(value)) for value in self._payload_scopes)

    @property
    def payload_adaptation(self) -> PayloadAdaptation | None:
        return None if self._adaptation is None else PayloadAdaptation.model_validate(copy_source_values(self._adaptation))

    def _check_source_profile(self, actual: SourceToolProfile) -> None:
        if write_stable_json(actual.model_dump(mode="json")) != write_stable_json(self._resources.source_profile.model_dump(mode="json")):
            raise ValueError("installed source selector values differ from the checked common profile")

    async def _verify_current(self, original: CommonOutputContext) -> None:
        current = await self._application.prepare(self._counts())
        self._check_source_profile(current.source_profile)
        checked = CommonOutputContext.model_validate(copy_source_values(current.context))
        check_payload_scope(checked, current.acceptance.sources, current.saved_state)
        if write_stable_json(checked.model_dump(mode="json", exclude={"counts"})) != write_stable_json(original.model_dump(mode="json", exclude={"counts"})):
            raise ValueError("original pre-call source basis is no longer current")

    @property
    def acceptance_record(self) -> CommonAcceptanceRecord | None:
        value = self._acceptance.value if self._acceptance is not None else None
        return None if value is None else CommonAcceptanceRecord.model_validate(copy_source_values(value))

    @property
    def saved_inputs(self) -> dict[str, bytes]:
        return dict(self._inputs)

    def _counts(self) -> ExecutionCounts:
        return ExecutionCounts(
            retrieval_count=sum(tool.handler_invoked for tool in self._tools),
            replan_count=0, agent_call_count=sum(result.adapter_invoked for result in self._results),
        )

    def _basis(self, turn: ToolTurn, reference: InputRef) -> ExecutionBasis:
        ctx = CommonOutputContext.model_validate(turn.context)
        if (ctx.run_id, ctx.incident_id) != (self._context.run_id, self._context.incident_id):
            raise ValueError("source selection belongs to another run or incident")
        if common_policy_hash(ctx.bundle) != common_policy_hash(self._policy) or (
            common_policy_hash(turn.acceptance.bundle) != common_policy_hash(self._policy)
        ):
            raise ValueError("installed acceptance differs from the saved policy")
        if ctx.counts != self._counts():
            raise ValueError("source application cannot replace actual execution counts")
        if isinstance(ctx.basis, RawEvidenceScopeBasis):
            if self._configuration != B1 or turn.saved_state is not None:
                raise ValueError("Only B1 can use raw evidence. Its input cannot include incident state.")
            return RawEvidenceBasis(
                kind=RAW_EVIDENCE_TRACE_BASIS, state_version=None,
                input=AvailableInput(status="available", reference=reference),
            )
        if self._configuration != B2 or turn.saved_state is None:
            raise ValueError("State-B2 requires an actual saved State")
        verify_state_binding(ctx.basis.state, turn.saved_state)
        return StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=ctx.basis.state)

    async def _invoke_request(self, request: InferenceRequest, scope: InferenceTraceScope,
                              context: CommonOutputContext) -> InferenceResult:
        return await self._port.invoke(request, scope=scope)

    async def _accept_candidate(self, candidate: str, context: CommonOutputContext,
                                turn: ToolTurn, basis: ExecutionBasis,
                                reference: InputRef) -> CommonAcceptanceResult:
        self._acceptance = _ObservedAcceptance(context, self._recorder)
        return await observe_common_acceptance(candidate, context,
            binding=turn.acceptance, recorder=self._acceptance, trace=self._trace,
            basis=basis, candidate=reference, saved_state=turn.saved_state,
            verify_current=partial(self._verify_current, turn.context))

    async def run(self) -> ToolLoopResult:
        if self._used:
            raise ValueError("common tool loop is one-use; recovery cannot redispatch it")
        self._used = True
        transcript: list[dict[str, JsonValue]] = []
        for _ in range(self._resources.max_calls):
            prepared = await self._application.prepare(self._counts())
            # Detach selectors/material before any external clock or ID callback.
            turn = ToolTurn(
                TypeAdapter(dict[str, JsonValue]).validate_python(
                    _json_arrays(copy_source_values(prepared.reasoning_input))
                ), CommonOutputContext.model_validate(copy_source_values(prepared.context)),
                prepared.registry, prepared.permissions, prepared.acceptance,
                None if prepared.saved_state is None else parse_incident_state(
                    copy_source_values(prepared.saved_state)
                ), SourceToolProfile.model_validate(copy_source_values(prepared.source_profile)),
            )
            self._resources.verify_registry(turn.registry)
            self._check_source_profile(turn.source_profile)
            payload_scope = check_payload_scope(turn.context, turn.acceptance.sources, turn.saved_state)
            call_id = self._new_id()
            if any(request.call_id == call_id for request in self._requests):
                raise ValueError("duplicate call identity")
            reference = InputRef(input_id=call_id, representation="inference_request")
            basis = self._basis(turn, reference)
            version = basis.state.state_version if isinstance(basis, StateBasis) else None
            context = RunContext(
                run_id=self._context.run_id, trace_id=self._context.trace_id,
                incident_id=self._context.incident_id, state_version=version, role=None,
            )
            request = InferenceRequest(
                call_id=call_id, context=context, model=self._model, settings=self._settings,
                prompt=self._resources.prompt, timeout_ms=self._timeout,
                allowed_tools=tuple(tool.declaration for tool in self._resources.tools),
                messages=(
                    Message(role="system", content=operator_response_instructions(self._resources.instructions, material=turn.reasoning_input)),
                    Message(role="user", content=common_user_message(turn.reasoning_input, transcript, payload_scope)),
                ),
            )
            self._requests.append(request)
            self._contexts.append(turn.context)
            self._payload_scopes.append(payload_scope)
            self._inputs[call_id + ":inference_request"] = write_stable_json(request.model_dump(mode="json"))
            actor = AgentActor(kind="agent", agent_id="common-single-agent", role=None)
            await self._verify_current(turn.context)
            result = await self._invoke_request(request, InferenceTraceScope(
                actor=actor, basis=basis,
                request_input=AvailableInput(status="available", reference=reference),
                parent_action_id=None, retry_of_action_id=None,
            ), turn.context)
            if result.status != CALL_COMPLETED:
                return ToolLoopResult(TOOL_LOOP_FAILED, None, None, result.status)
            if not result.tool_requests:
                # Count the completed final model call, without reloading a different
                # source selection or reusing approval for a different state revision.
                document = turn.context.model_dump(mode="json")
                document["counts"] = self._counts().model_dump(mode="json")
                output_reference = InputRef(
                    input_id="output-" + hash_bytes(call_id.encode()),
                    representation="structured_output",
                )
                await self._verify_current(turn.context)
                try:
                    assembled = bind_semantic_payload(result.completion_text, payload_scope)
                except (ArtifactRejectedError, EnvelopeError, InvalidJsonError, ValidationError, ValueError, TypeError):
                    self._adaptation = PayloadAdaptation(schema_id="semantic_payload_adaptation",
                        reply_rule=self._resources.response_adapter,
                        scope=payload_scope, raw_payload=result.completion_text, output=None,
                        error="invalid-semantic-payload")
                    return ToolLoopResult(TOOL_LOOP_FAILED, None, result.completion_text, "invalid-semantic-payload")
                self._adaptation = PayloadAdaptation(schema_id="semantic_payload_adaptation",
                    reply_rule=self._resources.response_adapter,
                    scope=payload_scope, raw_payload=result.completion_text, output=assembled, error=None)
                assembled_bytes = write_stable_json(assembled.model_dump(mode="json"))
                self._inputs[output_reference.input_id + ":structured_output"] = assembled_bytes
                final_context = CommonOutputContext.model_validate(document)
                acceptance = await self._accept_candidate(
                    assembled_bytes.decode(), final_context, turn, basis, output_reference)
                return ToolLoopResult(TOOL_LOOP_COMPLETED, acceptance, result.completion_text, None)
            if len(result.tool_requests) > self._resources.max_tools_per_call or (
                len(self._tools) + len(result.tool_requests) > self._resources.tool_limits.max_attempts
            ):
                return ToolLoopResult("limit_reached", None, result.completion_text, "tool_limit")
            await self._verify_current(turn.context)
            executor = ToolExecutor(
                turn.registry, scope=ToolScope(
                    context=context, actor=actor, basis=basis, policy=self._resources.tool_policy,
                    allowed_tools=request.allowed_tools,
                ), permissions=turn.permissions, limits=self._resources.tool_limits,
                session=self._trace, inference_results=self,
            )
            for ordinal, proposal in enumerate(result.tool_requests):
                try:
                    execution = await executor.execute(
                        proposal, timeout_ms=self._resources.tool_timeout_ms,
                        requesting_call_id=result.call_id, request_ordinal=ordinal,
                    )
                except asyncio.CancelledError:
                    cancelled = executor.cancelled_execution
                    if cancelled is not None:
                        self._tools.append(replace(cancelled))
                    raise
                self._tools.append(execution)
                transcript.append({
                    "call_id": result.call_id, "ordinal": ordinal,
                    "tool": proposal.model_dump(mode="json"), "status": execution.status,
                    "result": execution.result.model_dump(mode="json") if execution.result else None,
                    "error_code": execution.error_code,
                })
                result_id = tool_result_id(execution.action_id)
                key = InputRef(input_id=result_id, representation="tool_result")
                saved_input = executor.get_saved_input(key)
                if saved_input is not None:
                    self._inputs[result_id + ":tool_result"] = saved_input
                if execution.status == TOOL_CALL_SUCCEEDED:
                    copied = _copy_tool(execution)
                    assert isinstance(copied, ToolExecution)
                    update = await self._application.consume(copied)
                    if update is not None:
                        transcript[-1]["application_update"] = update.model_dump(mode="json")
                elif execution.handler_invoked:
                    return ToolLoopResult(TOOL_LOOP_FAILED, None, result.completion_text,
                                          execution.error_code or "source-tool-failed")
        return ToolLoopResult("limit_reached", None, None, "model_call_limit")
