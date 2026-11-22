"""Shared bounded single-agent mechanics; applications own raw/State source authority."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from hashlib import sha256
from typing import Literal, Protocol

import rfc8785
from pydantic import JsonValue, TypeAdapter, ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.experiments.common_acceptance_record import (
    CommonAcceptanceRecord,
    common_acceptance_record,
)
from incident_platform.experiments.common_tool_acceptance import observe_common_acceptance
from incident_platform.experiments.payload_scope import freeze_payload_scope
from incident_platform.experiments.semantic_payload import (
    PayloadAdaptation,
    PayloadScope,
    SemanticPayload,
    bind_semantic_payload,
)
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.experiments.tool_resources import SingleAgentResources
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceRequest,
    InferenceResult,
    Message,
    ModelIdentity,
    RunContext,
)
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.common_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonRecorder,
)
from incident_platform.output.common_context import (
    CommonAcceptancePolicy,
    CommonOutputContext,
    common_policy_version,
    parse_common_policy,
)
from incident_platform.output.common_model import BoundRawBasis
from incident_platform.output.full_validator import ExecutionCounts
from incident_platform.output.policy import _json_arrays
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import (
    CancelledToolExecution,
    ToolExecution,
    ToolPermissions,
    ToolScope,
)
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    ExecutionBasis,
    InputRef,
    RawEvidenceBasis,
    StateBasis,
)
from incident_platform.tracing.session import TraceSession


@dataclass(frozen=True)
class ToolTurn:
    reasoning_input: dict[str, JsonValue]
    context: CommonOutputContext
    registry: ToolRegistry
    permissions: ToolPermissions
    acceptance: CommonAcceptanceBinding
    retained_state: IncidentState | None
    source_profile: SourceToolProfile


from incident_platform.experiments.source_tool_update import SourceToolUpdate


class ToolApplication(Protocol):
    async def prepare(self, counts: ExecutionCounts) -> ToolTurn:
        """Read current source-owned selection; no inference or implicit State commit."""
        ...

    async def consume(self, execution: ToolExecution) -> SourceToolUpdate | None:
        """Accept a successful source observation; B2 commits only through its real owner."""
        ...


@dataclass(frozen=True)
class ToolLoopResult:
    status: Literal["completed", "failed", "bounded"]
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
        type(execution.result).model_validate(source_snapshot(execution.result))))


def common_user_message(reasoning_input: dict[str, JsonValue], transcript: list[dict[str, JsonValue]],
                        payload_scope: PayloadScope) -> str:
    """Exact producer/replay projection; all semantic fields remain model-owned."""
    return rfc8785.dumps({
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

    The transcript is explicit within-run tool I/O, not canonical State. It never
    turns a raw source finding into a State item or carries future scenario/gold data.
    A later benchmark adapter retains these exact inputs and observed outputs.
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
        self._model = ModelIdentity.model_validate(source_snapshot(model))
        self._settings = GenerationSettings.model_validate(source_snapshot(settings))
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
        self._results.append(InferenceResult.model_validate(source_snapshot(result)))

    def result_for(self, call_id: str) -> object | None:
        return next((r for r in self._results if r.call_id == call_id), None)

    @property
    def requests(self) -> tuple[InferenceRequest, ...]:
        return tuple(InferenceRequest.model_validate(source_snapshot(r)) for r in self._requests)

    @property
    def results(self) -> tuple[InferenceResult, ...]:
        return tuple(InferenceResult.model_validate(source_snapshot(r)) for r in self._results)

    @property
    def tools(self) -> tuple[ToolExecution | CancelledToolExecution, ...]:
        return tuple(_copy_tool(tool) for tool in self._tools)

    @property
    def request_contexts(self) -> tuple[CommonOutputContext, ...]:
        return tuple(CommonOutputContext.model_validate(source_snapshot(c)) for c in self._contexts)

    @property
    def payload_scopes(self) -> tuple[PayloadScope, ...]:
        return tuple(PayloadScope.model_validate(source_snapshot(value)) for value in self._payload_scopes)

    @property
    def payload_adaptation(self) -> PayloadAdaptation | None:
        return None if self._adaptation is None else PayloadAdaptation.model_validate(source_snapshot(self._adaptation))

    def _check_source_profile(self, actual: SourceToolProfile) -> None:
        if rfc8785.dumps(actual.model_dump(mode="json")) != rfc8785.dumps(self._resources.source_profile.model_dump(mode="json")):
            raise ValueError("installed source selector values differ from the frozen common profile")

    async def _verify_current(self, original: CommonOutputContext) -> None:
        current = await self._application.prepare(self._counts())
        self._check_source_profile(current.source_profile)
        checked = CommonOutputContext.model_validate(source_snapshot(current.context))
        freeze_payload_scope(checked, current.acceptance.sources, current.retained_state)
        if rfc8785.dumps(checked.model_dump(mode="json", exclude={"counts"})) != rfc8785.dumps(original.model_dump(mode="json", exclude={"counts"})):
            raise ValueError("original pre-call source basis is no longer current")

    @property
    def acceptance_record(self) -> CommonAcceptanceRecord | None:
        value = self._acceptance.value if self._acceptance is not None else None
        return None if value is None else CommonAcceptanceRecord.model_validate(source_snapshot(value))

    @property
    def retained_inputs(self) -> dict[str, bytes]:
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
        if common_policy_version(ctx.bundle) != common_policy_version(self._policy) or (
            common_policy_version(turn.acceptance.bundle) != common_policy_version(self._policy)
        ):
            raise ValueError("installed acceptance differs from the frozen policy")
        if ctx.counts != self._counts():
            raise ValueError("source application cannot replace actual execution counts")
        if isinstance(ctx.basis, BoundRawBasis):
            if self._configuration != "B1" or turn.retained_state is not None:
                raise ValueError("raw-B1 cannot carry hidden State")
            return RawEvidenceBasis(
                kind="raw_evidence", state_version=None,
                input=AvailableInput(status="available", reference=reference),
            )
        if self._configuration != "B2" or turn.retained_state is None:
            raise ValueError("State-B2 requires an actual retained State")
        verify_state_binding(ctx.basis.state, turn.retained_state)
        return StateBasis(kind="incident_state", state=ctx.basis.state)

    async def _invoke_request(self, request: InferenceRequest, scope: InferenceTraceScope,
                              context: CommonOutputContext) -> InferenceResult:
        return await self._port.invoke(request, scope=scope)

    async def _accept_candidate(self, candidate: str, context: CommonOutputContext,
                                turn: ToolTurn, basis: ExecutionBasis,
                                reference: InputRef) -> CommonAcceptanceResult:
        self._acceptance = _ObservedAcceptance(context, self._recorder)
        return await observe_common_acceptance(candidate, context,
            binding=turn.acceptance, recorder=self._acceptance, trace=self._trace,
            basis=basis, candidate=reference, retained_state=turn.retained_state,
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
                    _json_arrays(source_snapshot(prepared.reasoning_input))
                ), CommonOutputContext.model_validate(source_snapshot(prepared.context)),
                prepared.registry, prepared.permissions, prepared.acceptance,
                None if prepared.retained_state is None else parse_incident_state(
                    source_snapshot(prepared.retained_state)
                ), SourceToolProfile.model_validate(source_snapshot(prepared.source_profile)),
            )
            self._resources.verify_registry(turn.registry)
            self._check_source_profile(turn.source_profile)
            payload_scope = freeze_payload_scope(turn.context, turn.acceptance.sources, turn.retained_state)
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
                    Message(role="system", content=self._resources.instructions),
                    Message(role="user", content=common_user_message(turn.reasoning_input, transcript, payload_scope)),
                ),
            )
            self._requests.append(request)
            self._contexts.append(turn.context)
            self._payload_scopes.append(payload_scope)
            self._inputs[call_id + ":inference_request"] = rfc8785.dumps(request.model_dump(mode="json"))
            actor = AgentActor(kind="agent", agent_id="common-single-agent", role=None)
            await self._verify_current(turn.context)
            result = await self._invoke_request(request, InferenceTraceScope(
                actor=actor, basis=basis,
                request_input=AvailableInput(status="available", reference=reference),
                parent_action_id=None, retry_of_action_id=None,
            ), turn.context)
            if result.status != "completed":
                return ToolLoopResult("failed", None, None, result.status)
            if not result.tool_requests:
                # Count the completed final model call, without reloading a different
                # source selection or silently treating accepted n as fresh n+1.
                document = turn.context.model_dump(mode="json")
                document["counts"] = self._counts().model_dump(mode="json")
                output_reference = InputRef(
                    input_id="output-" + sha256(call_id.encode()).hexdigest(),
                    representation="structured_output",
                )
                await self._verify_current(turn.context)
                try:
                    assembled = bind_semantic_payload(result.completion_text, payload_scope)
                except (ArtifactRejectedError, EnvelopeError, InvalidJsonError, ValidationError, ValueError, TypeError):
                    self._adaptation = PayloadAdaptation(schema_id="semantic_payload_adaptation",
                        schema_version="1.0.0", adapter_version="semantic-payload-output3-r1",
                        scope=payload_scope, raw_payload=result.completion_text, output=None,
                        error="invalid-semantic-payload")
                    return ToolLoopResult("failed", None, result.completion_text, "invalid-semantic-payload")
                self._adaptation = PayloadAdaptation(schema_id="semantic_payload_adaptation",
                    schema_version="1.0.0", adapter_version="semantic-payload-output3-r1",
                    scope=payload_scope, raw_payload=result.completion_text, output=assembled, error=None)
                assembled_bytes = rfc8785.dumps(assembled.model_dump(mode="json"))
                self._inputs[output_reference.input_id + ":structured_output"] = assembled_bytes
                final_context = CommonOutputContext.model_validate(document)
                acceptance = await self._accept_candidate(
                    assembled_bytes.decode(), final_context, turn, basis, output_reference)
                return ToolLoopResult("completed", acceptance, result.completion_text, None)
            if len(result.tool_requests) > self._resources.max_tools_per_call or (
                len(self._tools) + len(result.tool_requests) > self._resources.tool_limits.max_attempts
            ):
                return ToolLoopResult("bounded", None, result.completion_text, "tool-bound")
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
                result_id = "tool-result-" + sha256(execution.action_id.encode()).hexdigest()
                key = InputRef(input_id=result_id, representation="tool_result")
                retained = executor.retained_input(key)
                if retained is not None:
                    self._inputs[result_id + ":tool_result"] = retained
                if execution.status == "succeeded":
                    copied = _copy_tool(execution)
                    assert isinstance(copied, ToolExecution)
                    update = await self._application.consume(copied)
                    if update is not None:
                        transcript[-1]["application_update"] = update.model_dump(mode="json")
                elif execution.handler_invoked:
                    return ToolLoopResult("failed", None, result.completion_text,
                                          execution.error_code or "source-tool-failed")
        return ToolLoopResult("bounded", None, None, "call-bound")
