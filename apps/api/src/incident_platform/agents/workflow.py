"""Executable B3 fixed workflow using the shared inference/tool/output application boundaries.

This is a callable artifact path, not a frozen comparison batch or empirical B3 result.
It introduces no alternate State, provider framework or config/run wire version.
"""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

from incident_platform.agents.capture import (
    AcceptanceCapture,
    actor_for,
    begin_delta,
    begin_inference,
    begin_role,
    cancel_action,
    failure,
    finish_delta,
    finish_role,
    state_basis,
)
from incident_platform.agents.fixed_schedule import drive_fixed_roles
from incident_platform.agents.projections import project_role_state
from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.agents.roles import ROLE_SET, RoleDefinition, RoleId
from incident_platform.agents.state_session import AcceptedRoleHistory, RoleStateSession, role_actor
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceRequest,
    InferenceResult,
    Message,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
    RunContext,
    ToolRequest,
)
from incident_platform.inference.port import InferencePort
from incident_platform.output.acceptance import AcceptanceResult, assess_full_output
from incident_platform.output.full_model import FullRecord, FullStructuredOutput, StateOutputBasis
from incident_platform.output.full_validator import (
    ExecutionCounts,
    FullOutputContext,
    VerificationClaim,
)
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.model import IncidentState
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import ToolExecution, ToolLimits, ToolPermissions, ToolScope
from incident_platform.tools.source_material import (
    SourceMaterial,
    SourceMaterialPolicy,
    SourceSelection,
)
from incident_platform.tracing.model import DiagnosticCode, InputRef, ToolPolicy, _TraceRecord
from incident_platform.tracing.session import ActionHandle, TraceSession


class RoleExecutionPolicy(FullRecord):
    """Shared role bounds; orchestration supplies its own explicit policy."""

    max_rounds_per_role: PositiveInt
    max_tool_rounds: NonNegativeInt
    max_proposals_per_response: NonNegativeInt


class FixedWorkflowPolicy(RoleExecutionPolicy):
    policy_id: Literal["b3-fixed-five-role"]
    policy_version: Literal["fixed-workflow-r1"]
    failure_policy: Literal["stop_on_failure"]


class WorkflowInference(FullRecord):
    model: ModelIdentity
    settings: GenerationSettings
    timeout_ms: PositiveInt


@dataclass(frozen=True)
class WorkflowTools:
    registry: ToolRegistry
    permissions: ToolPermissions
    limits: ToolLimits
    policy: ToolPolicy
    timeout_ms: int


StageStatus = Literal["succeeded", "rejected", "error", "timeout", "cancelled", "not_started"]


@dataclass(frozen=True)
class RoleStageOutcome:
    role_id: RoleId
    status: StageStatus
    error_code: str | None
    requests: tuple[InferenceRequest, ...]
    inference_results: tuple[InferenceResult, ...]
    tool_executions: tuple[ToolExecution, ...]
    tool_requests: tuple[ToolRequest, ...]
    accepted_delta_ids: tuple[str, ...]


@dataclass
class _Progress:
    role: RoleDefinition
    status: StageStatus = "not_started"
    error_code: str | None = None
    requests: list[InferenceRequest] = field(default_factory=list)
    results: list[InferenceResult] = field(default_factory=list)
    tools: list[ToolExecution] = field(default_factory=list)
    tool_requests: list[ToolRequest] = field(default_factory=list)
    deltas: list[str] = field(default_factory=list)
    source_scope: SourceSelection | None = None

    def outcome(self) -> RoleStageOutcome:
        return RoleStageOutcome(
            self.role.role_id, self.status, self.error_code, tuple(self.requests),
            tuple(self.results), tuple(self.tools), tuple(self.tool_requests), tuple(self.deltas),
        )


@dataclass(frozen=True)
class FixedWorkflowResult:
    status: Literal["completed", "failed", "cancelled"]
    policy: FixedWorkflowPolicy
    roles: tuple[RoleDefinition, ...]
    source_material_policy: SourceMaterialPolicy
    stages: tuple[RoleStageOutcome, ...]
    history: AcceptedRoleHistory
    acceptance: AcceptanceResult | None
    action_trace: _TraceRecord


class WorkflowRecorder(Protocol):
    """Retain every started workflow, including safe failures and cancellation."""

    def record(self, result: FixedWorkflowResult) -> None: ...


class _StageFailure(Exception):
    def __init__(
        self, code: str, *, status: StageStatus = "rejected",
        diagnostic: DiagnosticCode = "INVALID_RESULT",
    ) -> None:
        super().__init__(code)
        self.code, self.status, self.diagnostic = code, status, diagnostic


class RoleExecutor:
    """One role/acceptance executor shared by fixed and experimental orchestration."""

    def __init__(
        self,
        state_session: RoleStateSession,
        *,
        inference: WorkflowInference,
        policy: RoleExecutionPolicy,
        port: InferencePort,
        trace: TraceSession,
        tools: WorkflowTools,
        output_context: Callable[[IncidentState, ExecutionCounts], FullOutputContext],
        new_call_id: Callable[[], str],
        max_agent_calls: int | None = None,
        assessor_timeout_ms: int | None = None,
        before_inference: Callable[[], None] | None = None,
        before_publication: Callable[[], None] | None = None,
    ) -> None:
        self.state_session = state_session
        self.inference = WorkflowInference.model_validate(inference)
        self._execution_policy = RoleExecutionPolicy.model_validate(policy.model_dump(include={
            "max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response",
        }))
        self.port, self.trace, self.tools = port, trace, tools
        self.output_context, self.new_call_id = output_context, new_call_id
        if assessor_timeout_ms is not None and (
            type(assessor_timeout_ms) is not int or assessor_timeout_ms <= 0
        ):
            raise ValueError("assessor timeout must be a positive integer")
        self.assessor_timeout_ms = assessor_timeout_ms
        self.before_inference = before_inference
        self.before_publication = before_publication
        self.max_agent_calls = max_agent_calls
        self._progress = [_Progress(role) for role in ROLE_SET]
        self._results: dict[str, InferenceResult] = {}
        self._call_ids: set[str] = set()
        self._acceptance: AcceptanceResult | None = None
        self._acceptance_context: FullOutputContext | None = None
        state = self.state_session.current_state
        if (state.run_id, state.incident_id) != (trace.context_ids[0], trace.context_ids[2]):
            raise ValueError("workflow State differs from the installed trace scope")
        if not 0 < tools.timeout_ms <= tools.limits.max_timeout_ms:
            raise ValueError("tool timeout exceeds the installed tool policy")

    @property
    def execution_policy(self) -> RoleExecutionPolicy:
        return self._execution_policy

    def result_for(self, call_id: str) -> object | None:
        return self._results.get(call_id)

    @property
    def actual_agent_calls(self) -> int:
        return sum(result.adapter_invoked for result in self._results.values())

    def _context(self, role: RoleDefinition) -> RunContext:
        run_id, trace_id, incident_id = self.trace.context_ids
        return RunContext(
            run_id=run_id, trace_id=trace_id, incident_id=incident_id,
            state_version=self.state_session.current_state.state_version, role=role.role_id,
        )

    def _output_context(self) -> FullOutputContext:
        state = self.state_session.current_state
        context = FullOutputContext.model_validate(self.output_context(
            state, ExecutionCounts(
                retrieval_count=state.routing_metadata.retrieval_count,
                replan_count=state.routing_metadata.replan_count,
                agent_call_count=self.actual_agent_calls,
            ),
        ))
        if not isinstance(context.basis, StateOutputBasis):
            raise _StageFailure("STATE_OUTPUT_BASIS_REQUIRED")
        verify_state_binding(context.basis.state, state)
        return context

    async def _invoke(
        self,
        progress: _Progress,
        parent: ActionHandle,
        *,
        extra: dict[str, object],
        assessment_context: FullOutputContext | None = None,
    ) -> InferenceResult:
        progress.source_scope = None
        context = (FullOutputContext.model_validate(assessment_context)
                   if assessment_context is not None else self._output_context())
        if assessment_context is not None:
            if progress.role.role_id != "verification" or not isinstance(context.basis, StateOutputBasis):
                raise _StageFailure("ASSESSMENT_CONTEXT_SCOPE_MISMATCH")
            state = self.state_session.current_state
            verify_state_binding(context.basis.state, state)
            if context.counts != ExecutionCounts(retrieval_count=state.routing_metadata.retrieval_count,
                replan_count=state.routing_metadata.replan_count, agent_call_count=self.actual_agent_calls):
                raise _StageFailure("ASSESSMENT_CONTEXT_SCOPE_MISMATCH")
        if (
            self.actual_agent_calls >= context.policy.max_agent_calls
            or (self.max_agent_calls is not None and self.actual_agent_calls >= self.max_agent_calls)
        ):
            raise _StageFailure("AGENT_CALL_LIMIT", diagnostic="POLICY_REJECTED")
        role = progress.role
        projection = project_role_state(
            role, self.state_session.current_state, self.state_session.canonical_evidence,
        )
        source_material: object = {}
        if role.role_id in ("sop_context_retrieval", "planning"):
            selection = self._source_selection(context)
            executor = self._executor(progress, context=context)
            execution = await self._execute_tool(
                progress, executor,
                ToolRequest(
                    name=self.state_session.source_factory.declaration.name,
                    version=self.state_session.source_factory.declaration.version,
                    arguments_json=selection.model_dump_json(),
                ),
            )
            assert execution.result is not None
            material = SourceMaterial.model_validate(execution.result)
            if (
                material.selection != selection
                or material.policy != self.state_session.source_factory.policy
            ):
                raise _StageFailure("SOURCE_SCOPE_MISMATCH", diagnostic="POLICY_REJECTED")
            verify_state_binding(material.selection.state, self.state_session.current_state)
            progress.source_scope = material.selection
            source_material = material.model_dump(mode="json")
        call_id = self.new_call_id()
        if call_id in self._call_ids:
            raise _StageFailure("DUPLICATE_CALL_ID")
        self._call_ids.add(call_id)
        request = InferenceRequest(
            call_id=call_id, context=self._context(role), model=self.inference.model,
            settings=self.inference.settings, prompt=role.prompt,
            messages=(
                Message(
                    role="system", content=role.instructions + "\nResponse JSON Schema: " +
                    json.dumps(RoleResponse.model_json_schema(), sort_keys=True, separators=(",", ":")),
                ),
                Message(
                    role="user", content=json.dumps({
                        "projection": json.loads(projection.json_text),
                        "installed_actor": role_actor(role).model_dump(mode="json"),
                        "permitted_delta_operations": role.allowed_operations,
                        "source_material": source_material,
                        **extra,
                    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                ),
            ),
            allowed_tools=role.allowed_tools, timeout_ms=self.inference.timeout_ms,
        )
        progress.requests.append(request)
        capture = begin_inference(
            self.trace, request, role, self.state_session.current_state, parent,
        )
        try:
            # All awaited preparation and application ID/trace callbacks have finished.
            # A frozen installation must recheck immediately before provider dispatch.
            if self.before_inference is not None:
                self.before_inference()
            result = await self.port.invoke(request)
        except asyncio.CancelledError as cancelled:
            cancel_action(self.trace, capture.handle, "llm_call", cancelled)
            raise
        except Exception:  # noqa: BLE001 - retain safe outcome for injected application failures
            failure(self.trace, capture.handle, "llm_call", status="error", code="OPERATION_ERROR")
            raise _StageFailure("INFERENCE_DEPENDENCY_FAILURE", status="error") from None
        progress.results.append(result)
        self._results[result.call_id] = result
        capture.finish(self.trace, result)
        # Preserve actual inference accounting, but never consume a result after
        # an awaited provider or its capture callbacks changed the installation.
        if self.before_publication is not None:
            self.before_publication()
        if result.status != "completed":
            raise _StageFailure(
                result.error.code if result.error else "INFERENCE_FAILURE",
                status="error" if result.status == "provider_error" else result.status,
                diagnostic=result.error.code if result.error else "OPERATION_ERROR",
            )
        return result

    def _response(self, progress: _Progress, result: InferenceResult) -> RoleResponse:
        if result.completion_text is None:
            raise _StageFailure("MISSING_ROLE_RESPONSE")
        try:
            response = load_role_response(result.completion_text)
        except (ArtifactRejectedError, InvalidJsonError, ValueError):
            raise _StageFailure("INVALID_ROLE_RESPONSE") from None
        role = progress.role
        projection = project_role_state(
            role, self.state_session.current_state, self.state_session.canonical_evidence,
        )
        if (
            response.role_id != role.role_id or response.role_version != role.version
            or response.basis != projection.basis
        ):
            raise _StageFailure("ROLE_RESPONSE_SCOPE_MISMATCH")
        if len(response.proposals) > self.execution_policy.max_proposals_per_response:
            raise _StageFailure("ROLE_PROPOSAL_LIMIT", diagnostic="POLICY_REJECTED")
        return response

    def _source_selection(self, context: FullOutputContext) -> SourceSelection:
        assert isinstance(context.basis, StateOutputBasis)
        return SourceSelection(
            schema_id="state_source_selection", schema_version="1.0.0",
            state=context.basis.state, evaluations=context.sop_evaluations,
            contexts=context.dt_contexts,
        )

    def _executor(
        self, progress: _Progress, *, context: FullOutputContext | None = None,
    ) -> ToolExecutor:
        registry = self.tools.registry
        if progress.role.role_id in ("sop_context_retrieval", "planning"):
            selected = self._source_selection(context or self._output_context())
            registry = registry.extended((
                self.state_session.source_factory.definition(
                    self.state_session.current_state, selected,
                ),
            ))
        return ToolExecutor(
            registry,
            scope=ToolScope(
                context=self._context(progress.role), actor=actor_for(progress.role),
                basis=state_basis(self.state_session.current_state),
                policy=self.tools.policy, allowed_tools=progress.role.allowed_tools,
            ),
            permissions=self.tools.permissions, limits=self.tools.limits,
            session=self.trace, inference_results=self,
        )

    async def _execute_tool(
        self, progress: _Progress, executor: ToolExecutor, request: ToolRequest,
        *, requesting_call_id: str | None = None, ordinal: int | None = None,
    ) -> ToolExecution:
        if len(progress.tools) >= self.tools.limits.max_attempts:
            raise _StageFailure("TOOL_ATTEMPT_LIMIT", diagnostic="POLICY_REJECTED")
        progress.tool_requests.append(request)
        execution = await executor.execute(
            request, timeout_ms=self.tools.timeout_ms,
            requesting_call_id=requesting_call_id, request_ordinal=ordinal,
        )
        progress.tools.append(execution)
        if execution.status != "succeeded":
            raise _StageFailure(
                execution.error_code or "TOOL_FAILURE", status=execution.status,
                diagnostic=(
                    "TIMEOUT" if execution.status == "timeout" else
                    "OPERATION_ERROR" if execution.status == "error" else "POLICY_REJECTED"
                ),
            )
        return execution

    async def _run_stage(self, progress: _Progress) -> FullStructuredOutput | None:
        handle = begin_role(self.trace, progress.role, self.state_session.current_state)
        progress.status = "succeeded"
        tool_rounds = 0
        returned_tools: list[dict[str, object]] = []
        executor: ToolExecutor | None = None
        try:
            for _ in range(self.execution_policy.max_rounds_per_role):
                result = await self._invoke(progress, handle, extra={"tool_results": returned_tools})
                if result.tool_requests:
                    if tool_rounds >= self.execution_policy.max_tool_rounds:
                        raise _StageFailure("TOOL_ROUND_LIMIT", diagnostic="POLICY_REJECTED")
                    tool_rounds += 1
                    if executor is None:
                        executor = self._executor(progress)
                    returned_tools = []
                    for ordinal, request in enumerate(result.tool_requests):
                        execution = await self._execute_tool(
                            progress, executor, request,
                            requesting_call_id=result.call_id, ordinal=ordinal,
                        )
                        returned_tools.append({
                            "requesting_call_id": result.call_id, "request_ordinal": ordinal,
                            "request": request.model_dump(mode="json"),
                            "result": (
                                execution.result.model_dump(mode="json")
                                if execution.result is not None else None
                            ),
                        })
                    continue
                response = self._response(progress, result)
                for proposal in response.proposals:
                    transition = begin_delta(
                        self.trace, proposal.delta, progress.role,
                        self.state_session.current_state, handle,
                    )
                    try:
                        accepted = self.state_session.accept(
                            proposal, progress.role, source_scope=progress.source_scope,
                        )
                    except asyncio.CancelledError as cancelled:
                        cancel_action(self.trace, transition, "state_transition", cancelled)
                        raise
                    except Exception:  # noqa: BLE001 - retain safe outcome for injected application failures
                        failure(
                            self.trace, transition, "state_transition",
                            code="STATE_TRANSITION_REJECTED",
                        )
                        raise _StageFailure("STATE_PROPOSAL_REJECTED") from None
                    progress.deltas.append(accepted.delta_id)
                    finish_delta(self.trace, transition, self.state_session.current_state)
                if progress.role.role_id == "planning" and response.output is None:
                    # Planning proposes through State first, then emits against a fresh binding.
                    continue
                finish_role(self.trace, handle)
                return response.output
            raise _StageFailure("ROLE_ROUND_LIMIT", diagnostic="POLICY_REJECTED")
        except asyncio.CancelledError as cancelled:
            progress.status, progress.error_code = "cancelled", "CANCELLED"
            cancel_action(self.trace, handle, "role_action", cancelled)
            raise
        except _StageFailure as exc:
            progress.status, progress.error_code = exc.status, exc.code
            failure(self.trace, handle, "role_action", status=exc.status, code=exc.diagnostic)
            raise
        except Exception:  # noqa: BLE001 - retain safe outcome for injected application failures
            progress.status, progress.error_code = "error", "ROLE_DEPENDENCY_FAILURE"
            failure(self.trace, handle, "role_action", status="error", code="OPERATION_ERROR")
            raise _StageFailure("ROLE_DEPENDENCY_FAILURE", status="error") from None

    @property
    def acceptance_context(self) -> FullOutputContext | None:
        """Exact assessment-entry observation, not a later verifier projection selection."""
        return (FullOutputContext.model_validate(self._acceptance_context)
                if self._acceptance_context is not None else None)

    async def _verify(self, candidate: FullStructuredOutput, progress: _Progress) -> None:
        self._acceptance_context = None
        reference = InputRef(
            input_id="output-" + progress.role.role_id, representation="structured_output",
        )
        state = self.state_session.current_state
        handle = begin_role(self.trace, progress.role, state, candidate=reference)
        progress.status = "succeeded"
        capture: AcceptanceCapture | None = None
        role_finished = False
        try:
            context = self._output_context()
            self._acceptance_context = FullOutputContext.model_validate(context)
            capture = AcceptanceCapture(self.trace, state, reference, handle)
            assessor = _VerificationAssessor(self, progress, handle, capture, context)
            result = await assess_full_output(
                candidate, context, retained_state=state,
                source_reader=self.state_session.source_reader, assessor=assessor,
                recorder=capture, context_service=self.state_session.context_service,
                evaluation_owner=self.state_session.source_factory.evaluation_owner,
            )
            if self.before_publication is not None:
                self.before_publication()
            self._acceptance = result
            if result.outcome == "failed":
                progress.status, progress.error_code = "error", "ACCEPTANCE_DEPENDENCY_FAILURE"
                failure(self.trace, handle, "role_action", status="error", code="OPERATION_ERROR")
            else:
                finish_role(self.trace, handle, reference)
            role_finished = True
            capture.terminal(
                accepted=result.output is not None, before_publish=self.before_publication,
            )
        except asyncio.CancelledError as cancelled:
            self._acceptance = capture.result if capture is not None else None
            if self.before_publication is not None and (
                self._acceptance is not None
                and self._acceptance.outcome not in ("failed", "cancelled")
            ):
                self._acceptance = None
            progress.status, progress.error_code = "cancelled", "CANCELLED"
            if not role_finished:
                cancel_action(self.trace, handle, "role_action", cancelled)
            raise
        except Exception:  # noqa: BLE001 - retain safe outcome for injected application failures
            self._acceptance = None
            progress.status, progress.error_code = "error", "ACCEPTANCE_DEPENDENCY_FAILURE"
            if not role_finished:
                failure(self.trace, handle, "role_action", status="error", code="OPERATION_ERROR")
            raise _StageFailure("ACCEPTANCE_DEPENDENCY_FAILURE", status="error") from None


class _VerificationAssessor:
    """The fifth role IS the independent assessor, not a separate self-approval call."""

    def __init__(
        self, workflow: RoleExecutor, progress: _Progress, parent: ActionHandle,
        capture: AcceptanceCapture, context: FullOutputContext,
    ) -> None:
        self.context = FullOutputContext.model_validate(context)
        self.workflow, self.progress, self.parent, self.capture = (
            workflow, progress, parent, capture,
        )

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        timeout = self.workflow.assessor_timeout_ms
        if timeout is None:
            return await self._assess(claims)
        async with asyncio.timeout(timeout / 1000):
            return await self._assess(claims)

    async def _assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        self.capture.begin_verification()
        material: list[dict[str, object]] = [
            {
                "claim_id": claim.claim_id, "statement": claim.statement,
                "original": claim.original.model_dump(mode="json"),
                "evidence": [record.model_dump(mode="json") for record in claim.evidence],
                "sops": [sop.model_dump(mode="json") for sop in claim.sops],
                "contexts": [context.model_dump(mode="json") for context in claim.contexts],
            }
            for claim in claims
        ]
        result = await self.workflow._invoke(
            self.progress, self.parent, extra={"material_claims": material}, assessment_context=self.context,
        )
        response = self.workflow._response(self.progress, result)
        return [judgment.model_dump(mode="json") for judgment in response.judgments]


class FixedWorkflow(RoleExecutor):
    def __init__(
        self, state_session: RoleStateSession, *, inference: WorkflowInference,
        policy: FixedWorkflowPolicy, port: InferencePort, trace: TraceSession,
        tools: WorkflowTools,
        output_context: Callable[[IncidentState, ExecutionCounts], FullOutputContext],
        new_call_id: Callable[[], str], recorder: WorkflowRecorder,
        assessor_timeout_ms: int | None = None,
        before_inference: Callable[[], None] | None = None,
        before_publication: Callable[[], None] | None = None,
    ) -> None:
        self.policy = FixedWorkflowPolicy.model_validate(policy)
        self.recorder = recorder
        self.result: FixedWorkflowResult | None = None
        super().__init__(
            state_session, inference=inference, policy=self.policy, port=port, trace=trace,
            tools=tools, output_context=output_context, new_call_id=new_call_id,
            assessor_timeout_ms=assessor_timeout_ms, before_inference=before_inference,
            before_publication=before_publication,
        )

    @property
    def execution_policy(self) -> RoleExecutionPolicy:
        return self.policy

    async def run(self) -> FixedWorkflowResult:
        self.state_session.begin(ROLE_SET[0])
        try:
            candidate: FullStructuredOutput | None = None
            async def stage(role_id: RoleId) -> None:
                nonlocal candidate
                progress = next(p for p in self._progress if p.role.role_id == role_id)
                if role_id == "verification":
                    assert candidate is not None
                    await self._verify(candidate, progress)
                else:
                    candidate = await self._run_stage(progress) or candidate

            await drive_fixed_roles(stage)
            status: Literal["completed", "failed", "cancelled"] = (
                "failed" if self._acceptance is None or self._acceptance.outcome == "failed"
                else "completed"
            )
        except asyncio.CancelledError as cancelled:
            try:
                result = self._snapshot("cancelled")
                self.result = result
                self.recorder.record(result)
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve original cancellation
                cancelled.add_note("fixed workflow cancellation recording failed")
            raise
        except _StageFailure:
            status = "failed"
        except Exception:  # noqa: BLE001 - sanitize independently installed dependency failures
            status = "failed"
            self._acceptance = None
        result = self._snapshot(status)
        self.recorder.record(result)
        self.result = result
        return result

    def _snapshot(
        self, status: Literal["completed", "failed", "cancelled"],
    ) -> FixedWorkflowResult:
        return FixedWorkflowResult(
            status, self.policy, ROLE_SET, self.state_session.source_factory.policy,
            tuple(progress.outcome() for progress in self._progress),
            self.state_session.history, self._acceptance, self.trace.snapshot(),
        )
