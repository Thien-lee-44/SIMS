"""Run and check the five roles used by the fixed and adaptive workflows."""


import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol, get_args

from incident_platform.agents.fixed_schedule import drive_fixed_roles
from incident_platform.agents.record_actions import (
    AcceptanceTrace,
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
from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
    RoleId,
)
from incident_platform.agents.role_input import build_role_input
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import (
    SOURCE_SCOPE_MISMATCH,
    AcceptedRoleHistory,
    RoleStateSession,
    role_actor,
)
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.reply_check_codes import ACCEPTANCE_DEPENDENCY_FAILURE
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    ROLE_INPUT_FIELD,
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
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    AcceptanceResult,
    assess_full_output,
)
from incident_platform.output.full_model import FullRecord, FullStructuredOutput, StateOutputBasis
from incident_platform.output.full_validator import FullOutputContext, VerificationClaim
from incident_platform.output.operator_response import operator_response_instructions
from incident_platform.output.policy import ExecutionCounts
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.model import IncidentState
from incident_platform.tools.checked_state_sources import (
    SourceMaterial,
    SourceMaterialPolicy,
    SourceSelection,
)
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import (
    TOOL_CALL_SUCCEEDED,
    TOOL_CALL_TIMED_OUT,
    ToolExecution,
    ToolLimits,
    ToolPermissions,
    ToolScope,
)
from incident_platform.tracing.errors import (
    ACTION_CANCELLED_CODE,
    ACTION_TIMEOUT_CODE,
    INVALID_RESULT,
    OPERATION_ERROR,
    POLICY_REJECTED,
    STATE_TRANSITION_REJECTED,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_ERROR,
    ActionIssueCode,
    InputRef,
    ToolPolicy,
    _TraceRecord,
)
from incident_platform.tracing.session import ActionHandle, TraceSession


class RoleExecutionPolicy(FullRecord):
    """Set role limits and take the policy from the workflow."""

    max_rounds_per_role: PositiveInt
    max_tool_rounds: NonNegativeInt
    max_proposals_per_response: NonNegativeInt


FixedPolicyId = Literal["run_roles_in_fixed_order"]
RUN_ROLES_IN_FIXED_ORDER: Final = get_args(FixedPolicyId)[0]


class FixedWorkflowPolicy(RoleExecutionPolicy):
    policy_id: FixedPolicyId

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


ROLE_STEP_SUCCEEDED: Final = "succeeded"
ROLE_STEP_REJECTED: Final = "rejected"
ROLE_STEP_TIMED_OUT: Final = "timeout"
ROLE_STEP_ERROR: Final = "error"
ROLE_STEP_NOT_STARTED: Final = "not_started"


ROLE_STEP_CANCELLED: Final = "cancelled"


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
class RoleProgress:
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


WORKFLOW_COMPLETED: Final = "completed"
WORKFLOW_FAILED: Final = "failed"
WORKFLOW_CANCELLED: Final = "cancelled"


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
    """Save every started workflow, including failures and cancellation."""

    def record(self, result: FixedWorkflowResult) -> None: ...


class RoleRunError(Exception):
    def __init__(
        self, code: str, *, status: StageStatus = ROLE_STEP_REJECTED,
        trace_code: ActionIssueCode = INVALID_RESULT,
    ) -> None:
        super().__init__(code)
        self.code, self.status, self.trace_code = code, status, trace_code


class RoleExecutor:
    """Run roles and check their answers for the fixed and adaptive workflows."""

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
        keep_settings: bool = False,
    ) -> None:
        self.state_session = state_session
        self.inference = WorkflowInference.model_validate(inference)
        self.execution_policy = RoleExecutionPolicy.model_validate(policy.model_dump(include={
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
        self._results: dict[str, InferenceResult] = {}
        self._call_ids: set[str] = set()
        self.acceptance: AcceptanceResult | None = None
        self._acceptance_context: FullOutputContext | None = None
        state = self.state_session.current_state
        if (state.run_id, state.incident_id) != (trace.context_ids[0], trace.context_ids[2]):
            raise ValueError("workflow State differs from the installed trace scope")
        if not 0 < tools.timeout_ms <= tools.limits.max_timeout_ms:
            raise ValueError("tool timeout exceeds the installed tool policy")

        self._keep_settings = keep_settings

    _settings_fields = frozenset({
        "state_session", "inference", "execution_policy", "port", "trace", "tools",
        "output_context", "new_call_id", "before_inference", "assessor_timeout_ms",
        "max_agent_calls", "before_publication",
    })

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_keep_settings", False) and name in self._settings_fields:
            raise AttributeError("checked role settings cannot be replaced")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_keep_settings", False) and name in self._settings_fields:
            raise AttributeError("checked role settings cannot be removed")
        super().__delattr__(name)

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

    def build_output_context(self) -> FullOutputContext:
        state = self.state_session.current_state
        context = FullOutputContext.model_validate(self.output_context(
            state, ExecutionCounts(
                retrieval_count=state.routing_metadata.retrieval_count,
                replan_count=state.routing_metadata.replan_count,
                agent_call_count=self.actual_agent_calls,
            ),
        ))
        if not isinstance(context.basis, StateOutputBasis):
            raise RoleRunError("STATE_OUTPUT_BASIS_REQUIRED")
        verify_state_binding(context.basis.state, state)
        return context

    async def _build_request(
        self,
        progress: RoleProgress,
        *,
        extra: dict[str, object],
        assessment_context: FullOutputContext | None = None,
    ) -> InferenceRequest:
        progress.source_scope = None
        context = (FullOutputContext.model_validate(assessment_context)
                   if assessment_context is not None else self.build_output_context())
        if assessment_context is not None:
            if progress.role.role_id != ROLE_VERIFICATION or not isinstance(context.basis, StateOutputBasis):
                raise RoleRunError("ASSESSMENT_CONTEXT_SCOPE_MISMATCH")
            state = self.state_session.current_state
            verify_state_binding(context.basis.state, state)
            if context.counts != ExecutionCounts(retrieval_count=state.routing_metadata.retrieval_count,
                replan_count=state.routing_metadata.replan_count, agent_call_count=self.actual_agent_calls):
                raise RoleRunError("ASSESSMENT_CONTEXT_SCOPE_MISMATCH")
        if (
            self.actual_agent_calls >= context.policy.max_agent_calls
            or (self.max_agent_calls is not None and self.actual_agent_calls >= self.max_agent_calls)
        ):
            raise RoleRunError("AGENT_CALL_LIMIT", trace_code=POLICY_REJECTED)
        role = progress.role
        role_input = build_role_input(
            role, self.state_session.current_state, self.state_session.stored_evidence,
        )
        source_material: object = {}
        if role.role_id in (ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING):
            selection = self._source_selection(context)
            executor = self._executor(progress, context=context)
            execution = await self._execute_tool(
                progress, executor,
                ToolRequest(
                    name=self.state_session.source_factory.declaration.name,
                    source_kind=self.state_session.source_factory.declaration.source_kind,
                    arguments_json=selection.model_dump_json(),
                ),
            )
            assert execution.result is not None
            material = SourceMaterial.model_validate(execution.result)
            if (
                material.selection != selection
                or material.policy != self.state_session.source_factory.policy
            ):
                raise RoleRunError(SOURCE_SCOPE_MISMATCH, trace_code=POLICY_REJECTED)
            verify_state_binding(material.selection.state, self.state_session.current_state)
            progress.source_scope = material.selection
            source_material = material.model_dump(mode="json")
        call_id = self.new_call_id()
        if call_id in self._call_ids:
            raise RoleRunError("DUPLICATE_CALL_ID")
        self._call_ids.add(call_id)
        return InferenceRequest(
            call_id=call_id, context=self._context(role), model=self.inference.model,
            settings=self.inference.settings, prompt=role.prompt,
            messages=(
                Message(
                    role="system", content=operator_response_instructions(role.instructions, role.role_id, role_input.json_text) + "\nResponse JSON Schema: " +
                    json.dumps(RoleResponse.model_json_schema(), sort_keys=True, separators=(",", ":")),
                ),
                Message(
                    role="user", content=json.dumps({
                        ROLE_INPUT_FIELD: json.loads(role_input.json_text),
                        "installed_actor": role_actor(role).model_dump(mode="json"),
                        "permitted_delta_operations": role.allowed_operations,
                        "source_material": source_material,
                        **extra,
                    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                ),
            ),
            allowed_tools=role.allowed_tools, timeout_ms=self.inference.timeout_ms,
        )

    async def _invoke(
        self,
        progress: RoleProgress,
        parent: ActionHandle,
        *,
        extra: dict[str, object],
        assessment_context: FullOutputContext | None = None,
    ) -> InferenceResult:
        request = await self._build_request(progress, extra=extra, assessment_context=assessment_context)
        role = progress.role
        progress.requests.append(request)
        recording = begin_inference(
            self.trace, request, role, self.state_session.current_state, parent,
        )
        try:
            # ID and trace callbacks may change settings before the call starts.
            if self.before_inference is not None:
                self.before_inference()
            result = await self.port.invoke(request)
        except asyncio.CancelledError as cancelled:
            cancel_action(self.trace, recording.handle, "llm_call", cancelled)
            raise
        # Report the inference error without details from the installed service.
        except Exception:  # noqa: BLE001
            failure(self.trace, recording.handle, "llm_call", status=TRACE_ACTION_ERROR, code=OPERATION_ERROR)
            raise RoleRunError("INFERENCE_DEPENDENCY_FAILURE", status="error") from None
        progress.results.append(result)
        self._results[result.call_id] = result
        recording.finish(self.trace, result)
        # Count the model call. Do not use a result after
        # an awaited provider or its recording callbacks changed the installation.
        if self.before_publication is not None:
            self.before_publication()
        if result.status != CALL_COMPLETED:
            raise RoleRunError(
                result.error.code if result.error else "INFERENCE_FAILURE",
                status="error" if result.status == CALL_PROVIDER_ERROR else result.status,
                trace_code=result.error.code if result.error else OPERATION_ERROR,
            )
        return result

    def _response(self, progress: RoleProgress, result: InferenceResult) -> RoleResponse:
        if result.completion_text is None:
            raise RoleRunError("MISSING_ROLE_RESPONSE")
        try:
            response = load_role_response(result.completion_text)
        except (ArtifactRejectedError, InvalidJsonError, ValueError):
            raise RoleRunError("INVALID_ROLE_RESPONSE") from None
        role = progress.role
        role_input = build_role_input(
            role, self.state_session.current_state, self.state_session.stored_evidence,
        )
        if (
            response.role_id != role.role_id or response.role_profile != role.version
            or response.basis != role_input.basis
        ):
            raise RoleRunError("ROLE_RESPONSE_SCOPE_MISMATCH")
        if len(response.proposals) > self.execution_policy.max_proposals_per_response:
            raise RoleRunError("ROLE_PROPOSAL_LIMIT", trace_code=POLICY_REJECTED)
        return response

    def _source_selection(self, context: FullOutputContext) -> SourceSelection:
        assert isinstance(context.basis, StateOutputBasis)
        return SourceSelection(
            schema_id="state_source_selection",
            state=context.basis.state, evaluations=context.sop_evaluations,
            contexts=context.dt_contexts,
        )

    def _executor(
        self, progress: RoleProgress, *, context: FullOutputContext | None = None,
    ) -> ToolExecutor:
        registry = self.tools.registry
        if progress.role.role_id in (ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING):
            selected = self._source_selection(context or self.build_output_context())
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
        self, progress: RoleProgress, executor: ToolExecutor, request: ToolRequest,
        *, requesting_call_id: str | None = None, ordinal: int | None = None,
    ) -> ToolExecution:
        if len(progress.tools) >= self.tools.limits.max_attempts:
            raise RoleRunError("TOOL_ATTEMPT_LIMIT", trace_code=POLICY_REJECTED)
        progress.tool_requests.append(request)
        execution = await executor.execute(
            request, timeout_ms=self.tools.timeout_ms,
            requesting_call_id=requesting_call_id, request_ordinal=ordinal,
        )
        progress.tools.append(execution)
        if execution.status != TOOL_CALL_SUCCEEDED:
            raise RoleRunError(
                execution.error_code or "TOOL_FAILURE", status=execution.status,
                trace_code=(
                    ACTION_TIMEOUT_CODE if execution.status == TOOL_CALL_TIMED_OUT else
                    OPERATION_ERROR if execution.status == "error" else POLICY_REJECTED
                ),
            )
        return execution

    async def run_role(self, progress: RoleProgress) -> FullStructuredOutput | None:
        handle = begin_role(self.trace, progress.role, self.state_session.current_state)
        progress.status = ROLE_STEP_SUCCEEDED
        tool_rounds = 0
        returned_tools: list[dict[str, object]] = []
        executor: ToolExecutor | None = None
        try:
            for _ in range(self.execution_policy.max_rounds_per_role):
                result = await self._invoke(progress, handle, extra={"tool_results": returned_tools})
                if result.tool_requests:
                    if tool_rounds >= self.execution_policy.max_tool_rounds:
                        raise RoleRunError("TOOL_ROUND_LIMIT", trace_code=POLICY_REJECTED)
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
                    # Record the failed state change without details from the installed service.
                    except Exception:  # noqa: BLE001
                        failure(
                            self.trace, transition, "state_transition",
                            code=STATE_TRANSITION_REJECTED,
                        )
                        raise RoleRunError("STATE_PROPOSAL_REJECTED") from None
                    progress.deltas.append(accepted.delta_id)
                    finish_delta(self.trace, transition, self.state_session.current_state)
                if progress.role.role_id == ROLE_PLANNING and response.output is None:
                    # Planning proposes through State first, then builds the reply from the updated state.
                    continue
                finish_role(self.trace, handle)
                return response.output
            raise RoleRunError("ROLE_ROUND_LIMIT", trace_code=POLICY_REJECTED)
        except asyncio.CancelledError as cancelled:
            progress.status, progress.error_code = ROLE_STEP_CANCELLED, ACTION_CANCELLED_CODE
            cancel_action(self.trace, handle, "role_action", cancelled)
            raise
        except RoleRunError as exc:
            progress.status, progress.error_code = exc.status, exc.code
            failure(self.trace, handle, "role_action", status=exc.status, code=exc.trace_code)
            raise
        # Record a role failure without details from the installed service.
        except Exception:  # noqa: BLE001
            progress.status, progress.error_code = ROLE_STEP_ERROR, "ROLE_DEPENDENCY_FAILURE"
            failure(self.trace, handle, "role_action", status=TRACE_ACTION_ERROR, code=OPERATION_ERROR)
            raise RoleRunError("ROLE_DEPENDENCY_FAILURE", status="error") from None

    @property
    def acceptance_context(self) -> FullOutputContext | None:
        """Exact assessment-entry observation, not a inputs selected by the verifier later."""
        return (FullOutputContext.model_validate(self._acceptance_context)
                if self._acceptance_context is not None else None)

    async def verify(self, candidate: FullStructuredOutput, progress: RoleProgress) -> None:
        self._acceptance_context = None
        reference = InputRef(
            input_id="output-" + progress.role.role_id, representation="structured_output",
        )
        state = self.state_session.current_state
        handle = begin_role(self.trace, progress.role, state, candidate=reference)
        progress.status = ROLE_STEP_SUCCEEDED
        recording: AcceptanceTrace | None = None
        role_finished = False
        try:
            context = self.build_output_context()
            self._acceptance_context = FullOutputContext.model_validate(context)
            recording = AcceptanceTrace(self.trace, state, reference, handle, context.policy)
            assessor = _VerificationAssessor(self, progress, handle, recording, context)
            result = await assess_full_output(
                candidate, context, saved_state=state,
                source_reader=self.state_session.source_reader, assessor=assessor,
                recorder=recording, context_service=self.state_session.context_service,
                evaluation_reader=self.state_session.source_factory.evaluation_reader,
            )
            if self.before_publication is not None:
                self.before_publication()
            self.acceptance = result
            if result.outcome == ACCEPTANCE_FAILED:
                progress.status, progress.error_code = ROLE_STEP_ERROR, ACCEPTANCE_DEPENDENCY_FAILURE
                failure(self.trace, handle, "role_action", status=TRACE_ACTION_ERROR, code=OPERATION_ERROR)
            else:
                finish_role(self.trace, handle, reference)
            role_finished = True
            recording.record_output_decision(
                accepted=result.output is not None, before_publish=self.before_publication,
            )
        except asyncio.CancelledError as cancelled:
            self.acceptance = recording.result if recording is not None else None
            if self.before_publication is not None and (
                self.acceptance is not None
                and self.acceptance.outcome not in (ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED)
            ):
                self.acceptance = None
            progress.status, progress.error_code = ROLE_STEP_CANCELLED, ACTION_CANCELLED_CODE
            if not role_finished:
                cancel_action(self.trace, handle, "role_action", cancelled)
            raise
        # Clear the accepted result if the service that checks it fails.
        except Exception:  # noqa: BLE001
            self.acceptance = None
            progress.status, progress.error_code = ROLE_STEP_ERROR, ACCEPTANCE_DEPENDENCY_FAILURE
            if not role_finished:
                failure(self.trace, handle, "role_action", status=TRACE_ACTION_ERROR, code=OPERATION_ERROR)
            raise RoleRunError(ACCEPTANCE_DEPENDENCY_FAILURE, status="error") from None


class _VerificationAssessor:
    """The fifth role IS the independent assessor, not a separate self-approval call."""

    def __init__(
        self, workflow: RoleExecutor, progress: RoleProgress, parent: ActionHandle,
        recording: AcceptanceTrace, context: FullOutputContext,
    ) -> None:
        self.context = FullOutputContext.model_validate(context)
        self.workflow, self.progress, self.parent, self.recording = (
            workflow, progress, parent, recording,
        )

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        timeout = self.workflow.assessor_timeout_ms
        if timeout is None:
            return await self._assess(claims)
        async with asyncio.timeout(timeout / 1000):
            return await self._assess(claims)

    async def _assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        self.recording.begin_verification()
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
        return [claim_check.model_dump(mode="json") for claim_check in response.claim_checks]


class FixedWorkflow:
    """Run the same five roles in order for every B3 attempt."""

    def __init__(
        self, executor: RoleExecutor, *, policy: FixedWorkflowPolicy, recorder: WorkflowRecorder,
        check_result: Callable[[], None] | None = None,
    ) -> None:
        self._executor = executor
        self._policy = FixedWorkflowPolicy.model_validate(policy)
        if executor.execution_policy.model_dump() != self._policy.model_dump(
            include=set(RoleExecutionPolicy.model_fields),
        ):
            raise ValueError("role limits differ from the fixed workflow policy")
        self._recorder = recorder
        self._check_result = check_result
        self.result: FixedWorkflowResult | None = None
        self._stages = {role.role_id: RoleProgress(role) for role in ROLE_SET}

    @property
    def executor(self) -> RoleExecutor:
        return self._executor

    @property
    def policy(self) -> FixedWorkflowPolicy:
        return self._policy

    @property
    def recorder(self) -> WorkflowRecorder:
        return self._recorder

    async def run(self) -> FixedWorkflowResult:
        executor = self.executor
        executor.state_session.begin(ROLE_SET[0])
        try:
            candidate: FullStructuredOutput | None = None

            async def stage(role_id: RoleId) -> None:
                nonlocal candidate
                progress = self._stages[role_id]
                if role_id == ROLE_VERIFICATION:
                    assert candidate is not None
                    await executor.verify(candidate, progress)
                else:
                    candidate = await executor.run_role(progress) or candidate

            await drive_fixed_roles(stage)
            status: Literal["completed", "failed", "cancelled"] = (
                WORKFLOW_FAILED if executor.acceptance is None or executor.acceptance.outcome == ACCEPTANCE_FAILED
                else WORKFLOW_COMPLETED
            )
        except asyncio.CancelledError as cancelled:
            try:
                result = self.build_workflow_result(WORKFLOW_CANCELLED)
                self.result = result
                self.recorder.record(result)
            # Let the cancellation reach the caller if recording it fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                cancelled.add_note("fixed workflow cancellation recording failed")
            raise
        except RoleRunError:
            status = WORKFLOW_FAILED
        # Return a failed run without details from the installed service.
        except Exception:  # noqa: BLE001
            status = WORKFLOW_FAILED
            executor.acceptance = None

        if status == WORKFLOW_COMPLETED and self._check_result is not None:
            try:
                self._check_result()
            # Stop publication if the settings used for the result changed.
            except Exception:  # noqa: BLE001
                status = WORKFLOW_FAILED
                executor.acceptance = None
                verification = self._stages[ROLE_VERIFICATION]
                verification.status = "error"
                verification.error_code = ACCEPTANCE_DEPENDENCY_FAILURE
        result = self.build_workflow_result(status)
        self.recorder.record(result)
        self.result = result
        return result

    def build_workflow_result(
        self, status: Literal["completed", "failed", "cancelled"],
    ) -> FixedWorkflowResult:
        executor = self.executor
        return FixedWorkflowResult(
            status, self.policy, ROLE_SET, executor.state_session.source_factory.policy,
            tuple(progress.outcome() for progress in self._stages.values()),
            executor.state_session.history, executor.acceptance, executor.trace.read_trace(),
        )
