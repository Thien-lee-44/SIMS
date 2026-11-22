"""Exact original action inventory joins, without semantic reassessment or recovery."""

from hashlib import sha256
from typing import Literal

from incident_platform.experiments.benchmark_artifacts import (
    BenchmarkAttempt,
    check_completed_outcome,
)
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    FixedRoleConfigurationV6,
    exact,
)
from incident_platform.experiments.benchmark_usage import benchmark_usage
from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.tracing.inference import _observation, _request_observation
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    ComponentActor,
    FinishedEvent,
    InputRef,
    LlmOperation,
    LlmResult,
    RawEvidenceBasis,
    RoleOperation,
    RoleResult,
    StartedEvent,
    StateBasis,
    StateOperation,
    TerminalOperation,
    TerminalResult,
    ToolOperation,
    ToolResult,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)


def _check_role_observations(
    config: ExperimentConfigV6,
    events: tuple[StartedEvent | FinishedEvent, ...],
    *,
    completed: bool,
) -> None:
    starts = [
        event
        for event in events
        if isinstance(event, StartedEvent)
        and isinstance(event.details.operation, RoleOperation)
    ]
    if not isinstance(config.configuration_specific, FixedRoleConfigurationV6):
        if starts:
            raise ExportIntegrityError("single-agent attempt acquired fixed-role actions")
        return

    expected = config.configuration_specific.profile.roles
    if len(starts) > len(expected):
        raise ExportIntegrityError("fixed-role action coverage differs from frozen schedule")
    if completed and len(starts) != len(expected):
        raise ExportIntegrityError("fixed-role action coverage differs from frozen schedule")
    finishes = {
        event.action_id: event
        for event in events
        if isinstance(event, FinishedEvent)
    }
    observed_agents = {
        (actor.role.role_id, actor.role.role_version, actor.agent_id)
        for event in events
        if isinstance(event, StartedEvent)
        and isinstance(event.details.operation, LlmOperation)
        and isinstance((actor := event.actor), AgentActor)
        and actor.role is not None
    }
    for ordinal, started in enumerate(starts):
        operation = started.details.operation
        actor = started.actor
        assert isinstance(operation, RoleOperation)
        role = expected[ordinal]
        if (
            not isinstance(actor, AgentActor)
            or operation.role.role_id != role.role_id
            or operation.role.role_version != role.version
            or actor.role != operation.role
            or operation.agent_id != actor.agent_id
            or (role.role_id, role.version, actor.agent_id) not in observed_agents
        ):
            raise ExportIntegrityError("fixed-role trace differs from frozen role identity/order")
        ending = finishes.get(started.action_id)
        if completed and (
            ending is None
            or ending.details.status != "succeeded"
            or not isinstance(ending.details.result, RoleResult)
        ):
            raise ExportIntegrityError("completed fixed-role action lacks its finished capture")


def check_execution_resources(config: ExperimentConfigV6, execution: CommonExecutionRecordV2) -> None:
    if len(execution.requests) > config.common_factors.resources.max_calls:
        raise ExportIntegrityError("original dispatch reservations exceed effective global bounds")
    effective = config.common_factors.inference.settings.model_copy(update={"seed": config.randomness.requested_seed})
    for request in execution.requests:
        if (exact(request.model) != exact(config.common_factors.model) or exact(request.settings) != exact(effective)
            or request.timeout_ms != config.common_factors.inference.timeout_ms):
            raise ExportIntegrityError("actual original call differs from shared effective model/settings/timeout")
        if config.configuration == "B1" and request.context.state_version is not None:
            raise ExportIntegrityError("raw B1 acquired hidden State")
        if isinstance(config.configuration_specific, FixedRoleConfigurationV6):
            role = next((role for role in config.configuration_specific.profile.roles if role.role_id == request.context.role), None)
            if role is None or request.prompt != role.prompt or request.allowed_tools != role.allowed_tools:
                raise ExportIntegrityError("actual role differs from installed prompt/tool subset")
        elif request.call_id != execution.verifier_call_id:
            specific = config.configuration_specific.resources
            if request.context.role is not None or request.prompt != specific.prompt or request.allowed_tools != tuple(tool.declaration for tool in specific.tools):
                raise ExportIntegrityError("actual single-agent prompt/tool catalog differs")


def _check_tool_observations(
    config: ExperimentConfigV6,
    execution: CommonExecutionRecordV2,
    events: tuple[StartedEvent | FinishedEvent, ...],
    *,
    completed: bool,
) -> None:
    starts = [
        event
        for event in events
        if isinstance(event, StartedEvent)
        and isinstance(event.details.operation, ToolOperation)
    ]
    if len(execution.tools) > len(starts) or completed and len(execution.tools) != len(starts):
        raise ExportIntegrityError("actual handler/trace cardinality differs")
    calls = {call.call_id: call for call in execution.calls}
    finishes = {
        event.action_id: event
        for event in events
        if isinstance(event, FinishedEvent)
    }
    for tool, started in zip(execution.tools, starts, strict=False):
        operation = started.details.operation
        assert isinstance(operation, ToolOperation)
        if tool.action_id != started.action_id or operation.policy != config.common_factors.resources.tool_policy:
            raise ExportIntegrityError("tool differs from original action/policy")
        requesting_call = calls.get(operation.requesting_call_id or "")
        ordinal = operation.request_ordinal
        if requesting_call is None or ordinal is None or ordinal >= len(requesting_call.tool_requests):
            raise ExportIntegrityError("tool lacks its actual model-selected request")
        proposal = requesting_call.tool_requests[ordinal]
        if (proposal.name, proposal.version) != (operation.tool.name, operation.tool.version):
            raise ExportIntegrityError("tool declaration differs from actual provider selection")
        ending = finishes.get(started.action_id)
        if ending is None or ending.details.status != tool.status:
            raise ExportIntegrityError("observed tool lacks its exact result status capture")
        result = ending.details.result
        if tool.status == "succeeded":
            if not isinstance(result, ToolResult):
                raise ExportIntegrityError("successful tool lacks its actual result capture")
            output = result.output.reference if isinstance(result.output, AvailableInput) else None
            if result.handler_invoked != tool.handler_invoked or output != tool.result_ref:
                raise ExportIntegrityError("tool result metadata differs from trace")
            continue
        reason = {
            "rejected": "rejected-before-result",
            "error": "operation-error",
            "timeout": "timeout",
            "cancelled": "cancelled",
        }[tool.status]
        if (
            not isinstance(result, UnavailableResult)
            or result.kind != "tool_call"
            or result.reason != reason
            or tuple(item.code for item in ending.details.diagnostics) != (tool.error_code,)
            or tool.result_ref is not None
            or tool.status == "rejected" and tool.handler_invoked
        ):
            raise ExportIntegrityError(
                "unsuccessful tool differs from original unavailable result/diagnostic"
            )


def _check_acceptance_observations(
    execution: CommonExecutionRecordV2,
    events: tuple[StartedEvent | FinishedEvent, ...],
    *,
    completed: bool,
) -> None:
    selected = [
        event
        for event in events
        if isinstance(
            event.details.operation,
            ValidationOperation | VerificationOperation | TerminalOperation,
        )
    ]
    starts = [event for event in selected if isinstance(event, StartedEvent)]
    finishes = {
        event.action_id: event
        for event in selected
        if isinstance(event, FinishedEvent)
    }
    acceptance = execution.acceptance
    if execution.role_execution is not None:
        # The owned B3 journal, not the single-agent trace hook, retains the
        # validation/verification and final acceptance record. The execution2
        # reader already replays and reconciles that journal with acceptance.
        if selected:
            raise ExportIntegrityError("fixed-role journal acquired synthetic acceptance trace")
        return
    if acceptance is None:
        if any(
            isinstance(event.details.operation, TerminalOperation)
            for event in selected
        ):
            raise ExportIntegrityError("unobserved acceptance acquired terminal semantics")
        return
    if execution.planning_call_id is None:
        raise ExportIntegrityError("acceptance lacks its original planner identity")
    planner = next(
        (item for item in execution.call_prefix
         if item.request.call_id == execution.planning_call_id),
        None,
    )
    planner_scope = next(
        (item.scope for item in execution.payload_scopes
         if item.call_id == execution.planning_call_id),
        None,
    )
    if planner is None or planner_scope is None or (
        planner_scope.context.basis != acceptance.context.basis
    ):
        raise ExportIntegrityError("acceptance differs from the original planner scope")
    expected_basis = planner.scope.basis
    if isinstance(expected_basis, StateBasis):
        if (
            acceptance.context.basis.kind != "state"
            or acceptance.context.basis.state != expected_basis.state
        ):
            raise ExportIntegrityError("acceptance trace differs from original State")
    elif (
        not isinstance(expected_basis, RawEvidenceBasis)
        or acceptance.context.basis.kind != "raw_evidence"
        or expected_basis.input != AvailableInput(
            status="available",
            reference=InputRef(
                input_id=execution.planning_call_id, representation="inference_request"
            ),
        )
    ):
        raise ExportIntegrityError("acceptance trace differs from original raw input")
    candidate = InputRef(
        input_id="output-" + sha256(execution.planning_call_id.encode()).hexdigest(),
        representation="structured_output",
    )
    validation = [
        event
        for event in starts
        if isinstance(event.details.operation, ValidationOperation)
    ]
    verification = [
        event
        for event in starts
        if isinstance(event.details.operation, VerificationOperation)
    ]
    terminal = [
        event
        for event in starts
        if isinstance(event.details.operation, TerminalOperation)
    ]
    result = acceptance.result
    expected_terminal = result.outcome not in {"failed", "cancelled", "rejected"}
    if (
        len(validation) != 1
        or len(verification) > 1
        or len(terminal) > int(expected_terminal)
        or completed and len(terminal) != int(expected_terminal)
    ):
        raise ExportIntegrityError("acceptance action inventory differs from original observation")
    if (completed or result.verification is not None) and len(verification) != 1:
        raise ExportIntegrityError(
            "retained semantic verification requires its original trace"
        )
    if result.outcome == "rejected" and result.verification is None and verification:
        raise ExportIntegrityError("deterministically rejected output acquired semantic verification")
    expected_operations = (
        ValidationOperation(
            kind="validation",
            validator_id="common-output-validator",
            validator_version=acceptance.context.bundle.validator_version,
            candidate=candidate,
        ),
        VerificationOperation(
            kind="verification",
            verifier_id=acceptance.context.bundle.assessor.implementation_id,
            verifier_version=acceptance.context.bundle.assessor.implementation_version,
            candidate=candidate,
        ),
    )
    observed_operations = tuple(
        event.details.operation for event in (*validation, *verification)
    )
    if observed_operations != expected_operations[: len(observed_operations)]:
        raise ExportIntegrityError(
            "acceptance trace differs from installed validator/verifier"
        )
    if any(
        not isinstance(event.actor, ComponentActor)
        or event.actor.component_id != "common-output-acceptance"
        or event.basis != expected_basis
        or event.details.source_links
        or event.parent_action_id is not None
        or event.retry_of_action_id is not None
        for event in starts
    ):
        raise ExportIntegrityError(
            "acceptance trace acquired another actor or action lineage"
        )
    if any(event.basis != expected_basis for event in selected):
        raise ExportIntegrityError("acceptance action result rebased from original input")
    validation_end = finishes.get(validation[0].action_id)
    expected_validation = ValidationResult(
        kind="validation",
        observation="available",
        verdict=(
            "invalid"
            if result.outcome == "rejected" and result.verification is None
            else "valid"
        ),
        finding_action_ids=(),
    )
    if (completed or result.outcome == "rejected" or result.verification is not None) and (
        validation_end is None
        or validation_end.details.status != "succeeded"
        or validation_end.details.result != expected_validation
    ):
        raise ExportIntegrityError(
            "validation trace differs from original acceptance"
        )
    if verification and validation_end is not None and (
        validation_end.sequence >= verification[0].sequence
    ):
        raise ExportIntegrityError("verification did not follow completed validation")
    if verification and result.verification is not None:
        verification_end = finishes.get(verification[0].action_id)
        retained_verification = result.verification
        verdict: Literal["supported", "unsupported", "uncertain"]
        if (
            retained_verification.judgments
            and not retained_verification.violations
            and all(j.status == "supported" for j in retained_verification.judgments)
        ):
            verdict = "supported"
        elif any(j.status == "unsupported" for j in retained_verification.judgments):
            verdict = "unsupported"
        else:
            verdict = "uncertain"
        expected_verification = VerificationResult(
            kind="verification",
            observation="available",
            verdict=verdict,
            finding_action_ids=(),
        )
        if (
            verification_end is None
            or verification_end.details.status != "succeeded"
            or verification_end.details.result != expected_verification
        ):
            raise ExportIntegrityError(
                "verification trace differs from original acceptance"
            )
    elif result.outcome in {"failed", "cancelled"}:
        failed = verification[0] if verification else validation[0]
        failed_end = finishes.get(failed.action_id)
        expected_status = "cancelled" if result.outcome == "cancelled" else "error"
        expected_reason = "cancelled" if result.outcome == "cancelled" else "operation-error"
        expected_code = "CANCELLED" if result.outcome == "cancelled" else "OPERATION_ERROR"
        if (
            failed_end is None
            or failed_end.details.status != expected_status
            or not isinstance(failed_end.details.result, UnavailableResult)
            or failed_end.details.result.kind
            != ("verification" if verification else "validation")
            or failed_end.details.result.reason != expected_reason
            or tuple(item.code for item in failed_end.details.diagnostics)
            != (expected_code,)
        ):
            raise ExportIntegrityError(
                "failed acceptance differs from its original unavailable action"
            )
    if terminal:
        operation = terminal[0].details.operation
        assert isinstance(operation, TerminalOperation)
        if (
            operation.candidate != candidate
            or operation.validation_action_id != validation[0].action_id
            or not verification
            or operation.verification_action_id != verification[0].action_id
        ):
            raise ExportIntegrityError(
                "terminal proposal differs from acceptance action lineage"
            )
        terminal_end = finishes.get(terminal[0].action_id)
        verification_end = finishes.get(verification[0].action_id)
        expected_result = TerminalResult(
            kind="terminal_decision",
            observation="available",
            disposition="proposal",
            terminal_status=(
                "final_recommendation"
                if result.outcome == "accepted_recommendation"
                else "handoff"
            ),
            acceptance_action_id=None,
        )
        if (
            terminal_end is None
            or verification_end is None
            or verification_end.sequence >= terminal[0].sequence
            or terminal_end.details.status != "succeeded"
            or terminal_end.details.result != expected_result
        ):
            raise ExportIntegrityError(
                "terminal proposal differs from original acceptance"
            )


def check_benchmark_observations(config: ExperimentConfigV6, attempt: BenchmarkAttempt) -> None:
    check_completed_outcome(attempt)
    run, execution, trace = attempt.record, attempt.execution, attempt.action_trace
    if exact(run.usage) != exact(benchmark_usage(execution)):
        raise ExportIntegrityError("original usage differs from actual call/handler inventory")
    for name in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(run, name) != getattr(config.scenario, name):
            raise ExportIntegrityError("run scenario differs from frozen actual source")
    expected_incident = "inc-" + sha256(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode()).hexdigest()[:24]
    if run.incident_id != expected_incident:
        raise ExportIntegrityError("actual incident differs from frozen attempt derivation")
    check_execution_resources(config, execution)
    for retained in (trace, attempt.ingestion_trace):
        if retained.limits != config.common_factors.resources.trace_limits or retained.retry_of_run_id != run.retry_of_run_id:
            raise ExportIntegrityError("trace resource/retry settings differ")
    _check_role_observations(
        config,
        trace.events,
        completed=run.execution_status == "completed",
    )
    starts = [event for event in trace.events if isinstance(event, StartedEvent) and isinstance(event.details.operation, LlmOperation)]
    if (len(starts) > len(execution.requests) or len(execution.requests) - len(starts) > 1
        or len(execution.calls) > len(starts) or run.execution_status == "completed" and len(starts) != len(execution.requests)):
        raise ExportIntegrityError("original request/trace cardinality differs")
    finished = {event.action_id: event for event in trace.events if isinstance(event, FinishedEvent)}
    for capture, start in zip(execution.call_prefix, starts):
        request, scope = capture.request, capture.scope
        expected = _request_observation(request, scope)
        if (not isinstance(start.details.operation, LlmOperation) or start.details.operation.request != expected
            or exact(start.actor) != exact(scope.actor) or exact(start.basis) != exact(scope.basis)
            or start.parent_action_id != scope.parent_action_id or start.retry_of_action_id != scope.retry_of_action_id):
            raise ExportIntegrityError("actual call trace differs from original reservation scope")
        ending = finished.get(start.action_id)
        if capture.result is not None and ending is not None:
            observed = _observation(capture.result, request, expected)
            actual_result = ending.details.result
            if capture.result.status == "cancelled":
                # Legacy cancellation can lose its finish or retain an unavailable
                # observation. It cannot invent positive provider measurements.
                if ending.details.status != "cancelled":
                    raise ExportIntegrityError("cancelled trace status contradicts original result")
                if isinstance(actual_result, UnavailableResult):
                    if actual_result.kind != "llm_call" or actual_result.reason != "cancelled":
                        raise ExportIntegrityError("cancelled trace unavailable reason contradicts original result")
                elif isinstance(actual_result, LlmResult):
                    expected_usage = observed.result.inference.usage
                    actual_usage = actual_result.inference.usage
                    for name in ("input_tokens", "output_tokens", "provider_latency_ms"):
                        actual_value = getattr(actual_usage, name).value
                        if actual_value is not None and actual_value != getattr(expected_usage, name).value:
                            raise ExportIntegrityError("cancelled trace invents or changes original measurements")
                    normalized = actual_result.model_copy(update={"inference": actual_result.inference.model_copy(update={"usage": expected_usage})})
                    if typed_bytes(normalized) != typed_bytes(observed.result):
                        raise ExportIntegrityError("cancelled trace metadata contradicts original result")
                else:
                    raise ExportIntegrityError("cancelled trace requires an actual or unavailable call observation")
            elif typed_bytes(actual_result) != typed_bytes(observed.result) or ending.details.status != observed.status:
                raise ExportIntegrityError("actual trace finish differs from original provider observation")
        if run.execution_status == "completed" and (ending is None or capture.result is None):
            raise ExportIntegrityError("completed original call lacks result/finished capture")
    _check_tool_observations(
        config,
        execution,
        trace.events,
        completed=run.execution_status == "completed",
    )
    _check_acceptance_observations(
        execution,
        trace.events,
        completed=run.execution_status == "completed",
    )
    if config.configuration == "B1" and any(isinstance(event, StartedEvent) and isinstance(event.details.operation, StateOperation) for event in (*trace.events, *attempt.ingestion_trace.events)):
        raise ExportIntegrityError("raw B1 cannot hide State actions")
    expected_inputs = {request.call_id + ":inference_request" for request in execution.requests}
    expected_inputs.update(tool.result_ref.input_id + ":" + tool.result_ref.representation for tool in execution.tools if tool.result_ref is not None)
    if execution.candidate is not None and execution.planning_call_id is not None:
        expected_inputs.add("output-" + sha256(execution.planning_call_id.encode()).hexdigest() + ":structured_output")
    if set(attempt.inputs) != expected_inputs:
        raise ExportIntegrityError("original request/tool/candidate byte inventory differs")
    for request in execution.requests:
        if attempt.inputs[request.call_id + ":inference_request"] != typed_bytes(request):
            raise ExportIntegrityError("original actual request bytes changed")
    if execution.candidate is not None and execution.planning_call_id is not None:
        key = "output-" + sha256(execution.planning_call_id.encode()).hexdigest() + ":structured_output"
        if attempt.inputs[key] != typed_bytes(execution.candidate):
            raise ExportIntegrityError("original native candidate bytes changed")
    terminal_ids = [action.action_id for action in attempt.terminal_actions]
    trace_ids = {event.action_id for event in (*trace.events, *attempt.ingestion_trace.events)}
    if len(set(terminal_ids)) != len(terminal_ids) or set(terminal_ids) & trace_ids:
        raise ExportIntegrityError("terminal companion collides with original action inventory")
