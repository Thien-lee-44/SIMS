"""Exact original action inventory joins, without semantic reassessment or recovery."""

from typing import Literal

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B1
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION
from incident_platform.experiments.inputs.benchmark_settings import (
    FiveRoleBenchmarkSettings,
    ModelBenchmarkRunSettings,
)
from incident_platform.experiments.runs.benchmark_usage import benchmark_usage
from incident_platform.experiments.runs.verified_tool_run import BenchmarkExecutionRecord
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.benchmark_results import (
    BenchmarkAttempt,
    check_completed_outcome,
)
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.inference.model import CALL_CANCELLED
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.output.reference_output import RAW_EVIDENCE_SCOPE_BASIS
from incident_platform.output.reference_output_context import common_policy_hash
from incident_platform.tools.model import (
    TOOL_CALL_CANCELLED,
    TOOL_CALL_ERROR,
    TOOL_CALL_REJECTED,
    TOOL_CALL_SUCCEEDED,
    TOOL_CALL_TIMED_OUT,
)
from incident_platform.tracing.errors import ACTION_CANCELLED_CODE, OPERATION_ERROR
from incident_platform.tracing.inference import _observation, _request_observation
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    TRACE_DECISION_HANDOFF,
    TRACE_DECISION_PROPOSED,
    TRACE_DECISION_RECOMMENDATION,
    TRACE_ERROR_REASON,
    TRACE_REJECTED_REASON,
    TRACE_TIMEOUT_REASON,
    TRACE_VERDICT_SUPPORTED,
    TRACE_VERDICT_UNCERTAIN,
    TRACE_VERDICT_UNSUPPORTED,
    AgentActor,
    AvailableInput,
    ComponentActor,
    DecisionOperation,
    DecisionResult,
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
    ToolOperation,
    ToolResult,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)


def _check_role_observations(
    config: ModelBenchmarkRunSettings,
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
    if not isinstance(config.configuration_specific, FiveRoleBenchmarkSettings):
        if starts:
            raise ExportIntegrityError("single-agent attempt acquired fixed-role actions")
        return

    expected = config.configuration_specific.profile.roles
    if len(starts) > len(expected):
        raise ExportIntegrityError("fixed-role action coverage differs from saved schedule")
    if completed and len(starts) != len(expected):
        raise ExportIntegrityError("fixed-role action coverage differs from saved schedule")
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
            raise ExportIntegrityError("fixed-role trace differs from saved role identity/order")
        ending = finishes.get(started.action_id)
        if completed and (
            ending is None
            or ending.details.status != TRACE_ACTION_SUCCEEDED
            or not isinstance(ending.details.result, RoleResult)
        ):
            raise ExportIntegrityError("the completed role action has no end record")


def check_execution_resources(config: ModelBenchmarkRunSettings, execution: BenchmarkExecutionRecord) -> None:
    if len(execution.requests) > config.common_factors.resources.max_calls:
        raise ExportIntegrityError("original dispatch reservations exceed the limits for the whole run")
    effective = config.common_factors.inference.settings.model_copy(update={"seed": config.randomness.requested_seed})
    for request in execution.requests:
        if (write_model_json(request.model) != write_model_json(config.common_factors.model) or write_model_json(request.settings) != write_model_json(effective)
            or request.timeout_ms != config.common_factors.inference.timeout_ms):
            raise ExportIntegrityError("actual original call differs from shared effective model/settings/timeout")
        if config.configuration == B1 and request.context.state_version is not None:
            raise ExportIntegrityError("The saved B1 run contains an unexpected incident state.")
        if isinstance(config.configuration_specific, FiveRoleBenchmarkSettings):
            role = next((role for role in config.configuration_specific.profile.roles if role.role_id == request.context.role), None)
            if role is None or request.prompt != role.prompt or request.allowed_tools != role.allowed_tools:
                raise ExportIntegrityError("actual role differs from installed prompt/tool subset")
        elif request.call_id != execution.verifier_call_id:
            specific = config.configuration_specific.resources
            if request.context.role is not None or request.prompt != specific.prompt or request.allowed_tools != tuple(tool.declaration for tool in specific.tools):
                raise ExportIntegrityError("actual single-agent prompt/tool catalog differs")


def _check_tool_observations(
    config: ModelBenchmarkRunSettings,
    execution: BenchmarkExecutionRecord,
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
        if proposal.declaration != operation.tool:
            raise ExportIntegrityError("tool declaration differs from actual provider selection")
        ending = finishes.get(started.action_id)
        if ending is None or ending.details.status != tool.status:
            raise ExportIntegrityError("the tool has no record matching its result status")
        result = ending.details.result
        if tool.status == TOOL_CALL_SUCCEEDED:
            if not isinstance(result, ToolResult):
                raise ExportIntegrityError("the successful tool has no saved result")
            output = result.output.reference if isinstance(result.output, AvailableInput) else None
            if result.handler_invoked != tool.handler_invoked or output != tool.result_ref:
                raise ExportIntegrityError("tool result metadata differs from trace")
            continue
        reason = {
            TOOL_CALL_REJECTED: TRACE_REJECTED_REASON,
            TOOL_CALL_ERROR: TRACE_ERROR_REASON,
            TOOL_CALL_TIMED_OUT: TRACE_TIMEOUT_REASON,
            TOOL_CALL_CANCELLED: TRACE_CANCELLED_REASON,
        }[tool.status]
        if (
            not isinstance(result, UnavailableResult)
            or result.kind != "tool_call"
            or result.reason != reason
            or tuple(item.code for item in ending.details.issues) != (tool.error_code,)
            or tool.result_ref is not None
            or tool.status == TOOL_CALL_REJECTED and tool.handler_invoked
        ):
            raise ExportIntegrityError(
                "unsuccessful tool differs from original unavailable result or error code"
            )


def _check_acceptance_observations(
    execution: BenchmarkExecutionRecord,
    events: tuple[StartedEvent | FinishedEvent, ...],
    *,
    completed: bool,
) -> None:
    selected = [
        event
        for event in events
        if isinstance(
            event.details.operation,
            ValidationOperation | VerificationOperation | DecisionOperation,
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
        # The B3 role history already records the output checks and final decision.
        if selected:
            raise ExportIntegrityError("The fixed role history contains a trace that was not recorded in the run.")
        return
    if acceptance is None:
        if any(
            isinstance(event.details.operation, DecisionOperation)
            for event in selected
        ):
            raise ExportIntegrityError("unobserved acceptance acquired final semantics")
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
        or acceptance.context.basis.kind != RAW_EVIDENCE_SCOPE_BASIS
        or expected_basis.input != AvailableInput(
            status="available",
            reference=InputRef(
                input_id=execution.planning_call_id, representation="inference_request"
            ),
        )
    ):
        raise ExportIntegrityError("acceptance trace differs from original raw input")
    candidate = InputRef(
        input_id="output-" + hash_bytes(execution.planning_call_id.encode()),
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
    decision_actions = [
        event
        for event in starts
        if isinstance(event.details.operation, DecisionOperation)
    ]
    result = acceptance.result
    expected_decision = result.outcome not in {ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED, ACCEPTANCE_REJECTED}
    if (
        len(validation) != 1
        or len(verification) > 1
        or len(decision_actions) > int(expected_decision)
        or completed and len(decision_actions) != int(expected_decision)
    ):
        raise ExportIntegrityError("acceptance action inventory differs from original observation")
    if (completed or result.verification is not None) and len(verification) != 1:
        raise ExportIntegrityError(
            "saved semantic verification requires its original trace"
        )
    if result.outcome == ACCEPTANCE_REJECTED and result.verification is None and verification:
        raise ExportIntegrityError("The verifier ran after the reply failed the output rules.")
    expected_operations = (
        ValidationOperation(
            kind="validation",
            validator_id="common-output-validator",
            validator_settings_hash=common_policy_hash(acceptance.context.bundle),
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
            if result.outcome == ACCEPTANCE_REJECTED and result.verification is None
            else "valid"
        ),
        finding_action_ids=(),
    )
    if (completed or result.outcome == ACCEPTANCE_REJECTED or result.verification is not None) and (
        validation_end is None
        or validation_end.details.status != TRACE_ACTION_SUCCEEDED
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
        saved_verification = result.verification
        verdict: Literal["supported", "unsupported", "uncertain"]
        if (
            saved_verification.claim_checks
            and not saved_verification.violations
            and all(j.status == TRACE_VERDICT_SUPPORTED for j in saved_verification.claim_checks)
        ):
            verdict = TRACE_VERDICT_SUPPORTED
        elif any(j.status == TRACE_VERDICT_UNSUPPORTED for j in saved_verification.claim_checks):
            verdict = TRACE_VERDICT_UNSUPPORTED
        else:
            verdict = TRACE_VERDICT_UNCERTAIN
        expected_verification = VerificationResult(
            kind="verification",
            observation="available",
            verdict=verdict,
            finding_action_ids=(),
        )
        if (
            verification_end is None
            or verification_end.details.status != TRACE_ACTION_SUCCEEDED
            or verification_end.details.result != expected_verification
        ):
            raise ExportIntegrityError(
                "verification trace differs from original acceptance"
            )
    elif result.outcome in {ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED}:
        failed = verification[0] if verification else validation[0]
        failed_end = finishes.get(failed.action_id)
        expected_status = TRACE_ACTION_CANCELLED if result.outcome == ACCEPTANCE_CANCELLED else "error"
        expected_reason = TRACE_CANCELLED_REASON if result.outcome == ACCEPTANCE_CANCELLED else "operation-error"
        expected_code = ACTION_CANCELLED_CODE if result.outcome == ACCEPTANCE_CANCELLED else OPERATION_ERROR
        if (
            failed_end is None
            or failed_end.details.status != expected_status
            or not isinstance(failed_end.details.result, UnavailableResult)
            or failed_end.details.result.kind
            != ("verification" if verification else "validation")
            or failed_end.details.result.reason != expected_reason
            or tuple(item.code for item in failed_end.details.issues)
            != (expected_code,)
        ):
            raise ExportIntegrityError(
                "failed acceptance differs from its original unavailable action"
            )
    if decision_actions:
        operation = decision_actions[0].details.operation
        assert isinstance(operation, DecisionOperation)
        if (
            operation.candidate != candidate
            or operation.validation_action_id != validation[0].action_id
            or not verification
            or operation.verification_action_id != verification[0].action_id
        ):
            raise ExportIntegrityError(
                "final proposal differs from acceptance action lineage"
            )
        decision_finished = finishes.get(decision_actions[0].action_id)
        verification_end = finishes.get(verification[0].action_id)
        expected_result = DecisionResult(
            kind="output_decision",
            observation="available",
            disposition=TRACE_DECISION_PROPOSED,
            decision_status=(
                TRACE_DECISION_RECOMMENDATION
                if result.outcome == ACCEPTED_RECOMMENDATION
                else TRACE_DECISION_HANDOFF
            ),
            acceptance_action_id=None,
        )
        if (
            decision_finished is None
            or verification_end is None
            or verification_end.sequence >= decision_actions[0].sequence
            or decision_finished.details.status != TRACE_ACTION_SUCCEEDED
            or decision_finished.details.result != expected_result
        ):
            raise ExportIntegrityError(
                "final proposal differs from original acceptance"
            )


def check_benchmark_observations(config: ModelBenchmarkRunSettings, attempt: BenchmarkAttempt) -> None:
    check_completed_outcome(attempt)
    run, execution, trace = attempt.record, attempt.execution, attempt.action_trace
    if write_model_json(run.usage) != write_model_json(benchmark_usage(execution)):
        raise ExportIntegrityError("original usage differs from actual call/handler inventory")
    for name in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(run, name) != getattr(config.scenario, name):
            raise ExportIntegrityError("run scenario differs from saved actual source")
    expected_incident = "inc-" + hash_bytes(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode())[:24]
    if run.incident_id != expected_incident:
        raise ExportIntegrityError("actual incident differs from saved attempt settings")
    check_execution_resources(config, execution)
    for saved in (trace, attempt.ingestion_trace):
        if saved.limits != config.common_factors.resources.trace_limits or saved.retry_of_run_id != run.retry_of_run_id:
            raise ExportIntegrityError("trace resource/retry settings differ")
    _check_role_observations(
        config,
        trace.events,
        completed=run.execution_status == RUN_COMPLETED,
    )
    starts = [event for event in trace.events if isinstance(event, StartedEvent) and isinstance(event.details.operation, LlmOperation)]
    if (len(starts) > len(execution.requests) or len(execution.requests) - len(starts) > 1
        or len(execution.calls) > len(starts) or run.execution_status == RUN_COMPLETED and len(starts) != len(execution.requests)):
        raise ExportIntegrityError("original request/trace cardinality differs")
    finished = {event.action_id: event for event in trace.events if isinstance(event, FinishedEvent)}
    for call_record, start in zip(execution.call_prefix, starts):
        request, scope = call_record.request, call_record.scope
        expected = _request_observation(request, scope)
        if (not isinstance(start.details.operation, LlmOperation) or start.details.operation.request != expected
            or write_model_json(start.actor) != write_model_json(scope.actor) or write_model_json(start.basis) != write_model_json(scope.basis)
            or start.parent_action_id != scope.parent_action_id or start.retry_of_action_id != scope.retry_of_action_id):
            raise ExportIntegrityError("actual call trace differs from original reservation scope")
        ending = finished.get(start.action_id)
        if call_record.result is not None and ending is not None:
            observed = _observation(call_record.result, request, expected)
            actual_result = ending.details.result
            if call_record.result.status == CALL_CANCELLED:
                # A cancelled call may lack measurements. Any recorded values must match the call.
                if ending.details.status != TRACE_ACTION_CANCELLED:
                    raise ExportIntegrityError("cancelled trace status contradicts original result")
                if isinstance(actual_result, UnavailableResult):
                    if actual_result.kind != "llm_call" or actual_result.reason != TRACE_CANCELLED_REASON:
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
        if run.execution_status == RUN_COMPLETED and (ending is None or call_record.result is None):
            raise ExportIntegrityError("the completed call has no saved result or end record")
    _check_tool_observations(
        config,
        execution,
        trace.events,
        completed=run.execution_status == RUN_COMPLETED,
    )
    _check_acceptance_observations(
        execution,
        trace.events,
        completed=run.execution_status == RUN_COMPLETED,
    )
    if config.configuration == B1 and any(isinstance(event, StartedEvent) and isinstance(event.details.operation, StateOperation) for event in (*trace.events, *attempt.ingestion_trace.events)):
        raise ExportIntegrityError("The B1 trace must have no incident state actions.")
    expected_inputs = {request.call_id + ":inference_request" for request in execution.requests}
    expected_inputs.update(tool.result_ref.input_id + ":" + tool.result_ref.representation for tool in execution.tools if tool.result_ref is not None)
    if execution.candidate is not None and execution.planning_call_id is not None:
        expected_inputs.add("output-" + hash_bytes(execution.planning_call_id.encode()) + ":structured_output")
    if set(attempt.inputs) != expected_inputs:
        raise ExportIntegrityError("original request/tool/candidate byte inventory differs")
    for request in execution.requests:
        if attempt.inputs[request.call_id + ":inference_request"] != typed_bytes(request):
            raise ExportIntegrityError("original actual request bytes changed")
    if execution.candidate is not None and execution.planning_call_id is not None:
        key = "output-" + hash_bytes(execution.planning_call_id.encode()) + ":structured_output"
        if attempt.inputs[key] != typed_bytes(execution.candidate):
            raise ExportIntegrityError("original native candidate bytes changed")
    decision_ids = [action.action_id for action in attempt.finish_attempts]
    trace_ids = {event.action_id for event in (*trace.events, *attempt.ingestion_trace.events)}
    if len(set(decision_ids)) != len(decision_ids) or set(decision_ids) & trace_ids:
        raise ExportIntegrityError("final companion collides with original action inventory")
