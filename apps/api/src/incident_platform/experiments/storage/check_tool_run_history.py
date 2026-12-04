"""Compare a saved tool run to its calls and source records."""


from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.baselines import B1
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.experiments.runs.run_tool_cases import CommonAttemptResult
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.output_run_records import (
    SourceToolRunSettings,
    require_single_agent_producer,
)
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import RUN_COMPLETED, SINGLE_AGENT_WITH_TOOLS
from incident_platform.experiments.storage.tool_run_usage import common_usage
from incident_platform.inference.model import CALL_CANCELLED
from incident_platform.tools.model import (
    TOOL_CALL_CANCELLED,
    TOOL_CALL_ERROR,
    TOOL_CALL_REJECTED,
    TOOL_CALL_SUCCEEDED,
    TOOL_CALL_TIMED_OUT,
)
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.model import (
    TRACE_CANCELLED_REASON,
    TRACE_DECISION_ACCEPTED,
    TRACE_ERROR_REASON,
    TRACE_REJECTED_REASON,
    TRACE_TIMEOUT_REASON,
    AgentActor,
    AvailableInput,
    ComponentActor,
    DecisionResult,
    FinishedEvent,
    InputRef,
    LlmOperation,
    ReceiptClaim,
    StartedEvent,
    StateBasis,
    StateOperation,
    StateResult,
    ToolOperation,
    ToolResult,
    UnavailableResult,
)


def check_common_observations(config: SourceToolRunSettings, attempt: CommonAttemptResult) -> None:
    record, execution, trace = attempt.record, attempt.execution, attempt.action_trace
    require_single_agent_producer(config)
    if (execution.payload_adaptation is not None
        and execution.payload_adaptation.reply_rule != config.common_factors.resources.response_adapter):
        raise ExportIntegrityError("recorded reply rule differs from the run settings")
    for name in ("config_id", "suite_id", "batch_id", "configuration", "repetition_index", "config_hash", "comparison_inputs_hash"):
        if getattr(record, name) != getattr(config, name):
            raise ExportIntegrityError("run differs from saved common configuration")
    for name in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(record, name) != getattr(config.scenario, name):
            raise ExportIntegrityError("run differs from saved scenario selection")
    incident = "inc-" + hash_bytes(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode())[:24]
    if record.incident_id != incident or (execution.run_id, execution.incident_id, execution.trace_id) != (
        record.run_id, record.incident_id, record.trace_id):
        raise ExportIntegrityError("attempt scope differs from actual execution identity")
    if record.run_method != execution.run_method or record.run_method != SINGLE_AGENT_WITH_TOOLS:
        raise ExportIntegrityError("unsupported or mismatched actual producer")
    if len({attempt.ingestion_trace.trace_id, trace.trace_id}) != 2 or trace.trace_id != record.trace_id:
        raise ExportIntegrityError("attempt trace identities collide")
    for actual in (trace, attempt.ingestion_trace):
        if (actual.run_id, actual.incident_id, actual.config.config_id, actual.config.config_hash,
            actual.retry_of_run_id, actual.limits) != (record.run_id, record.incident_id, config.config_id,
            config.config_hash, record.retry_of_run_id, config.common_factors.resources.trace_limits):
            raise ExportIntegrityError("trace differs from saved scope/resources")
    if typed_bytes(common_usage(execution)) != typed_bytes(record.usage):
        raise ExportIntegrityError("original usage differs from actual saved calls/tools")
    if len(execution.requests) > config.common_factors.resources.max_calls:
        raise ExportIntegrityError("Model requests exceeded the saved limit.")
    if any(len(call.tool_requests) > config.common_factors.resources.max_tools_per_call for call in execution.calls
           if record.execution_status == RUN_COMPLETED):
        raise ExportIntegrityError("Tool calls exceeded the saved limit.")
    starts = [e for e in trace.events if isinstance(e, StartedEvent) and isinstance(e.details.operation, LlmOperation)]
    if (len(starts) > len(execution.requests) or len(execution.requests) - len(starts) > 1
        or len(execution.calls) > len(starts)
        or record.execution_status == RUN_COMPLETED and len(starts) != len(execution.requests)):
        raise ExportIntegrityError("actual call request/trace cardinality differs")
    finishes = {e.action_id: e for e in trace.events if isinstance(e, FinishedEvent)}
    for ordinal, (request, started) in enumerate(zip(execution.requests, starts)):
        scope = InferenceTraceScope(actor=started.actor, basis=started.basis,
            request_input=AvailableInput(status="available", reference=InputRef(input_id=request.call_id,
                representation="inference_request")), parent_action_id=started.parent_action_id, retry_of_action_id=None)
        observed = _request_observation(request, scope)
        assert isinstance(started.details.operation, LlmOperation)
        if not isinstance(started.actor, AgentActor) or started.actor.role is not None or started.details.operation.request != observed:
            raise ExportIntegrityError("call trace differs from actual single-agent request")
        if ordinal < len(execution.calls):
            call = execution.calls[ordinal]
            if call.context != request.context or call.requested_model != request.model:
                raise ExportIntegrityError("actual call result differs from original request")
            finished = finishes.get(started.action_id)
            if (call.status != CALL_CANCELLED and finished is not None
                and typed_bytes(finished.details.result) != typed_bytes(_observation(call, request, observed).result)):
                raise ExportIntegrityError("call trace result differs from original observation")
            if record.execution_status == RUN_COMPLETED and finished is None:
                raise ExportIntegrityError("the completed call has no end record")
        elif record.execution_status == RUN_COMPLETED:
            raise ExportIntegrityError("completed attempt lacks an actual call result")
    tool_starts = [e for e in trace.events if isinstance(e, StartedEvent) and isinstance(e.details.operation, ToolOperation)]
    if len(execution.tools) > len(tool_starts) or (record.execution_status == RUN_COMPLETED and len(execution.tools) != len(tool_starts)):
        raise ExportIntegrityError("the number of tool results differs from the number of saved records")
    calls = {call.call_id: call for call in execution.calls}
    for tool, started in zip(execution.tools, tool_starts):
        operation = started.details.operation
        assert isinstance(operation, ToolOperation)
        if tool.action_id != started.action_id or operation.policy != config.common_factors.resources.tool_policy:
            raise ExportIntegrityError("tool differs from original action/policy")
        requesting_call = calls.get(operation.requesting_call_id or "")
        tool_ordinal = operation.request_ordinal
        if requesting_call is None or tool_ordinal is None or tool_ordinal >= len(requesting_call.tool_requests):
            raise ExportIntegrityError("tool lacks its actual model-selected request")
        proposal = requesting_call.tool_requests[tool_ordinal]
        if proposal.declaration != operation.tool:
            raise ExportIntegrityError("tool declaration differs from actual provider selection")
        finished = finishes.get(tool.action_id)
        if finished is None or finished.details.status != tool.status:
            raise ExportIntegrityError("the tool has no record matching its result status")
        result = finished.details.result
        if tool.status == TOOL_CALL_SUCCEEDED:
            if not isinstance(result, ToolResult):
                raise ExportIntegrityError("the successful tool has no saved result")
            expected_ref = result.output.reference if isinstance(result.output, AvailableInput) else None
            if result.handler_invoked != tool.handler_invoked or expected_ref != tool.result_ref:
                raise ExportIntegrityError("tool result metadata differs from trace")
        else:
            reason = {TOOL_CALL_REJECTED: TRACE_REJECTED_REASON, TOOL_CALL_ERROR: TRACE_ERROR_REASON, TOOL_CALL_TIMED_OUT: TRACE_TIMEOUT_REASON, TOOL_CALL_CANCELLED: TRACE_CANCELLED_REASON}[tool.status]
            if (not isinstance(result, UnavailableResult) or result.kind != "tool_call" or result.reason != reason
                or tuple(d.code for d in finished.details.issues) != (tool.error_code,)
                or tool.result_ref is not None or tool.status == TOOL_CALL_REJECTED and tool.handler_invoked):
                raise ExportIntegrityError("unsuccessful tool differs from original unavailable result or error code")
    check_compound_transitions(attempt)
    decision_results = [e.details.result for e in trace.events if isinstance(e, FinishedEvent) and isinstance(e.details.result, DecisionResult)]
    observed_acceptance = execution.acceptance
    if record.execution_status == RUN_COMPLETED:
        if observed_acceptance is None or execution.payload_adaptation is None:
            raise ExportIntegrityError("completed attempt lacks actual common acceptance")
        expected = {ACCEPTED_RECOMMENDATION: FINAL_RECOMMENDATION, INFORMATION_REQUIRED: INFORMATION_REQUIRED,
                    HUMAN_HANDOFF: HUMAN_HANDOFF}.get(observed_acceptance.result.outcome)
        if record.final_outcome != expected or not decision_results:
            raise ExportIntegrityError("final outcome differs from actual acceptance")
    elif any(e.disposition == TRACE_DECISION_ACCEPTED for e in decision_results):
        raise ExportIntegrityError("failed history cannot publish accepted final semantics")


def check_compound_transitions(attempt: CommonAttemptResult) -> None:
    """Join phase observations to original command traces, not to invented authority."""
    updates = attempt.execution.tool_updates
    starts = [event for event in attempt.action_trace.events if isinstance(event, StartedEvent)
              and isinstance(event.details.operation, StateOperation)]
    finishes = {event.action_id: event for event in attempt.action_trace.events
                if isinstance(event, FinishedEvent)}
    if len(starts) != len(updates):
        raise ExportIntegrityError("compound command trace differs from logical source continuations")
    if attempt.record.configuration == B1 and updates:
        raise ExportIntegrityError("The B1 result must have no incident state changes for sources or counts.")
    known_receipts = []
    for update, started in zip(updates, starts, strict=True):
        assert isinstance(started.details.operation, StateOperation)
        if (not isinstance(started.actor, ComponentActor) or started.actor.component_id != "common-source-tools"
            or not isinstance(started.basis, StateBasis) or started.basis.state != update.before
            or started.details.operation.operation != "commit_delta"):
            raise ExportIntegrityError("compound command trace differs from original component/basis")
        phase = update.phases[0]
        finished = finishes.get(started.action_id)
        if finished is None or finished.details.status != phase.status:
            raise ExportIntegrityError("compound command phase differs from original trace outcome")
        observed = finished.details.result
        if update.after is not None:
            if (not isinstance(observed, StateResult) or observed.after != update.after
                or not isinstance(observed.commitment, ReceiptClaim)
                or observed.commitment.receipt_id != update.command_receipt_id):
                raise ExportIntegrityError("compound command lacks matching observed commit receipt")
            known_receipts.append(update.command_receipt_id)
        elif isinstance(observed, StateResult):
            raise ExportIntegrityError("unresolved compound command cannot discard a confirmed trace result")
    if len(set(known_receipts)) != len(known_receipts):
        raise ExportIntegrityError("one source/count command cannot satisfy multiple logical tools")
