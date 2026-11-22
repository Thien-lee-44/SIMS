"""Cross-record integrity for exact output3 attempts; observations do not grant approval."""

from hashlib import sha256

from incident_platform.experiments.common_runner import CommonAttemptResult
from incident_platform.experiments.common_usage import common_usage
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.output_execution_records import (
    ExperimentConfigV5,
    require_single_agent_producer,
)
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    ComponentActor,
    FinishedEvent,
    InputRef,
    LlmOperation,
    ReceiptClaim,
    StartedEvent,
    StateBasis,
    StateOperation,
    StateResult,
    TerminalResult,
    ToolOperation,
    ToolResult,
    UnavailableResult,
)


def check_common_observations(config: ExperimentConfigV5, attempt: CommonAttemptResult) -> None:
    record, execution, trace = attempt.record, attempt.execution, attempt.action_trace
    require_single_agent_producer(config)
    for name in ("config_id", "suite_id", "batch_id", "configuration", "repetition_index", "config_hash", "shared_factors_fingerprint"):
        if getattr(record, name) != getattr(config, name):
            raise ExportIntegrityError("run differs from frozen common configuration")
    for name in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(record, name) != getattr(config.scenario, name):
            raise ExportIntegrityError("run differs from frozen scenario selection")
    incident = "inc-" + sha256(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode()).hexdigest()[:24]
    if record.incident_id != incident or (execution.run_id, execution.incident_id, execution.trace_id) != (
        record.run_id, record.incident_id, record.trace_id):
        raise ExportIntegrityError("attempt scope differs from actual execution identity")
    if (record.adapter_id, record.adapter_version) != (execution.adapter_id, execution.adapter_version) or (
        record.adapter_id, record.adapter_version
    ) != ("common-single-agent-tools", "1.0.0"):
        raise ExportIntegrityError("unsupported or mismatched actual producer")
    if len({attempt.ingestion_trace.trace_id, trace.trace_id}) != 2 or trace.trace_id != record.trace_id:
        raise ExportIntegrityError("attempt trace identities collide")
    for actual in (trace, attempt.ingestion_trace):
        if (actual.run_id, actual.incident_id, actual.config.config_id, actual.config.config_hash,
            actual.retry_of_run_id, actual.limits) != (record.run_id, record.incident_id, config.config_id,
            config.config_hash, record.retry_of_run_id, config.common_factors.resources.trace_limits):
            raise ExportIntegrityError("trace differs from frozen scope/resources")
    if typed_bytes(common_usage(execution)) != typed_bytes(record.usage):
        raise ExportIntegrityError("original usage differs from actual retained calls/tools")
    if len(execution.requests) > config.common_factors.resources.max_calls:
        raise ExportIntegrityError("actual requests exceeded frozen bound")
    if any(len(call.tool_requests) > config.common_factors.resources.max_tools_per_call for call in execution.calls
           if record.execution_status == "completed"):
        raise ExportIntegrityError("completed producer exceeded tool bound")
    starts = [e for e in trace.events if isinstance(e, StartedEvent) and isinstance(e.details.operation, LlmOperation)]
    if (len(starts) > len(execution.requests) or len(execution.requests) - len(starts) > 1
        or len(execution.calls) > len(starts)
        or record.execution_status == "completed" and len(starts) != len(execution.requests)):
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
            if (call.status != "cancelled" and finished is not None
                and typed_bytes(finished.details.result) != typed_bytes(_observation(call, request, observed).result)):
                raise ExportIntegrityError("call trace result differs from original observation")
            if record.execution_status == "completed" and finished is None:
                raise ExportIntegrityError("completed call lacks final capture")
        elif record.execution_status == "completed":
            raise ExportIntegrityError("completed attempt lacks an actual call result")
    tool_starts = [e for e in trace.events if isinstance(e, StartedEvent) and isinstance(e.details.operation, ToolOperation)]
    if len(execution.tools) > len(tool_starts) or (record.execution_status == "completed" and len(execution.tools) != len(tool_starts)):
        raise ExportIntegrityError("tool observation/capture cardinality differs")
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
        if (proposal.name, proposal.version) != (operation.tool.name, operation.tool.version):
            raise ExportIntegrityError("tool declaration differs from actual provider selection")
        finished = finishes.get(tool.action_id)
        if finished is None or finished.details.status != tool.status:
            raise ExportIntegrityError("observed tool lacks its exact result status capture")
        result = finished.details.result
        if tool.status == "succeeded":
            if not isinstance(result, ToolResult):
                raise ExportIntegrityError("successful tool lacks its actual result capture")
            expected_ref = result.output.reference if isinstance(result.output, AvailableInput) else None
            if result.handler_invoked != tool.handler_invoked or expected_ref != tool.result_ref:
                raise ExportIntegrityError("tool result metadata differs from trace")
        else:
            reason = {"rejected": "rejected-before-result", "error": "operation-error", "timeout": "timeout", "cancelled": "cancelled"}[tool.status]
            if (not isinstance(result, UnavailableResult) or result.kind != "tool_call" or result.reason != reason
                or tuple(d.code for d in finished.details.diagnostics) != (tool.error_code,)
                or tool.result_ref is not None or tool.status == "rejected" and tool.handler_invoked):
                raise ExportIntegrityError("unsuccessful tool differs from original unavailable result/diagnostic")
    check_compound_transitions(attempt)
    terminal = [e.details.result for e in trace.events if isinstance(e, FinishedEvent) and isinstance(e.details.result, TerminalResult)]
    observed_acceptance = execution.acceptance
    if record.execution_status == "completed":
        if observed_acceptance is None or execution.payload_adaptation is None:
            raise ExportIntegrityError("completed attempt lacks actual common acceptance")
        expected = {"accepted_recommendation": "final_recommendation", "information_required": "information_required",
                    "human_handoff": "human_handoff"}.get(observed_acceptance.result.outcome)
        if record.terminal_outcome != expected or not terminal:
            raise ExportIntegrityError("terminal outcome differs from actual acceptance")
    elif any(e.disposition == "accepted" for e in terminal):
        raise ExportIntegrityError("failed history cannot publish accepted terminal semantics")


def check_compound_transitions(attempt: CommonAttemptResult) -> None:
    """Join phase observations to original command traces, not to invented authority."""
    updates = attempt.execution.tool_updates
    starts = [event for event in attempt.action_trace.events if isinstance(event, StartedEvent)
              and isinstance(event.details.operation, StateOperation)]
    finishes = {event.action_id: event for event in attempt.action_trace.events
                if isinstance(event, FinishedEvent)}
    if len(starts) != len(updates):
        raise ExportIntegrityError("compound command trace differs from logical source continuations")
    if attempt.record.configuration == "B1" and updates:
        raise ExportIntegrityError("raw B1 cannot carry State source/count transitions")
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
