"""Run records reject mismatched execution, identity and step details."""

import json

import pytest
from pydantic import ValidationError
from state_command_test_setup import setup_state_commands
from test_batch_archive_validation import selected
from test_raw_evidence_workflow import ProcedureSampleReplies, installed

from incident_platform.contracts.baselines import B1
from incident_platform.contracts.incident_reply import FINAL_RECOMMENDATION
from incident_platform.experiments.runs.run_tool_cases import (
    InMemoryCommonAttemptLog,
    run_common_attempt,
)
from incident_platform.experiments.storage.output_run_records import (
    SourceToolRunRecord,
    parse_source_tool_record,
)
from incident_platform.experiments.storage.run_records import SEED_UNSUPPORTED
from incident_platform.experiments.storage.tool_run_records import (
    CommonExecutionRecord,
    ObservedToolExecution,
    parse_common_execution_record,
)


@pytest.fixture
async def raw_attempt():
    config, _ = selected()
    env, _ = installed(ProcedureSampleReplies())
    return await run_common_attempt(config, env, InMemoryCommonAttemptLog())


@pytest.mark.parametrize("change", ["failure", "finishing", "retry", "seed", "commit", "basis", "missing_basis"])
async def test_run_record_requires_truthful_status_and_representation(raw_attempt, change):
    document = raw_attempt.record.model_dump(mode="json")
    if change == "failure":
        document.update(failure_class="runner_error", failure_details={"code": "failure"})
    elif change == "finishing":
        document["final_outcome"] = None
    elif change == "retry":
        document["retry_of_run_id"] = document["run_id"]
    elif change == "seed":
        document.update(seed=7, seed_support=SEED_UNSUPPORTED)
    elif change == "commit":
        document["state_commit_status"] = "confirmed_durable"
    elif change == "basis":
        document["incident_id"] = "unrelated-incident"
    else:
        document["final_basis"] = None
    with pytest.raises(ValidationError):
        SourceToolRunRecord.model_validate(document)


@pytest.mark.parametrize("change", ["duplicate_request", "duplicate_call", "call_order", "contexts", "scopes",
                                      "context_scope", "mapping_payload", "mapping_call", "duplicate_tool", "acceptance_scope"])
async def test_execution_record_keeps_exact_order_and_complete_input_mapping(raw_attempt, change):
    document = raw_attempt.execution.model_dump(mode="json")
    if change == "duplicate_request":
        document["requests"][1]["call_id"] = document["requests"][0]["call_id"]
    elif change == "duplicate_call":
        document["calls"][1]["call_id"] = document["calls"][0]["call_id"]
    elif change == "call_order":
        document["calls"].reverse()
    elif change == "contexts":
        document["request_contexts"].pop()
    elif change == "scopes":
        document["payload_scopes"].pop()
    elif change == "context_scope":
        document["request_contexts"][0]["counts"]["agent_call_count"] += 1
    elif change == "mapping_payload":
        payload = json.loads(document["payload_adaptation"]["raw_payload"])
        payload["assessment"]["summary"] = "Different semantic result."
        document["payload_adaptation"]["raw_payload"] = json.dumps(payload)
    elif change == "mapping_call":
        document["calls"][-1]["tool_requests"] = document["calls"][0]["tool_requests"]
    elif change == "duplicate_tool":
        document["tools"].append(document["tools"][0])
    else:
        document["acceptance"]["incident_id"] = "unrelated-incident"
    with pytest.raises(ValidationError):
        CommonExecutionRecord.model_validate(document)


@pytest.mark.parametrize("patch", [
    {"status": "succeeded", "result_ref": None, "error_code": None, "handler_invoked": True},
    {"status": "error", "result_ref": None, "error_code": None, "handler_invoked": True},
    {"status": "succeeded", "result_ref": {"input_id": "x", "representation": "tool_result"},
     "error_code": None, "handler_invoked": False},
])
def test_tool_result_cannot_fabricate_invocation_or_success(patch):
    with pytest.raises(ValidationError):
        ObservedToolExecution.model_validate({"action_id": "actual-tool", **patch})


def test_exact_readers_reject_nonobjects():
    for reader in (parse_source_tool_record, parse_common_execution_record):
        with pytest.raises(TypeError):
            reader([])


@pytest.mark.parametrize("change", ["unresolved", "in_process", "wrong_scope", "failure_class"])
async def test_state_record_never_fabricates_durable_completion(change):
    config, env, *_ = setup_state_commands()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    document = attempt.record.model_dump(mode="json")
    if change == "unresolved":
        document["state_commit_status"] = "unresolved"
    elif change == "in_process":
        document["state_commit_status"] = "confirmed_in_process"
    elif change == "wrong_scope":
        document["final_basis"]["state"]["run_id"] = "other-run"
    else:
        document.update(execution_status="failed", final_outcome=None, failure_class="timeout", failure_details={})
    with pytest.raises(ValidationError):
        SourceToolRunRecord.model_validate(document)


@pytest.mark.parametrize("change", ["reordered_phases", "refresh_without_commit", "failed_commit_after",
    "jumped_basis", "reused_production", "missing_refresh", "failed_with_success", "refresh_basis"])
async def test_compound_record_keeps_the_workflow_kind_and_failed_step(change: str) -> None:
    from incident_platform.tools.source_updates import SourceToolUpdate

    config, env, *_ = setup_state_commands()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    document = attempt.execution.tool_updates[0].model_dump(mode="json")
    if change == "reordered_phases":
        document["phases"].reverse()
    elif change == "refresh_without_commit":
        document["after"] = None
    elif change == "failed_commit_after":
        document["phases"][0]["status"] = "error"
    elif change == "jumped_basis":
        document["after"]["state_version"] += 1
    elif change == "reused_production":
        document["refresh_receipt_id"] = document["original_receipt_id"]
    elif change == "missing_refresh":
        document["refresh"] = None
    elif change == "failed_with_success":
        document["status"] = "failed"
    else:
        document["refresh"]["artifact"]["input"]["state"] = document["before"]
    with pytest.raises(ValidationError):
        SourceToolUpdate.model_validate(document)


@pytest.mark.parametrize("change", ["config", "scenario", "adapter", "trace", "usage", "request_model",
                                      "request_prompt", "tool_id", "tool_result", "finishing"])
async def test_observation_joins_reject_drift_between_original_records(raw_attempt, change):
    from dataclasses import replace

    from incident_platform.experiments.storage.batch_export import ExportIntegrityError
    from incident_platform.experiments.storage.check_tool_run_history import (
        check_common_observations,
    )

    config, _ = selected()
    attempt = raw_attempt
    record, execution = attempt.record, attempt.execution
    if change == "config":
        attempt = replace(attempt, record=record.model_copy(update={"config_id": "foreign-config"}))
    elif change == "scenario":
        attempt = replace(attempt, record=record.model_copy(update={"scenario_instance_id": "foreign-instance"}))
    elif change == "adapter":
        attempt = replace(attempt, record=record.model_copy(update={"run_method": "different_run_method"}))
    elif change == "trace":
        attempt = replace(attempt, ingestion_trace=attempt.action_trace)
    elif change == "usage":
        usage = record.usage.model_copy(update={"agent_calls": record.usage.agent_calls.model_copy(update={"value": 99})})
        attempt = replace(attempt, record=record.model_copy(update={"usage": usage}))
    elif change in ("request_model", "request_prompt"):
        first = execution.requests[0]
        if change == "request_model":
            request = first.model_copy(update={"model": first.model.model_copy(update={"model_id": "other-model"})})
        else:
            request = first.model_copy(update={"prompt": first.prompt.model_copy(update={"instruction_set": "different_instructions"})})
        attempt = replace(attempt, execution=execution.model_copy(update={"requests": (request, *execution.requests[1:])}))
    elif change in ("tool_id", "tool_result"):
        first = execution.tools[0]
        updates = {"action_id": "foreign-tool"} if change == "tool_id" else {"handler_invoked": False}
        attempt = replace(attempt, execution=execution.model_copy(update={"tools": (first.model_copy(update=updates),)}))
    else:
        attempt = replace(attempt, record=record.model_copy(update={"final_outcome": FINAL_RECOMMENDATION}))
    with pytest.raises(ExportIntegrityError):
        check_common_observations(config, attempt)


@pytest.mark.parametrize("fault", ["scope", "trace_scope", "too_many_calls", "tool_limit", "call_cardinality",
    "call_result", "call_finish", "missing_call_finish", "tool_cardinality", "tool_call", "tool_declaration",
    "missing_tool_finish", "unavailable_success", "missing_decision"])
async def test_cross_record_trace_joins_reject_inconsistent_observations(raw_attempt, fault):
    from dataclasses import replace

    from incident_platform.experiments.storage.batch_export import ExportIntegrityError
    from incident_platform.experiments.storage.check_tool_run_history import (
        check_common_observations,
    )
    from incident_platform.tracing.model import (
        DecisionResult,
        FinishedEvent,
        LlmOperation,
        StartedEvent,
        ToolOperation,
        UnavailableResult,
    )

    config, _ = selected()
    attempt = raw_attempt
    trace = attempt.action_trace
    events = list(trace.events)
    llm = next(i for i, e in enumerate(events) if isinstance(e, StartedEvent) and isinstance(e.details.operation, LlmOperation))
    tool = next(i for i, e in enumerate(events) if isinstance(e, StartedEvent) and isinstance(e.details.operation, ToolOperation))
    def edit(index, **updates):
        events[index] = events[index].model_copy(update=updates)
    if fault == "scope":
        attempt = replace(attempt, record=attempt.record.model_copy(update={"incident_id": "other"}))
    elif fault == "trace_scope":
        trace = trace.model_copy(update={"run_id": "other"})
    elif fault == "too_many_calls":
        config = config.model_copy(update={"common_factors": config.common_factors.model_copy(update={"resources": config.common_factors.resources.model_copy(update={"max_calls": 1})})})
    elif fault == "tool_limit":
        first = attempt.execution.calls[0]
        first = first.model_copy(update={"tool_requests": first.tool_requests * 2})
        attempt = replace(attempt, execution=attempt.execution.model_copy(update={"calls": (first, *attempt.execution.calls[1:])}))
    elif fault == "call_cardinality":
        events.pop(llm)
    elif fault in ("call_result", "call_finish", "missing_call_finish"):
        finish = next(i for i, e in enumerate(events) if isinstance(e, FinishedEvent) and e.action_id == events[llm].action_id)
        if fault == "missing_call_finish":
            events.pop(finish)
        elif fault == "call_finish":
            original_result = events[finish].details.result
            value = original_result.model_copy(update={"inference": original_result.inference.model_copy(update={"call_id": "wrong"})})
            edit(finish, details=events[finish].details.model_copy(update={"result": value}))
        else:
            first = attempt.execution.calls[0]
            first = first.model_copy(update={"requested_model": first.requested_model.model_copy(update={"model_id": "wrong"})})
            attempt = replace(attempt, execution=attempt.execution.model_copy(update={"calls": (first, *attempt.execution.calls[1:])}))
    elif fault == "tool_cardinality":
        events.pop(tool)
    elif fault in ("tool_call", "tool_declaration"):
        operation = events[tool].details.operation
        updates = {"requesting_call_id": "unknown"} if fault == "tool_call" else {"tool": operation.tool.model_copy(update={"name": "other"})}
        edit(tool, details=events[tool].details.model_copy(update={"operation": operation.model_copy(update=updates)}))
    elif fault in ("missing_tool_finish", "unavailable_success"):
        finish = next(i for i, e in enumerate(events) if isinstance(e, FinishedEvent) and e.action_id == events[tool].action_id)
        if fault == "missing_tool_finish":
            events.pop(finish)
        else:
            edit(finish, details=events[finish].details.model_copy(update={"result": UnavailableResult(kind="tool_call", observation="unavailable", reason="operation-error")}))
    else:
        events = [e for e in events if not (isinstance(e, FinishedEvent) and isinstance(e.details.result, DecisionResult))]
    attempt = replace(attempt, action_trace=trace.model_copy(update={"events": tuple(events)}))
    with pytest.raises(ExportIntegrityError):
        check_common_observations(config, attempt)


@pytest.mark.parametrize("fault", ["missing_transition", "raw_transition", "actor", "basis", "missing_finish", "phase", "receipt", "after"])
async def test_compound_trace_requires_exact_real_component_transition_and_receipt(fault):
    from dataclasses import replace

    from incident_platform.experiments.storage.batch_export import ExportIntegrityError
    from incident_platform.experiments.storage.check_tool_run_history import (
        check_compound_transitions,
    )
    from incident_platform.tracing.model import FinishedEvent, StartedEvent, StateOperation

    config, env, *_ = setup_state_commands()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    events = list(attempt.action_trace.events)
    index = next(i for i, event in enumerate(events) if isinstance(event, StartedEvent) and isinstance(event.details.operation, StateOperation))
    start = events[index]
    finish_index = next(i for i, event in enumerate(events) if isinstance(event, FinishedEvent) and event.action_id == start.action_id)
    finish = events[finish_index]
    if fault == "missing_transition":
        events.pop(index)
    elif fault == "raw_transition":
        attempt = replace(attempt, record=attempt.record.model_copy(update={"configuration": B1}))
    elif fault == "actor":
        events[index] = start.model_copy(update={"actor": start.actor.model_copy(update={"component_id": "other"})})
    elif fault == "basis":
        events[index] = start.model_copy(update={"basis": start.basis.model_copy(update={"state": start.basis.state.model_copy(update={"state_version": 999})})})
    elif fault == "missing_finish":
        events.pop(finish_index)
    elif fault == "phase":
        events[finish_index] = finish.model_copy(update={"details": finish.details.model_copy(update={"status": "error"})})
    else:
        result = finish.details.result
        updates = ({"commitment": result.commitment.model_copy(update={"receipt_id": "other"})} if fault == "receipt"
                   else {"after": result.after.model_copy(update={"state_version": 999})})
        events[finish_index] = finish.model_copy(update={"details": finish.details.model_copy(update={"result": result.model_copy(update=updates)})})
    attempt = replace(attempt, action_trace=attempt.action_trace.model_copy(update={"events": tuple(events)}))
    with pytest.raises(ExportIntegrityError):
        check_compound_transitions(attempt)


@pytest.mark.parametrize("fault", ["call_scope", "mapping_scope", "missing_mapping", "duplicate_updates", "unknown_update_tool"])
async def test_execution_companions_cannot_rebind_actual_call_or_tool_scope(fault):
    config, env, *_ = setup_state_commands()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    document = attempt.execution.model_dump(mode="json")
    if fault == "call_scope":
        document["requests"][0]["context"]["incident_id"] = "different-incident"
    elif fault == "mapping_scope":
        document["payload_adaptation"]["scope"]["context"]["counts"]["agent_call_count"] += 1
    elif fault == "missing_mapping":
        document["payload_adaptation"] = None
    elif fault == "duplicate_updates":
        document["tool_updates"].append(document["tool_updates"][0])
    else:
        document["tool_updates"][0]["action_id"] = "unobserved-tool"
    with pytest.raises(ValidationError):
        CommonExecutionRecord.model_validate(document)


@pytest.mark.parametrize("fault", ["evidence_shape", "duplicate_inputs", "wrong_evidence_run"])
async def test_recovery_companion_keeps_ordered_actual_records_without_raw_state(raw_attempt, fault):
    from incident_platform.experiments.storage.recover_tool_runs import CommonRecoveryRecord
    from incident_platform.experiments.storage.tool_run_archive import _recovery

    document = _recovery(raw_attempt).model_dump(mode="json")
    if fault == "evidence_shape":
        document["stored_evidence"] = {}
    elif fault == "duplicate_inputs":
        document["input_keys"].append(document["input_keys"][0])
    else:
        document["observation_receipt_ids"] = ["state-source-read"]
    with pytest.raises((TypeError, ValidationError)):
        CommonRecoveryRecord.model_validate(document)
