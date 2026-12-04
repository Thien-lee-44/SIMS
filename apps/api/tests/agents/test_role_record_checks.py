"""Pure new-generation record invariants; invalid inputs never reach publication."""

import asyncio
from dataclasses import replace

import pytest
from test_fixed_role_archive_recovery import profile

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.incident_reply import FINAL_RECOMMENDATION
from incident_platform.experiments.inputs.role_settings import FiveRoleRunSettings
from incident_platform.experiments.runs.role_runner import (
    InMemoryRoleAttemptLog,
    RoleAttemptEnvironment,
    RoleAttemptResult,
    run_role_attempt,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.replay_roles import (
    check_role_observations,
    ingestion_history,
)
from incident_platform.experiments.storage.role_records import (
    FiveRoleManifest,
    FiveRoleRunRecord,
    RoleExecutionPlan,
    RoleExecutionRecord,
)
from incident_platform.experiments.storage.run_records import RUN_FAILED, RUN_FAILURE_CANCELLED
from incident_platform.inference.model import CALL_CANCELLED

Actual = tuple[FiveRoleRunSettings, RoleAttemptResult, RoleAttemptEnvironment]


@pytest.fixture(scope="module")
def actual() -> tuple[FiveRoleRunSettings, RoleAttemptResult, RoleAttemptEnvironment]:
    plan, environment, _ = profile()
    result = asyncio.run(run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog()))
    return plan.configs[0], result, environment


@pytest.mark.parametrize("case", ["failure", "details", "status", "binding", "time"])
def test_role_run_rejects_inconsistent_outcomes(actual: Actual, case: str) -> None:
    _, result, _ = actual
    doc = result.record.model_dump(mode="python", exclude_unset=True)
    if case == "failure":
        doc["failure_class"] = "provider_error"
    elif case == "details":
        doc["failure_details"] = {"stage": "roles"}
    elif case == "status":
        doc.update(execution_status=RUN_FAILED, final_outcome=None, failure_class=RUN_FAILURE_CANCELLED, failure_details={})
    elif case == "binding":
        doc["final_state"]["run_id"] = "foreign"
    else:
        doc["finished_at"] = "2000-01-01T00:00:00.000000Z"
    with pytest.raises(ValueError):
        FiveRoleRunRecord.model_validate(doc)


@pytest.mark.parametrize("case", ["initial", "foreign", "roles", "requests", "results", "call_scope"])
def test_execution_rejects_ambiguous_scope_or_call_identity(actual: Actual, case: str) -> None:
    _, result, _ = actual
    doc = result.execution.model_dump(mode="python", exclude_unset=True)
    if case == "initial":
        doc["initial_state"]["state_version"] = 1
    elif case == "foreign":
        doc["final_state"]["run_id"] = "foreign"
    elif case == "roles":
        doc["stages"] = doc["stages"][:-1]
    elif case == "requests":
        doc["stages"][0]["requests"] = (*doc["stages"][0]["requests"], doc["stages"][0]["requests"][0])
    elif case == "results":
        doc["calls"] = (*doc["calls"], doc["calls"][0])
    else:
        doc["calls"][0]["context"]["run_id"] = "foreign"
    with pytest.raises(ValueError):
        RoleExecutionRecord.model_validate(doc)


@pytest.mark.parametrize("case", ["empty", "duplicate", "suite", "not_b3", "cell"])
def test_explicit_plan_rejects_invalid_matrix(actual: Actual, case: str) -> None:
    config, _, _ = actual
    doc = config.model_dump(mode="python", exclude_unset=True)
    configs = [config]
    if case == "empty":
        configs = []
    elif case == "duplicate":
        configs.append(config)
    else:
        doc["config_id"] = "second-config"
        if case == "suite":
            doc["suite_id"] = "foreign-suite"
        elif case == "not_b3":
            doc["configuration"] = B4
        configs.append(doc)
    with pytest.raises(ValueError):
        RoleExecutionPlan.model_validate({"configs": configs, "execution_scope": "scripted_model"})


@pytest.mark.parametrize("case", ["duplicate", "result", "parent"])
def test_manifest_rejects_unknown_inventory_semantics(actual: Actual, case: str) -> None:
    config, _, _ = actual
    doc = {"schema_id": "role_run_manifest", "export_id": "test",
        "created_at": "2026-10-25T00:00:00.000000Z", "plan": RoleExecutionPlan(configs=(config,), execution_scope="scripted_model"),
        "config_refs": (), "runs": (), "artifact_index": (), "missing_or_unexecuted": (), "checkpoint_sequence": 0,
        "parent_manifest_sha256": None, "in_flight": None, "result_refs": ()}
    if case == "duplicate":
        doc["config_refs"] = ("configs/a.json", "configs/a.json")
    elif case == "result":
        doc["result_refs"] = ("unregistered-score.json",)
    else:
        doc["checkpoint_sequence"] = 1
    with pytest.raises(ValueError):
        FiveRoleManifest.model_validate(doc)


@pytest.mark.parametrize("case", ["execution_run", "incident", "config", "scenario", "trace_identity", "trace_scope",
    "trace_limits", "usage", "final_state", "model", "settings", "timeout", "role", "stage_result", "call_extra",
    "call_order", "call_missing", "call_scope", "finishing", "no_acceptance", "failed_content"])
def test_saved_calls_must_match_observed_calls(actual: Actual, case: str) -> None:
    config, result, _ = actual
    record, execution, trace = result.record, result.execution, result.action_trace
    if case == "execution_run":
        execution = execution.model_copy(update={"run_id": "foreign"})
    elif case == "incident":
        record = record.model_copy(update={"incident_id": "foreign"})
        execution = execution.model_copy(update={"incident_id": "foreign"})
    elif case == "config":
        record = record.model_copy(update={"config_id": "foreign"})
    elif case == "scenario":
        record = record.model_copy(update={"scenario_input_id": "foreign"})
    elif case == "trace_identity":
        trace = trace.model_copy(update={"trace_id": result.ingestion_trace.trace_id})
    elif case == "trace_scope":
        trace = trace.model_copy(update={"run_id": "foreign"})
    elif case == "trace_limits":
        trace = trace.model_copy(update={"limits": trace.limits.model_copy(update={"max_events": 999})})
    elif case == "usage":
        record = record.model_copy(update={"usage": record.usage.model_copy(update={"agent_calls": record.usage.tool_calls})})
    elif case == "final_state":
        record = record.model_copy(update={"final_state": record.final_state.model_copy(update={"state_version": 99})})
    elif case in {"model", "settings", "timeout", "role"}:
        stage = execution.stages[0]
        request = stage.requests[0]
        change = {"model": {"model": request.model.model_copy(update={"model_id": "foreign"})},
            "settings": {"settings": request.settings.model_copy(update={"settings_id": "foreign"})},
            "timeout": {"timeout_ms": request.timeout_ms + 1},
            "role": {"context": request.context.model_copy(update={"role": ROLE_PLANNING})}}[case]
        request = request.model_copy(update=change)
        execution = execution.model_copy(update={"stages": (stage.model_copy(update={"requests": (request,)}), *execution.stages[1:])})
    elif case == "stage_result":
        stage = execution.stages[0]
        other = stage.inference_results[0].model_copy(update={"call_id": "foreign"})
        execution = execution.model_copy(update={"stages": (stage.model_copy(update={"inference_results": (other,)}), *execution.stages[1:])})
    elif case == "call_extra":
        execution = execution.model_copy(update={"calls": (*execution.calls, execution.calls[0].model_copy(update={"call_id": "extra"}))})
    elif case == "call_order":
        execution = execution.model_copy(update={"calls": tuple(reversed(execution.calls))})
    elif case == "call_missing":
        execution = execution.model_copy(update={"calls": execution.calls[:-1]})
    elif case == "call_scope":
        first = execution.calls[0].model_copy(update={"context": execution.calls[0].context.model_copy(update={"role": ROLE_PLANNING})})
        execution = execution.model_copy(update={"calls": (first, *execution.calls[1:])})
    elif case == "finishing":
        record = record.model_copy(update={"final_outcome": FINAL_RECOMMENDATION})
    elif case == "no_acceptance":
        execution = execution.model_copy(update={"acceptance": None})
    else:
        from incident_platform.tracing.model import DecisionResult, FinishedEvent
        record = record.model_copy(update={"execution_status": RUN_FAILED, "final_outcome": None,
            "failure_class": "runner_error", "failure_details": {}})
        events = tuple(e.model_copy(update={"details": e.details.model_copy(update={"result": e.details.result.model_copy(
            update={"disposition": "accepted"})})}) if isinstance(e, FinishedEvent) and isinstance(e.details.result, DecisionResult)
            else e for e in trace.events)
        trace = trace.model_copy(update={"events": events})
    with pytest.raises((ExportIntegrityError, ValueError)):
        check_role_observations(config, replace(result, record=record, execution=execution, action_trace=trace))


@pytest.mark.parametrize("case", ["initial", "evidence", "confirmed_missing", "entry", "actor", "changes", "saved_call", "basis"])
def test_saved_ingestion_must_keep_event_order(actual: Actual, case: str) -> None:
    config, result, _ = actual
    execution, trace = result.execution, result.ingestion_trace
    if case == "initial":
        execution = execution.model_copy(update={"initial_state": execution.role_initial_state})
    elif case == "evidence":
        execution = execution.model_copy(update={"stored_evidence": tuple(reversed(execution.stored_evidence))})
    elif case == "confirmed_missing":
        execution = execution.model_copy(update={"stored_evidence": (), "stages": (), "calls": ()})
    elif case == "entry":
        execution = execution.model_copy(update={"role_initial_state": execution.initial_state})
    elif case in {"actor", "changes"}:
        delta = execution.ingestion_deltas[0]
        changes = {"actor": delta.actor.model_copy(update={"actor_id": "foreign"})} if case == "actor" else {"changes": ()}
        execution = execution.model_copy(update={"ingestion_deltas": (delta.model_copy(update=changes), *execution.ingestion_deltas[1:])})
    elif case == "saved_call":
        trace = trace.model_copy(update={"events": ()})
    else:
        trace = trace.model_copy(update={"events": (*trace.events, result.action_trace.events[0])})
    with pytest.raises((ExportIntegrityError, ValueError)):
        ingestion_history(config, replace(result, execution=execution, ingestion_trace=trace))


@pytest.mark.parametrize("case", ["unknown_config", "duplicate", "trace", "retry", "first_parent", "wrong_reservation_scope", "missing_retry_parent", "wrong_retry_parent", "measured_unfinished_call"])
def test_attempt_inventory_and_reservation_guards(actual: Actual, case: str) -> None:
    from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
    from incident_platform.experiments.runs.paired_execution import _unknown_usage
    from incident_platform.experiments.storage.role_archive import _check_attempts
    from incident_platform.inference.model import Measurement

    config, result, _ = actual
    plan = RoleExecutionPlan(configs=(config,), execution_scope="scripted_model")
    attempts, reservation = (result,), None
    if case == "unknown_config":
        attempts = (replace(result, record=result.record.model_copy(update={"config_id": "unknown"})),)
    elif case == "duplicate":
        attempts = (result, result)
    elif case in {"trace", "retry"}:
        later = replace(result, record=result.record.model_copy(update={"run_id": "another-run", "retry_of_run_id": result.record.run_id}))
        if case == "retry":
            later = replace(later, action_trace=later.action_trace.model_copy(update={"trace_id": "another-trace"}),
                ingestion_trace=later.ingestion_trace.model_copy(update={"trace_id": "another-ingestion-trace"}))
        attempts = (result, later)
    elif case == "first_parent":
        attempts = (replace(result, record=result.record.model_copy(update={"retry_of_run_id": "unsaved"})),)
    else:
        reservation = ReservedAttempt(run_id="new-run", trace_id="new-trace", config_id=config.config_id,
            retry_of_run_id=result.record.run_id, usage=_unknown_usage())
        if case == "wrong_reservation_scope":
            reservation = reservation.model_copy(update={"config_id": "unknown"})
        elif case == "missing_retry_parent":
            reservation = reservation.model_copy(update={"retry_of_run_id": "unsaved"})
        elif case == "measured_unfinished_call":
            reservation = reservation.model_copy(update={"usage": reservation.usage.model_copy(update={"llm_calls": Measurement.reported(0)})})
    with pytest.raises(ExportIntegrityError):
        _check_attempts(plan, attempts, reservation)


@pytest.mark.parametrize("case", ["root_executed", "sequence", "rewritten", "reordered", "missing_reservation", "reservation_not_completed", "reservation_wrong_run"])
def test_receipt_progression_never_authorizes_missing_reservation(actual: Actual, case: str) -> None:
    from pathlib import Path

    from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
    from incident_platform.experiments.runs.paired_execution import _unknown_usage
    from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
    from incident_platform.experiments.storage.role_archive import VerifiedRoleExport
    from incident_platform.experiments.storage.role_checkpoints import (
        CommittedRoleCheckpoint,
        _progress,
    )

    config, result, _ = actual
    plan = RoleExecutionPlan(configs=(config,), execution_scope="scripted_model")
    manifest = FiveRoleManifest(schema_id="role_run_manifest", export_id="test",
        created_at=result.record.finished_at, plan=plan, config_refs=(), runs=(), artifact_index=(), missing_or_unexecuted=(),
        checkpoint_sequence=0, parent_manifest_sha256=None, in_flight=None, result_refs=())
    old = VerifiedRoleExport(manifest, (), 0, {"saved.json": b"original"})
    parent = CommittedRoleCheckpoint(Path("/installed-parent"), "a" * 64, 0, old)
    current = replace(old, manifest=manifest.model_copy(update={"checkpoint_sequence": 1, "parent_manifest_sha256": "a" * 64}))
    if case == "root_executed":
        parent = None
        current = replace(old, attempts=(result,))
    elif case == "sequence":
        current = old
    elif case == "rewritten":
        current = replace(current, content={"saved.json": b"changed"})
    elif case == "reordered":
        parent = replace(parent, verified=replace(old, manifest=manifest.model_copy(update={"runs": ("runs/old.json",)})))
    elif case in {"reservation_not_completed", "reservation_wrong_run"}:
        reservation = ReservedAttempt(run_id="reserved-run", trace_id="reserved-trace", config_id=config.config_id,
            retry_of_run_id=None, usage=_unknown_usage())
        parent = replace(parent, verified=replace(old, manifest=manifest.model_copy(update={"in_flight": reservation})))
        if case == "reservation_wrong_run":
            current = replace(current, attempts=(result,))
    with pytest.raises(CheckpointConflictError):
        _progress(parent, current)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "request", "order", "cancelled"])
async def test_recorded_call_port_never_dispatches_or_fills_missing_calls(actual: Actual, case: str) -> None:
    from incident_platform.experiments.storage.replay_roles import _RecordedPort

    config, result, _ = actual
    execution = result.execution
    request = execution.stages[0].requests[0]
    if case == "missing":
        execution = execution.model_copy(update={"calls": ()})
    elif case == "request":
        request = request.model_copy(update={"timeout_ms": request.timeout_ms + 1})
    elif case == "order":
        execution = execution.model_copy(update={"calls": tuple(reversed(execution.calls))})
    else:
        execution = execution.model_copy(update={"calls": (execution.calls[0].model_copy(update={"status": CALL_CANCELLED}), *execution.calls[1:])})
    port = _RecordedPort(config, execution)
    with pytest.raises((ExportIntegrityError, asyncio.CancelledError)):
        await port.invoke(request)
