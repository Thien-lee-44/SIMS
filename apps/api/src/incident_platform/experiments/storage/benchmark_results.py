"""Describe the saved benchmark attempts and their files."""

from dataclasses import dataclass

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B1, B2, B3
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.experiments.inputs.benchmark_settings import (
    ModelBenchmarkRunSettings,
    SingleAgentBenchmarkSettings,
)
from incident_platform.experiments.runs.finish_case import RunFinishRecord
from incident_platform.experiments.runs.verified_tool_run import BenchmarkExecutionRecord
from incident_platform.experiments.storage.benchmark_records import ModelBenchmarkRunRecord
from incident_platform.experiments.storage.benchmark_state_history import ActiveBenchmarkHistory
from incident_platform.experiments.storage.recover_tool_runs import CommonRecoveryRecord
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.tracing.model import ModelBenchmarkTrace


@dataclass(frozen=True)
class BenchmarkAttempt:
    record: ModelBenchmarkRunRecord
    execution: BenchmarkExecutionRecord
    planned_scenario: ScenarioDefinition
    action_trace: ModelBenchmarkTrace
    ingestion_trace: ModelBenchmarkTrace
    recovery: CommonRecoveryRecord
    inputs: dict[str, bytes]
    finish_attempts: tuple[RunFinishRecord, ...]
    active_history: ActiveBenchmarkHistory | None = None


def check_completed_outcome(attempt: BenchmarkAttempt) -> None:
    run, execution = attempt.record, attempt.execution
    if run.execution_status == RUN_COMPLETED:
        outcomes = {ACCEPTED_RECOMMENDATION: FINAL_RECOMMENDATION, HUMAN_HANDOFF: HUMAN_HANDOFF,
                    INFORMATION_REQUIRED: INFORMATION_REQUIRED}
        actual = execution.acceptance.result.outcome if execution.acceptance is not None else None
        if actual not in outcomes or run.final_outcome != outcomes[actual]:
            raise ValueError("completed run outcome differs from original acceptance")


def check_attempt_join(attempt: BenchmarkAttempt, config: ModelBenchmarkRunSettings) -> None:
    """Exact historical identity joins, explicitly not semantic approval/recovery."""
    run, execution = attempt.record, attempt.execution
    if (run.config_id, run.suite_id, run.batch_id, run.configuration) != (
        config.config_id, config.suite_id, config.batch_id, config.configuration
    ) or write_model_json(run.config_hash) != write_model_json(config.config_hash) or write_model_json(run.comparison_inputs_hash) != write_model_json(config.comparison_inputs_hash):
        raise ValueError("run differs from complete saved configuration")
    if (execution.run_id, execution.trace_id, execution.incident_id, execution.run_method) != (
        run.run_id, run.trace_id, run.incident_id, run.run_method
    ):
        raise ValueError("run and actual multi-call execution identity differ")
    specific = config.configuration_specific
    if execution.payload_adaptation is not None and (
        not isinstance(specific, SingleAgentBenchmarkSettings)
        or execution.payload_adaptation.reply_rule != specific.resources.response_adapter
    ):
        raise ValueError("recorded reply rule differs from the run settings")
    if attempt.action_trace.trace_id == attempt.ingestion_trace.trace_id:
        raise ValueError("ingestion and role/tool traces must remain distinct")
    for trace in (attempt.action_trace, attempt.ingestion_trace):
        if (trace.run_id, trace.incident_id, trace.config.config_id) != (run.run_id, run.incident_id, run.config_id) or write_model_json(trace.config.config_hash) != write_model_json(run.config_hash):
            raise ValueError("trace differs from original run/configuration")
    if attempt.action_trace.trace_id != run.trace_id:
        raise ValueError("action trace differs from original execution")
    if (attempt.recovery.run_id, attempt.recovery.incident_id) != (run.run_id, run.incident_id):
        raise ValueError("recovery belongs to another attempt")
    if tuple(attempt.inputs) != attempt.recovery.input_keys:
        raise ValueError("complete original input inventory differs")
    check_completed_outcome(attempt)
    if execution.acceptance is not None:
        if run.acceptance_basis != execution.acceptance.context.basis:
            raise ValueError("original acceptance input cannot become final n+1")
        if write_model_json(execution.acceptance.context.bundle) != write_model_json(config.common_factors.acceptance):
            raise ValueError("actual acceptance policy differs from saved values")
    elif run.acceptance_basis is not None:
        raise ValueError("unobserved acceptance cannot acquire a basis")
    for action in attempt.finish_attempts:
        if (action.run_id, action.trace_id, action.incident_id, action.config.config_id) != (
            run.run_id, run.trace_id, run.incident_id, run.config_id
        ) or write_model_json(action.config.config_hash) != write_model_json(run.config_hash):
            raise ValueError("final work belongs to another attempt/configuration")
        if run.acceptance_basis is None or run.acceptance_basis.kind != "state" or action.acceptance_basis != run.acceptance_basis.state:
            raise ValueError("The finished run must use the same basis as its saved output check.")
    active = attempt.active_history
    if run.configuration == B1 and active is not None:
        raise ValueError("B1 uses raw evidence and cannot include incident state history.")
    if active is not None:
        from incident_platform.state.saved_state import load_saved_state_json
        saved_state = load_saved_state_json(active.saved_state_bytes)
        if saved_state.saved_state_id != attempt.recovery.initial_saved_state_id or (active.target.run_id, active.target.incident_id) != (run.run_id, run.incident_id):
            raise ValueError("active native history differs from original recovery/run")
        if run.acceptance_basis is not None and run.acceptance_basis.kind == "state" and active.target != run.acceptance_basis.state:
            raise ValueError("original active history cannot become final n+1")
    if run.configuration != B1 and run.execution_status == RUN_COMPLETED and active is None:
        raise ValueError("Save the state history for each finished attempt that uses incident state.")
    if run.configuration == B1 and (attempt.finish_attempts or attempt.recovery.initial_saved_state_id is not None or attempt.recovery.state_receipt_ids):
        raise ValueError("A B1 raw evidence run cannot use a state store.")
    if (run.execution_status == RUN_COMPLETED and run.configuration in {B2, B3}
        and run.final_outcome in {FINAL_RECOMMENDATION, HUMAN_HANDOFF}
        and not any(action.outcome is not None and action.outcome.disposition == DECISION_COMMITTED for action in attempt.finish_attempts)):
        raise ValueError("state with a final decision execution requires its actual committed outcome")
