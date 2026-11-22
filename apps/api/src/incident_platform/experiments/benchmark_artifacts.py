"""Structural companions for the common producer; none installs live ownership."""

from dataclasses import dataclass

from incident_platform.experiments.benchmark_config import ExperimentConfigV6, exact
from incident_platform.experiments.benchmark_run_record import RunRecordV6
from incident_platform.experiments.benchmark_state_history import ActiveBenchmarkHistory
from incident_platform.experiments.common_recovery import CommonRecoveryRecord
from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2
from incident_platform.experiments.terminal_action import TerminalActionRecord
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.tracing.model import TraceRecordV6


@dataclass(frozen=True)
class BenchmarkAttempt:
    record: RunRecordV6
    execution: CommonExecutionRecordV2
    planned_scenario: ScenarioDefinition
    action_trace: TraceRecordV6
    ingestion_trace: TraceRecordV6
    recovery: CommonRecoveryRecord
    inputs: dict[str, bytes]
    terminal_actions: tuple[TerminalActionRecord, ...]
    active_history: ActiveBenchmarkHistory | None = None


def check_completed_outcome(attempt: BenchmarkAttempt) -> None:
    run, execution = attempt.record, attempt.execution
    if run.execution_status == "completed":
        outcomes = {"accepted_recommendation": "final_recommendation", "human_handoff": "human_handoff",
                    "information_required": "information_required"}
        actual = execution.acceptance.result.outcome if execution.acceptance is not None else None
        if actual not in outcomes or run.terminal_outcome != outcomes[actual]:
            raise ValueError("completed run outcome differs from original acceptance")


def check_attempt_join(attempt: BenchmarkAttempt, config: ExperimentConfigV6) -> None:
    """Exact historical identity joins, explicitly not semantic approval/recovery."""
    run, execution = attempt.record, attempt.execution
    if (run.config_id, run.suite_id, run.batch_id, run.configuration) != (
        config.config_id, config.suite_id, config.batch_id, config.configuration
    ) or exact(run.config_hash) != exact(config.config_hash) or exact(run.shared_factors_fingerprint) != exact(config.shared_factors_fingerprint):
        raise ValueError("run differs from complete frozen configuration")
    if (execution.run_id, execution.trace_id, execution.incident_id, execution.adapter_id, execution.adapter_version) != (
        run.run_id, run.trace_id, run.incident_id, run.adapter_id, run.adapter_version
    ):
        raise ValueError("run and actual multi-call execution identity differ")
    if attempt.action_trace.trace_id == attempt.ingestion_trace.trace_id:
        raise ValueError("ingestion and role/tool traces must remain distinct")
    for trace in (attempt.action_trace, attempt.ingestion_trace):
        if (trace.run_id, trace.incident_id, trace.config.config_id) != (run.run_id, run.incident_id, run.config_id) or exact(trace.config.config_hash) != exact(run.config_hash):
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
            raise ValueError("original acceptance input cannot become terminal n+1")
        if exact(execution.acceptance.context.bundle) != exact(config.common_factors.acceptance):
            raise ValueError("actual acceptance policy differs from frozen values")
    elif run.acceptance_basis is not None:
        raise ValueError("unobserved acceptance cannot acquire a basis")
    for action in attempt.terminal_actions:
        if (action.run_id, action.trace_id, action.incident_id, action.config.config_id) != (
            run.run_id, run.trace_id, run.incident_id, run.config_id
        ) or exact(action.config.config_hash) != exact(run.config_hash):
            raise ValueError("terminal work belongs to another attempt/configuration")
        if run.acceptance_basis is None or run.acceptance_basis.kind != "state" or action.acceptance_basis != run.acceptance_basis.state:
            raise ValueError("terminal work must retain the actual original acceptance basis")
    active = attempt.active_history
    if run.configuration == "B1" and active is not None:
        raise ValueError("raw B1 cannot retain hidden active State history")
    if active is not None:
        from incident_platform.state.snapshot import load_state_snapshot_json
        snapshot = load_state_snapshot_json(active.snapshot_json)
        if snapshot.snapshot_id != attempt.recovery.initial_snapshot_id or (active.target.run_id, active.target.incident_id) != (run.run_id, run.incident_id):
            raise ValueError("active native history differs from original recovery/run")
        if run.acceptance_basis is not None and run.acceptance_basis.kind == "state" and active.target != run.acceptance_basis.state:
            raise ValueError("original active history cannot become terminal n+1")
    if run.configuration != "B1" and run.execution_status == "completed" and active is None:
        raise ValueError("completed State attempt must retain its native active history")
    if run.configuration == "B1" and (attempt.terminal_actions or attempt.recovery.initial_snapshot_id is not None or attempt.recovery.state_receipt_ids):
        raise ValueError("raw-B1 must not acquire hidden State ownership")
    if (run.execution_status == "completed" and run.configuration in {"B2", "B3"}
        and run.terminal_outcome in {"final_recommendation", "human_handoff"}
        and not any(action.outcome is not None and action.outcome.disposition == "committed" for action in attempt.terminal_actions)):
        raise ValueError("terminal State execution requires its actual committed outcome")
