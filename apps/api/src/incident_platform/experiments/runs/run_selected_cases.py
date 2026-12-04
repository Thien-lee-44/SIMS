"""Run selected cases and return results in plan order."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from time import monotonic
from typing import Literal

from incident_platform.contracts.baselines import B1, B2, B3, BASELINES
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, POLICY_HANDOFF
from incident_platform.contracts.map_check_codes import (
    DT_BASIS_MISMATCH,
    DT_REFERENCE_OUTSIDE_SCOPE,
    RAW_SELECTION_MISMATCH,
)
from incident_platform.contracts.procedure_check_codes import (
    SOP_BASIS_MISMATCH,
    SOP_SOURCE_MISMATCH,
    SOP_SOURCE_UNAVAILABLE,
)
from incident_platform.contracts.raw_evidence import (
    DIGITAL_TWIN_READS_DISABLED,
    SOURCE_BASIS_MISMATCH,
    SOURCE_INPUT_KIND_MISMATCH,
    SOURCE_READ_NOT_SAVED,
    SOURCE_STATE_CHANGED,
    SOURCE_STATE_MISMATCH,
)
from incident_platform.contracts.reply_check_codes import (
    ACCEPTANCE_REASON_UNCLASSIFIED,
    ASSESSMENT_SOURCE_DRIFT,
    DT_ACTION_NOT_RESOLVED,
    EVIDENCE_SCOPE_MISMATCH,
    EXECUTION_LIMIT_EXCEEDED,
    INVALID_OUTPUT_ENVELOPE,
    MANDATORY_INFORMATION_SCOPE_MISMATCH,
    OUTPUT_BASIS_MISMATCH,
    REPLY_TOO_LARGE,
    SOP_ACTION_NOT_PERMITTED,
    SOURCE_FINDING_SCOPE_MISMATCH,
    SOURCE_READ_SCOPE_MISMATCH,
    UNDELIVERED_DT_REFERENCE,
    UNDELIVERED_EVIDENCE_REFERENCE,
    UNRESOLVED_CONFLICT_SCOPE_MISMATCH,
    UNVERIFIED_DT_REFERENCE,
    UNVERIFIED_SOP_REFERENCE,
)
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedNativePlan,
    SelectedB4Run,
)
from incident_platform.experiments.runs.batches import _durable_phase
from incident_platform.experiments.runs.call_history import log_verifier_time
from incident_platform.experiments.runs.run_case import run_observed_attempt
from incident_platform.experiments.runs.run_dependencies import ObservedCampaignInstallation
from incident_platform.experiments.runs.selected_cases import run_in_order
from incident_platform.experiments.runs.setup import reserve_attempt
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.storage.archive import (
    ObservedNativeAttempt,
    ObservedToolRecord,
    UnfinishedCaseAttempt,
    _check_attempt,
    _check_selected_b4,
)
from incident_platform.experiments.storage.batch_checkpoints import (
    attempt_payload,
    check_attempt_progress,
    check_selected_b4_against_progress,
    selected_b4_attempt_payload,
    verify_observed_original_payload,
)
from incident_platform.experiments.storage.run_records import (
    RUN_UNRESOLVED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
)
from incident_platform.guidance.store import GuideRequest
from incident_platform.inference.model import (
    INPUT_TOO_LARGE,
    TIMEOUT_TOO_LONG,
    UNREGISTERED_TOOL_REQUEST,
)
from incident_platform.inference.model_reply_progress import observe_benchmark_transport_attempt
from incident_platform.output.acceptance import ACCEPTANCE_REJECTED, AcceptanceOutcome
from incident_platform.output.check_source_claims import observe_verifier_reference_scope
from incident_platform.output.source_output_checks import (
    AcceptanceFailureKind,
    AcceptanceFailurePhase,
    observe_acceptance_failures,
)
from incident_platform.persistence.adaptive.routing_progress import (
    RouteProgress,
    record_route_progress,
)
from incident_platform.persistence.errors import (
    SOURCE_EVIDENCE_CHANGED,
    SOURCE_READ_ALREADY_DELIVERED,
    SOURCE_READ_NOT_DELIVERED,
)
from incident_platform.persistence.roles.source_output_check_records import (
    RecordedObservedAcceptance,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.sop.source_profile import reuse_case_source_checks
from incident_platform.tools.model import (
    TOOL_CALL_ERROR,
    TOOL_CALL_REJECTED,
    TOOL_CALL_TIMED_OUT,
    CancelledToolExecution,
    ToolExecution,
)
from incident_platform.tracing.errors import (
    ACTION_TIMEOUT_CODE,
    DISALLOWED_OPERATION,
    INVALID_ARGUMENTS,
    INVALID_RESULT,
    OPERATION_ERROR,
    PERMISSION_DENIED,
    POLICY_REJECTED,
    UNREGISTERED_OPERATION,
)
from incident_platform.tracing.model import CampaignTrace, FinishedEvent, ToolOperation

_SOURCE_FAILURE_OPERATIONS = {
    DIGITAL_TWIN_SOURCE_TOOL: DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL: SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL: SOP_MISSING_FACTS_TOOL,
}
_SOURCE_FAILURE_CODES = frozenset({
    UNREGISTERED_OPERATION, DISALLOWED_OPERATION, POLICY_REJECTED, TIMEOUT_TOO_LONG,
    INPUT_TOO_LARGE, INVALID_ARGUMENTS, OPERATION_ERROR, UNREGISTERED_TOOL_REQUEST,
    PERMISSION_DENIED, ACTION_TIMEOUT_CODE, INVALID_RESULT,
})


def source_tool_failure(
    tools: tuple[ToolExecution | CancelledToolExecution | ObservedToolRecord, ...],
    trace: CampaignTrace | None,
) -> dict[str, str | bool | None] | None:
    """Project only listed fields from the latest recorded tool failure."""
    if not tools or trace is None:
        return None
    tool = tools[-1]
    if tool.status not in {TOOL_CALL_REJECTED, TOOL_CALL_ERROR, TOOL_CALL_TIMED_OUT}:
        return None
    operation = next((
        event.details.operation for event in reversed(trace.events)
        if isinstance(event, FinishedEvent) and event.action_id == tool.action_id
        and event.details.status == tool.status and isinstance(event.details.operation, ToolOperation)
    ), None)
    if operation is None:
        return None
    return {
        "operation": _SOURCE_FAILURE_OPERATIONS.get(operation.tool.name),
        "status": tool.status,
        "code": tool.error_code if tool.error_code in _SOURCE_FAILURE_CODES else None,
        "handler_invoked": tool.handler_invoked,
    }


CaseResultHandler = Callable[[ObservedNativeConfig, ObservedNativeAttempt], Awaitable[None]]
CellStart = Callable[[ObservedNativeConfig, int, int], None]
CellEvent = Callable[[ObservedNativeConfig], None]


# Only repo-defined codes from the run and input checks are exposed. Free-text
# violation messages, locations, IDs and unknown codes never reach progress.
_ACCEPTANCE_REJECTION_CODES = frozenset({
    REPLY_TOO_LARGE, INVALID_OUTPUT_ENVELOPE, OUTPUT_BASIS_MISMATCH,
    EXECUTION_LIMIT_EXCEEDED, EVIDENCE_SCOPE_MISMATCH, SOURCE_READ_SCOPE_MISMATCH,
    UNRESOLVED_CONFLICT_SCOPE_MISMATCH, MANDATORY_INFORMATION_SCOPE_MISMATCH,
    UNDELIVERED_EVIDENCE_REFERENCE, SOURCE_READ_NOT_DELIVERED, DT_BASIS_MISMATCH,
    SOP_BASIS_MISMATCH, UNDELIVERED_DT_REFERENCE, SOP_SOURCE_UNAVAILABLE,
    SOP_SOURCE_MISMATCH, SOURCE_FINDING_SCOPE_MISMATCH, UNVERIFIED_SOP_REFERENCE,
    SOP_ACTION_NOT_PERMITTED, UNVERIFIED_DT_REFERENCE, DT_REFERENCE_OUTSIDE_SCOPE,
    DT_ACTION_NOT_RESOLVED, ASSESSMENT_SOURCE_DRIFT,
    SOURCE_BASIS_MISMATCH, SOURCE_STATE_MISMATCH, SOURCE_STATE_CHANGED,
    SOURCE_EVIDENCE_CHANGED, DIGITAL_TWIN_READS_DISABLED, SOURCE_READ_NOT_SAVED,
    SOURCE_READ_ALREADY_DELIVERED,
    SOURCE_INPUT_KIND_MISMATCH, RAW_SELECTION_MISMATCH,
})


@dataclass(frozen=True)
class AcceptanceProgress:
    outcome: AcceptanceOutcome
    rejection_stage: Literal["pre-assessor", "post-assessor"] | None
    rejection_codes: tuple[str, ...]


def _acceptance_progress(result: RecordedObservedAcceptance) -> AcceptanceProgress:
    if result.outcome != ACCEPTANCE_REJECTED:
        return AcceptanceProgress(result.outcome, None, ())
    return AcceptanceProgress(
        ACCEPTANCE_REJECTED,
        "post-assessor" if result.verification is not None else "pre-assessor",
        tuple(dict.fromkeys(
            violation.code if violation.code in _ACCEPTANCE_REJECTION_CODES else ACCEPTANCE_REASON_UNCLASSIFIED
            for violation in result.violations
        )),
    )


@dataclass(frozen=True)
class CellProgress:
    stage: str
    reserved_model_calls: int
    settled_model_calls: int
    tool_executions: int
    last_model_status: str | None
    last_model_error_code: str | None = None
    acceptance_failure: tuple[AcceptanceFailurePhase, AcceptanceFailureKind] | None = None
    acceptance: AcceptanceProgress | None = None
    source_failure: dict[str, str | bool | None] | None = None
    routing_progress: tuple[RouteProgress, ...] = ()


CellUpdate = Callable[[ObservedNativeConfig, CellProgress], None]


class UnconfirmedCaseError(RuntimeError):
    def __init__(self, config_id: str, attempts: tuple[ObservedNativeAttempt, ...]) -> None:
        super().__init__(
            "The saved attempt has no confirmed result. Check its status before starting another run."
        )
        self.unresolved_config_id = config_id
        self.attempts = attempts


class _AttemptMemory:
    def __init__(self, unfinished_attempt: UnfinishedCaseAttempt, update: Callable[[CellProgress], None] | None = None) -> None:
        self._attempt_progress = UnfinishedCaseAttempt.model_validate(unfinished_attempt)
        self._update = update
        self._last: CellProgress | None = None
        self._routes: list[RouteProgress] = []

    def route_observed(self, route: RouteProgress) -> None:
        self._routes.append(route)
        self.notify("routing")

    def notify(
        self, stage: str,
        *, failure: tuple[AcceptanceFailurePhase, AcceptanceFailureKind] | None = None,
    ) -> None:
        if self._update is None:
            return
        execution = self._attempt_progress.execution
        calls = execution.call_prefix if execution is not None else ()
        settled = tuple(call.result for call in calls if call.result is not None)
        update = CellProgress(
            stage=stage,
            reserved_model_calls=len(calls),
            settled_model_calls=len(settled),
            tool_executions=len(execution.tools) if execution is not None else 0,
            last_model_status=settled[-1].status if settled else None,
            last_model_error_code=settled[-1].error.code if settled and settled[-1].error else None,
            acceptance_failure=failure,
            routing_progress=tuple(self._routes),
            source_failure=source_tool_failure(execution.tools, self._attempt_progress.action_trace)
            if execution is not None else None,
            acceptance=_acceptance_progress(execution.acceptance.result)
            if execution is not None and execution.acceptance is not None else None,
        )
        if update != self._last:
            self._last = update
            self._update(update)

    async def save_attempt_progress(self, unfinished_attempt: UnfinishedCaseAttempt) -> None:
        checked = UnfinishedCaseAttempt.model_validate(unfinished_attempt)
        if checked.completed_attempt is not None:
            raise ValueError("only a verified final result can settle an in-memory reservation")
        check_attempt_progress(self._attempt_progress, checked)
        self._attempt_progress = checked
        self.notify(checked.stage)

    async def verify(self, attempt: ObservedNativeAttempt) -> None:
        # Record late tool or trace results using the existing history
        # rules before comparing the result with its independently kept origin.
        prior = self._attempt_progress
        selected_b4 = attempt.record.schema_id == "selected_b4_run"
        payload = selected_b4_attempt_payload(attempt) if selected_b4 else attempt_payload(attempt)
        await self.save_attempt_progress(prior.model_copy(update={
            "execution": payload.execution,
            "action_trace": payload.action_trace,
            "ingestion_trace": payload.ingestion_trace,
            "inputs": payload.inputs,
            "role_history_files": payload.role_history_files,
            "decision_files": payload.decision_files,
            "reservation": prior.reservation.model_copy(update={"usage": attempt.record.usage}),
        }))
        if selected_b4:
            check_selected_b4_against_progress(self._attempt_progress, attempt)
        else:
            verify_observed_original_payload(self._attempt_progress, attempt)


def _case_key(config: ObservedNativeConfig) -> tuple[str, str, int, str]:
    return (config.scenario.scenario_instance_id, config.scenario.scenario_input_id,
            config.repetition_index, config.configuration)


def _original_case(config: ObservedNativeConfig, cases: Mapping[str, ScenarioDefinition]) -> ScenarioDefinition:
    scenario = cases[config.scenario.scenario_instance_id]
    if config.scenario.event_sequence_identity != hash_event_sequence(scenario) or any(
        getattr(config.scenario, name) != getattr(scenario, name)
        for name in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant")
    ):
        raise ValueError("scenario differs from the case saved in the plan")
    return scenario


from incident_platform.tracing.run_logs import (
    LOG_CODE_ARCHIVE_FAILED,
    LOG_EVENT_ARCHIVE_FAILED,
    LOG_EVENT_ARCHIVE_SAVED,
    log_run,
    write_run_log,
)

DEFAULT_SELECTED_BASELINES = (B1, B2, B3)


def select_run_cells(
    plan: ObservedNativePlan, case_ids: frozenset[str] | None = None,
    *, baseline_ids: frozenset[str] | None = None,
) -> tuple[ObservedNativeConfig, ...]:
    """Schedule selected cases in the order saved in the plan."""
    baselines = frozenset(DEFAULT_SELECTED_BASELINES) if baseline_ids is None else baseline_ids
    if not baselines or not baselines <= set(BASELINES):
        raise ValueError("Choose a baseline supported by this run.")
    configs = tuple(
        config for config in plan.configs
        if config.configuration in baselines and (
            case_ids is None or config.scenario.scenario_instance_id in case_ids
        )
    )
    if case_ids is not None or baseline_ids is not None:
        valid_cases = case_ids if case_ids is not None else frozenset(
            config.scenario.scenario_instance_id for config in plan.configs
        )
        repetitions = {config.repetition_index for config in plan.configs}
        expected = {(case, rep, baseline) for case in valid_cases
                    for rep in repetitions for baseline in baselines}
        if (
            {(config.scenario.scenario_instance_id, config.repetition_index, config.configuration)
             for config in configs} != expected
            or len(configs) != len(expected)
        ):
            raise ValueError("The saved plan must include every selected case and baseline.")
    return configs


def selected_case_conditions(requested: str) -> tuple[DigitalTwinCondition, ...]:
    if requested == "both":
        return (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF)
    if requested == DIGITAL_TWIN_ON:
        return (DIGITAL_TWIN_ON,)
    if requested == DIGITAL_TWIN_OFF:
        return (DIGITAL_TWIN_OFF,)
    raise ValueError("Choose Digital Twin on, off or both.")


CaseRunKey = tuple[str, str, str, int]


def case_run_key(config: ObservedNativeConfig) -> CaseRunKey:
    return (config.configuration, config.dt_condition,
            config.scenario.scenario_instance_id, config.repetition_index)


def select_exact_cases(
    configs: tuple[ObservedNativeConfig, ...], requested: frozenset[CaseRunKey],
    *, require_all: bool = True,
) -> tuple[ObservedNativeConfig, ...]:
    """Select newly scheduled cases only, not resume/result records."""
    selected = tuple(config for config in configs if case_run_key(config) in requested)
    keys = {case_run_key(config) for config in selected}
    if not requested or len(keys) != len(selected) or (require_all and keys != requested):
        raise ValueError("Choose a case that matches one planned run.")
    return selected


def select_scheduled_cases(
    plans: Mapping[str, ObservedNativePlan], *,
    case_ids: frozenset[str] | None, baseline_ids: frozenset[str] | None,
    cell_ids: frozenset[CaseRunKey] | None,
) -> tuple[ObservedNativeConfig, ...]:
    arms = tuple(select_run_cells(plan, case_ids, baseline_ids=baseline_ids) for plan in plans.values())
    if not arms or any(not arm or any(cfg.dt_condition != condition for cfg in arm)
                       for condition, arm in zip(plans, arms, strict=True)):
        raise ValueError("Choose at least one case in each requested Digital Twin setting.")
    if len(arms) == 2 and tuple(map(_case_key, arms[0])) != tuple(map(_case_key, arms[1])):
        raise ValueError("Use matching cases and keep the saved settings.")
    scheduled = tuple(config for pair in zip(*arms, strict=True) for config in pair)
    if cell_ids is not None:
        return select_exact_cases(scheduled, cell_ids)
    return scheduled


async def run_selected_cases(*, installations: Mapping[str, ObservedCampaignInstallation],
    on_result: CaseResultHandler, max_new_attempts: int | None = None,
    on_cell_start: CellStart | None = None, on_cell_update: CellUpdate | None = None,
    on_attempt_start: CellEvent | None = None, on_cell_finish: CellEvent | None = None,
    on_unresolved: CaseResultHandler | None = None,
    workers: int = 1,
    case_ids: frozenset[str] | None = None,
    baseline_ids: frozenset[str] | None = None,
    requested_condition: str = "both",
    cell_ids: frozenset[CaseRunKey] | None = None,
    save_attempt: Callable[[ObservedNativeAttempt], None] | None = None,
) -> tuple[ObservedNativeAttempt, ...]:
    """Run matched pairs or specific cases from the saved plan.

    The caller must set up the source, state and model services for the new attempt. No model or source
    work is resumed, replayed, or authenticated from a preexisting result file.
    """
    conditions = selected_case_conditions(requested_condition)
    if set(installations) != set(conditions) or (max_new_attempts is not None and max_new_attempts < 1):
        raise ValueError("Select the Digital Twin settings in the plan and use a positive attempt limit when needed.")
    if any(item.check_recorded_attempt is None for item in installations.values()):
        raise ValueError("Set up a run and source reader for each selected Digital Twin setting.")
    scheduled = select_scheduled_cases(
        {condition: installations[condition].plan for condition in conditions},
        case_ids=case_ids, baseline_ids=baseline_ids, cell_ids=cell_ids,
    )
    roots = {item.environment.repository_root.resolve(strict=True) for item in installations.values()}
    if len(roots) != 1:
        raise ValueError("Use the same source repository for both Digital Twin settings.")
    cases = {case.case_id: case.scenario for case in load_comparison_cases(next(iter(roots)))}
    attempts: list[ObservedNativeAttempt] = []
    attempt_counts = dict.fromkeys(conditions, 0)
    settled_cells = 0
    total_cells = len(scheduled)
    if workers > 1:
        if max_new_attempts is not None:
            raise ValueError("a fixed attempt limit requires one worker")
        if any(workers > item.parallel_case_limit for item in installations.values()):
            raise ValueError("these installations do not support that many independent cases")
    first_unresolved_config_id: str | None = None
    guidance_tasks: set[asyncio.Task[None]] = set()

    async def run_cell(config: ObservedNativeConfig) -> _CellResult:
        remaining = (max_new_attempts - attempt_counts[config.dt_condition]
                     if max_new_attempts is not None else None)
        if remaining == 0:
            return _CellResult((), None)
        if on_cell_start is not None:
            on_cell_start(config, settled_cells, total_cells)
        try:
            return await _run_selected_cell(
                config, installations[config.dt_condition], _original_case(config, cases),
                b4_selected=installations[config.dt_condition].environment.workflow_for(config).routing_check,
                attempt_limit=remaining, on_attempt_start=on_attempt_start,
                on_cell_update=on_cell_update, save_attempt=save_attempt,
            )
        finally:
            if on_cell_finish is not None:
                on_cell_finish(config)

    async def save_cell(config: ObservedNativeConfig, result: _CellResult) -> None:
        nonlocal first_unresolved_config_id, settled_cells
        attempts.extend(result.attempts)
        attempt_counts[config.dt_condition] += len(result.attempts)
        if result.unresolved:
            if first_unresolved_config_id is None:
                first_unresolved_config_id = config.config_id
            if on_unresolved is not None:
                await on_unresolved(config, result.attempts[-1])
        if result.final is not None:
            await on_result(config, result.final)
            settled_cells += 1
            if isinstance(result.final.record, SelectedB4Run):
                _start_handoff_guidance(
                    installations[config.dt_condition], config, result.final, guidance_tasks,
                )

    try:
        await run_in_order(
            scheduled, workers=workers, run=run_cell, save=save_cell,
            stop_after=lambda result: result.stop,
        )
    except BaseException:
        for task in guidance_tasks:
            task.cancel()
        await asyncio.gather(*guidance_tasks, return_exceptions=True)
        raise
    await asyncio.gather(*guidance_tasks, return_exceptions=True)
    if first_unresolved_config_id is not None:
        raise UnconfirmedCaseError(first_unresolved_config_id, tuple(attempts))
    return tuple(attempts)


def _start_handoff_guidance(
    installation: ObservedCampaignInstallation, config: ObservedNativeConfig,
    attempt: ObservedNativeAttempt, tasks: set[asyncio.Task[None]],
) -> None:
    guide, record = installation.guidance, attempt.record
    sources = config.common_factors.resources.source_profile.sop
    if (
        guide is None or record.decision_command_id is None
        or record.state_commit_status != STATE_SAVED
        or record.final_outcome not in (HUMAN_HANDOFF, POLICY_HANDOFF)
        or record.final_basis is None or record.final_basis.kind != "state" or len(sources) != 1
    ):
        return
    sop = sources[0].sop
    guide.start(GuideRequest(
        record.decision_command_id, record.run_id, record.incident_id, record.trace_id,
        installation.environment.service_id, sop.sop_id, sop.step_set,
        record.final_basis.state.state_version + 1,
    ), tasks)


@dataclass(frozen=True)
class _CellResult:
    attempts: tuple[ObservedNativeAttempt, ...]
    final: ObservedNativeAttempt | None
    stop: bool = False
    unresolved: bool = False


async def _run_selected_cell(
    config: ObservedNativeConfig, installation: ObservedCampaignInstallation, scenario: ScenarioDefinition, *,
    b4_selected: bool, attempt_limit: int | None,
    on_attempt_start: CellEvent | None, on_cell_update: CellUpdate | None,
    save_attempt: Callable[[ObservedNativeAttempt], None] | None = None,
) -> _CellResult:
    environment = installation.environment
    check_saved_attempt = installation.check_recorded_attempt
    assert check_saved_attempt is not None
    retry = config.common_factors.inference.retry
    check_attempt = _check_selected_b4 if b4_selected else _check_attempt
    attempts: list[ObservedNativeAttempt] = []

    def update(progress: CellProgress) -> None:
        if on_cell_update is not None:
            on_cell_update(config, progress)

    for attempt_index in range(1, retry.max_attempts + 1):
        if attempt_limit is not None and len(attempts) >= attempt_limit:
            return _CellResult(tuple(attempts), None)
        if on_attempt_start is not None:
            on_attempt_start(config)
        unfinished_attempt = reserve_attempt(
            config, scenario, environment,
            previous_run_id=attempts[-1].record.run_id if attempts else None,
        )
        memory = _AttemptMemory(unfinished_attempt, update if on_cell_update is not None else None)

        def acceptance_failed(phase: AcceptanceFailurePhase, kind: AcceptanceFailureKind,
                              progress: _AttemptMemory = memory) -> None:
            progress.notify("verification", failure=(phase, kind))

        report_failures = observe_acceptance_failures(acceptance_failed) if on_cell_update is not None else nullcontext()
        timings = log_verifier_time() if on_cell_update is not None else nullcontext()
        references = observe_verifier_reference_scope() if on_cell_update is not None else nullcontext()
        routes = record_route_progress(memory.route_observed) if b4_selected else nullcontext()
        transport_attempt = observe_benchmark_transport_attempt(
            case_id=scenario.scenario_instance_id, condition=config.dt_condition,
            baseline=config.configuration, repetition=config.repetition_index, attempt=attempt_index,
        )
        # Keep error reports and cached source reads separate for each attempt.
        # Run and source checks still read the original files and current evidence.
        with (reuse_case_source_checks(), report_failures, timings, references, routes,
              transport_attempt):
            with _durable_phase("run_attempt"):
                actual = await run_observed_attempt(
                    config, unfinished_attempt, environment, publish=memory.save_attempt_progress,
                )
            if b4_selected:
                memory.notify("memory-proof-start")
            await memory.verify(actual)
            memory.notify("check_saved_attempt")
            with _durable_phase("check_saved_result"):
                check_attempt(config, actual, scenario)
                if b4_selected:
                    memory.notify("check-saved-result-start")
                await check_saved_attempt(config, actual)
            if b4_selected:
                memory.notify("check-saved-result-done")
        if save_attempt is not None:
            record = actual.record
            with (log_run(run_id=record.run_id, incident_id=record.incident_id, trace_id=record.trace_id),
                  _durable_phase("save_attempt")):
                started = monotonic()
                try:
                    save_attempt(actual)
                except Exception:
                    write_run_log(LOG_EVENT_ARCHIVE_FAILED, code=LOG_CODE_ARCHIVE_FAILED)
                    raise
                write_run_log(
                    LOG_EVENT_ARCHIVE_SAVED, duration_ms=max(0, int((monotonic() - started) * 1000)),
                )
        attempts.append(actual)
        if actual.record.execution_status == RUN_UNRESOLVED or actual.record.state_commit_status == STATE_SAVE_UNCONFIRMED:
            return _CellResult(tuple(attempts), None, stop=True, unresolved=True)
        if actual.record.failure_class not in retry.retry_on:
            break
    return _CellResult(tuple(attempts), attempts[-1])
