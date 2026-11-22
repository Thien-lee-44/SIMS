"""Real DEV30 execution with process-local origins, not restart/audit authority."""

from collections.abc import Awaitable, Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.observed_attempt_runner import (
    run_b4_diagnostic_attempt,
    run_observed_attempt,
)
from incident_platform.experiments.observed_campaign_checkpoint import (
    attempt_payload,
    b4_diagnostic_attempt_payload,
    pending_progress,
    verify_b4_diagnostic_pending,
    verify_observed_original_payload,
)
from incident_platform.experiments.observed_campaign_runner import ObservedCampaignPendingError
from incident_platform.experiments.observed_native_archive import (
    ObservedNativeAttempt,
    ObservedPendingAttempt,
    ObservedToolRecord,
    _check_attempt,
    _check_b4_diagnostic_attempt,
    observed_usage,
)
from incident_platform.experiments.observed_native_records import ObservedNativeConfig, ObservedNativePlan
from incident_platform.experiments.observed_runtime_types import ObservedCampaignInstallation
from incident_platform.experiments.owned_common_calls import observe_owned_verifier_timings
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.runner import _utc_text
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.observed_acceptance import (
    AcceptanceFailureKind,
    AcceptanceFailurePhase,
    observe_acceptance_failures,
)
from incident_platform.inference.transport_diagnostics import observe_benchmark_transport_attempt
from incident_platform.output.observed_verifier import observe_verifier_reference_scope
from incident_platform.persistence.observed_records import RecordedObservedAcceptance
from incident_platform.persistence.observed_route_diagnostics import (
    RouteDiagnostic,
    capture_route_diagnostics,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.sop.development_profile import memoize_development_source_inspection

from incident_platform.tools.model import CancelledToolExecution, ToolExecution
from incident_platform.tracing.model import FinishedEvent, ToolOperation, TraceRecordV8

_SOURCE_FAILURE_OPERATIONS = {
    "source.dt.retrieve": "source.dt.retrieve",
    "source.sop.evaluate": "source.sop.evaluate",
    "source.sop.missing": "source.sop.missing",
}
_SOURCE_FAILURE_CODES = frozenset({
    "UNREGISTERED_OPERATION", "DISALLOWED_OPERATION", "POLICY_REJECTED", "TIMEOUT_TOO_LONG",
    "INPUT_TOO_LARGE", "INVALID_ARGUMENTS", "OPERATION_ERROR", "UNREGISTERED_TOOL_REQUEST",
    "PERMISSION_DENIED", "TIMEOUT", "INVALID_RESULT",
})


def source_tool_failure(
    tools: tuple[ToolExecution | CancelledToolExecution | ObservedToolRecord, ...],
    trace: TraceRecordV8 | None,
) -> dict[str, str | bool | None] | None:
    """Project only fixed diagnostic fields from the latest recorded tool failure."""
    if not tools or trace is None:
        return None
    tool = tools[-1]
    if tool.status not in {"rejected", "error", "timeout"}:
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


FinalSink = Callable[[ObservedNativeConfig, ObservedNativeAttempt], Awaitable[None]]
CellStart = Callable[[ObservedNativeConfig, int, int], None]


# Only repo-defined internal validator/owner codes are exposed. Free-text
# violation messages, locations, IDs and unknown codes never reach progress.
_ACCEPTANCE_REJECTION_CODES = frozenset({
    "OUTPUT_TOO_LARGE", "INVALID_OUTPUT_ENVELOPE", "OUTPUT_BASIS_MISMATCH",
    "EXECUTION_BOUND_EXCEEDED", "EVIDENCE_SCOPE_MISMATCH", "SOURCE_RECEIPT_BASIS_MISMATCH",
    "UNRESOLVED_CONFLICT_SCOPE_MISMATCH", "MANDATORY_INFORMATION_SCOPE_MISMATCH",
    "UNDELIVERED_EVIDENCE_REFERENCE", "UNDELIVERED_SOURCE_RECEIPT", "DT_BASIS_MISMATCH",
    "SOP_BASIS_MISMATCH", "UNDELIVERED_DT_REFERENCE", "SOP_SOURCE_UNAVAILABLE",
    "SOP_SOURCE_MISMATCH", "SOURCE_FINDING_SCOPE_MISMATCH", "UNVERIFIED_SOP_REFERENCE",
    "SOP_ACTION_NOT_PERMITTED", "UNVERIFIED_DT_REFERENCE", "DT_REFERENCE_OUTSIDE_SCOPE",
    "DT_ACTION_NOT_RESOLVED", "ASSESSMENT_SOURCE_DRIFT",
    "DEV30_BASIS_MISMATCH", "DEV30_STATE_MISMATCH", "DEV30_STATE_CHANGED",
    "DEV30_EVIDENCE_CHANGED", "DEV30_DT_DISABLED", "DEV30_READ_UNOWNED",
    "DEV30_REPRESENTATION_MISMATCH", "RAW_SELECTION_MISMATCH",
})


@dataclass(frozen=True)
class AcceptanceProgress:
    outcome: AcceptanceOutcome
    rejection_stage: Literal["pre-assessor", "post-assessor"] | None
    rejection_codes: tuple[str, ...]


def _acceptance_progress(result: RecordedObservedAcceptance) -> AcceptanceProgress:
    if result.outcome != "rejected":
        return AcceptanceProgress(result.outcome, None, ())
    return AcceptanceProgress(
        "rejected",
        "post-assessor" if result.verification is not None else "pre-assessor",
        tuple(dict.fromkeys(
            violation.code if violation.code in _ACCEPTANCE_REJECTION_CODES else "UNCLASSIFIED"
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
    route_diagnostics: tuple[RouteDiagnostic, ...] = ()


CellUpdate = Callable[[ObservedNativeConfig, CellProgress], None]


class FinalOnlyPendingError(ObservedCampaignPendingError):
    def __init__(self, config_id: str, attempts: tuple[ObservedNativeAttempt, ...]) -> None:
        super().__init__("final-only original outcome is unresolved; no replay")
        self.pending_config_id = config_id
        self.attempts = attempts


class _AttemptMemory:
    def __init__(self, pending: ObservedPendingAttempt, update: Callable[[CellProgress], None] | None = None) -> None:
        self._pending = ObservedPendingAttempt.model_validate(pending)
        self._update = update
        self._last: CellProgress | None = None
        self._routes: list[RouteDiagnostic] = []

    def route_observed(self, route: RouteDiagnostic) -> None:
        self._routes.append(route)
        self.notify("routing")

    def notify(
        self, stage: str,
        *, failure: tuple[AcceptanceFailurePhase, AcceptanceFailureKind] | None = None,
    ) -> None:
        if self._update is None:
            return
        execution = self._pending.execution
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
            route_diagnostics=tuple(self._routes),
            source_failure=source_tool_failure(execution.tools, self._pending.action_trace)
            if execution is not None else None,
            acceptance=_acceptance_progress(execution.acceptance.result)
            if execution is not None and execution.acceptance is not None else None,
        )
        if update != self._last:
            self._last = update
            self._update(update)

    async def retain(self, pending: ObservedPendingAttempt) -> None:
        checked = ObservedPendingAttempt.model_validate(pending)
        if checked.completed_attempt is not None:
            raise ValueError("only a verified final result can settle an in-memory reservation")
        pending_progress(self._pending, checked)
        self._pending = checked
        self.notify(checked.stage)

    async def verify(self, attempt: ObservedNativeAttempt) -> None:
        # Capture delayed final tool/trace changes through the existing prefix
        # rules before comparing the result with its independently kept origin.
        prior = self._pending
        diagnostic = attempt.record.schema_id == "observed_b4_diagnostic_run"
        payload = b4_diagnostic_attempt_payload(attempt) if diagnostic else attempt_payload(attempt)
        await self.retain(prior.model_copy(update={
            "execution": payload.execution,
            "action_trace": payload.action_trace,
            "ingestion_trace": payload.ingestion_trace,
            "inputs": payload.inputs,
            "journals": payload.journals,
            "terminal_artifacts": payload.terminal_artifacts,
            "reservation": prior.reservation.model_copy(update={"usage": attempt.record.usage}),
        }))
        if diagnostic:
            verify_b4_diagnostic_pending(self._pending, attempt)
        else:
            verify_observed_original_payload(self._pending, attempt)


def _case_key(config: ObservedNativeConfig) -> tuple[str, str, int, str]:
    return (config.scenario.scenario_instance_id, config.scenario.scenario_version,
            config.repetition_index, config.configuration)


def _original_case(config: ObservedNativeConfig, cases: Mapping[str, ScenarioDefinition]) -> ScenarioDefinition:
    scenario = cases[config.scenario.scenario_instance_id]
    if config.scenario.event_sequence_identity != hash_event_sequence(scenario) or any(
        getattr(config.scenario, name) != getattr(scenario, name)
        for name in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant")
    ):
        raise ValueError("original scenario differs from independently frozen DEV30 cell")
    return scenario


FINAL_ONLY_BASELINES = ("B1", "B2", "B3")


def selected_final_cells(
    plan: ObservedNativePlan, case_ids: frozenset[str] | None = None,
    *, baseline_ids: frozenset[str] | None = None, b4_diagnostic: bool = False,
) -> tuple[ObservedNativeConfig, ...]:
    """Schedule selected original cells in their frozen DEV30 order."""
    if b4_diagnostic and baseline_ids is not None:
        raise ValueError("B4 diagnostic cannot select B1-B3 baselines")
    allowed_baselines = frozenset(("B4",) if b4_diagnostic else FINAL_ONLY_BASELINES)
    baselines = allowed_baselines if baseline_ids is None else baseline_ids
    if not baselines or not baselines <= allowed_baselines:
        raise ValueError("final-only baseline selection is outside its run mode")
    configs = tuple(
        config for config in plan.configs
        if config.configuration in baselines and (
            case_ids is None or config.scenario.scenario_instance_id in case_ids
        )
    )
    if case_ids is not None or baseline_ids is not None or b4_diagnostic:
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
            or (case_ids is not None and len(repetitions) != 1)
        ):
            raise ValueError("final-only diagnostic selection requires its complete frozen case and baseline cells")
    return configs


def final_only_conditions(
    requested: str, *, b4_diagnostic: bool, case_ids: frozenset[str] | None,
) -> tuple[Literal["on", "off"], ...]:
    if requested == "both":
        return ("on", "off")
    if requested in ("on", "off") and b4_diagnostic and case_ids is not None and len(case_ids) == 1:
        return ("on",) if requested == "on" else ("off",)
    raise ValueError("one DT arm requires one exact standalone B4 diagnostic case")


B4FinalCell = tuple[str, str, int]


def b4_final_cell_key(config: ObservedNativeConfig) -> B4FinalCell:
    if config.configuration != "B4":
        raise ValueError("exact standalone cells require B4")
    return config.dt_condition, config.scenario.scenario_instance_id, config.repetition_index


def exact_b4_final_cells(
    configs: tuple[ObservedNativeConfig, ...], requested: frozenset[B4FinalCell],
) -> tuple[ObservedNativeConfig, ...]:
    selected = tuple(cfg for cfg in configs if b4_final_cell_key(cfg) in requested)
    if not requested or len(selected) != len(requested) or {b4_final_cell_key(cfg) for cfg in selected} != requested:
        raise ValueError("unknown or ambiguous exact standalone B4 cell")
    return selected



FinalCell = tuple[str, str, str, int]


def final_cell_key(config: ObservedNativeConfig) -> FinalCell:
    return (config.configuration, config.dt_condition,
            config.scenario.scenario_instance_id, config.repetition_index)


def exact_final_cells(
    configs: tuple[ObservedNativeConfig, ...], requested: frozenset[FinalCell],
    *, require_all: bool = True,
) -> tuple[ObservedNativeConfig, ...]:
    """Select freshly scheduled frozen cells only, not resume/result records."""
    selected = tuple(config for config in configs if final_cell_key(config) in requested)
    keys = {final_cell_key(config) for config in selected}
    if not requested or len(keys) != len(selected) or (require_all and keys != requested):
        raise ValueError("unknown or ambiguous exact final-only cell")
    return selected


async def run_final_only(*, installations: Mapping[str, ObservedCampaignInstallation],
    on_final: FinalSink, max_new_attempts: int | None = None,
    on_cell_start: CellStart | None = None, on_cell_update: CellUpdate | None = None,
    case_ids: frozenset[str] | None = None,
    baseline_ids: frozenset[str] | None = None,
    b4_diagnostic: bool = False,
    requested_condition: str = "both",
    b4_cell_ids: frozenset[B4FinalCell] | None = None,
    cell_ids: frozenset[FinalCell] | None = None,
) -> tuple[ObservedNativeAttempt, ...]:
    """Run matched pairs or one explicit standalone B4 cell; keep settled tips only.

    The caller must install fresh original runtime owners. No model or source
    work is resumed, replayed, or authenticated from a preexisting result file.
    """
    conditions = final_only_conditions(requested_condition, b4_diagnostic=b4_diagnostic, case_ids=case_ids)
    if set(installations) != set(conditions) or (max_new_attempts is not None and max_new_attempts < 1):
        raise ValueError("final-only requires exactly its selected DT arms and a positive optional attempt limit")
    arms = []
    for condition in conditions:
        installation = installations[condition]
        configs = selected_final_cells(
            installation.plan, case_ids, baseline_ids=baseline_ids, b4_diagnostic=b4_diagnostic,
        )
        if (installation.verify_live_artifacts is None or not configs
            or any(cfg.dt_condition != condition for cfg in configs)):
            raise ValueError("final-only requires a live independent original installation for each DT arm")
        arms.append(configs)
    if len(arms) == 2 and tuple(map(_case_key, arms[0])) != tuple(map(_case_key, arms[1])):
        raise ValueError("final-only requires unchanged matched cells")

    roots = {item.environment.repository_root.resolve(strict=True) for item in installations.values()}
    if len(roots) != 1:
        raise ValueError("final-only arms require the same original case repository")
    cases = {case.case_id: case.scenario for case in load_dev30_catalog(next(iter(roots)))}
    attempts: list[ObservedNativeAttempt] = []
    settled_cells = 0
    scheduled = tuple(config for pair in zip(*arms, strict=True) for config in pair)
    if b4_cell_ids is not None:
        if not b4_diagnostic or requested_condition != "both":
            raise ValueError("exact B4 cells require both original standalone diagnostic installations")
        scheduled = exact_b4_final_cells(scheduled, b4_cell_ids)
    if cell_ids is not None:
        scheduled = exact_final_cells(scheduled, cell_ids)
    total_cells = len(scheduled)
    for pair in zip(*arms, strict=True):
        for config in pair:
            if b4_cell_ids is not None and b4_final_cell_key(config) not in b4_cell_ids:
                continue

            if cell_ids is not None and final_cell_key(config) not in cell_ids:
                continue
            installation = installations[config.dt_condition]
            environment = installation.environment
            owner_check = installation.verify_live_artifacts
            assert owner_check is not None
            if max_new_attempts is not None and len(attempts) >= max_new_attempts:
                return tuple(attempts)
            if on_cell_start is not None:
                on_cell_start(config, settled_cells, total_cells)
            scenario = _original_case(config, cases)
            retry = config.common_factors.inference.retry

            def update(progress: CellProgress, selected: ObservedNativeConfig = config) -> None:
                if on_cell_update is not None:
                    on_cell_update(selected, progress)

            previous: ObservedNativeAttempt | None = None
            for attempt_index in range(1, retry.max_attempts + 1):
                if max_new_attempts is not None and len(attempts) >= max_new_attempts:
                    return tuple(attempts)
                pending = ObservedPendingAttempt(reservation=ReservedAttempt(config_id=config.config_id,
                    run_id=environment.new_id(), trace_id=environment.new_id(),
                    retry_of_run_id=previous.record.run_id if previous is not None else None,
                    usage=observed_usage((), ())), incident_id=environment.new_id(),
                    ingestion_trace_id=environment.new_id(), execution_id=environment.new_id(),
                    reference_b3_run_id=None, started_at=_utc_text(environment.clock()), scenario=scenario,
                    stage="reserved", initial_snapshot_id=None, current_basis=None, execution=None,
                    action_trace=None, ingestion_trace=None, inputs={}, journals={}, terminal_artifacts={},
                    completed_attempt=None)
                memory = _AttemptMemory(pending, update if on_cell_update is not None else None)
                # Reuse only static profile semantics, and only for this
                # attempt. Every source/owner check still rereads exact files
                # and independently checks current evidence/State/receipts.
                def acceptance_failed(phase: AcceptanceFailurePhase, kind: AcceptanceFailureKind,
                                      owner: _AttemptMemory = memory) -> None:
                    owner.notify("verification", failure=(phase, kind))

                diagnostics = observe_acceptance_failures(acceptance_failed) if on_cell_update is not None else nullcontext()
                timings = observe_owned_verifier_timings() if on_cell_update is not None else nullcontext()
                references = observe_verifier_reference_scope() if on_cell_update is not None else nullcontext()
                routes = capture_route_diagnostics(memory.route_observed) if b4_diagnostic else nullcontext()
                transport_attempt = observe_benchmark_transport_attempt(
                    case_id=scenario.scenario_instance_id, condition=config.dt_condition,
                    baseline=config.configuration, repetition=config.repetition_index, attempt=attempt_index,
                )
                with memoize_development_source_inspection(), diagnostics, timings, references, routes, transport_attempt:
                    run_attempt = run_b4_diagnostic_attempt if b4_diagnostic else run_observed_attempt
                    actual = await run_attempt(config, pending, environment, publish=memory.retain)
                    if b4_diagnostic:
                        memory.notify("memory-proof-start")
                    await memory.verify(actual)
                    memory.notify("owner-proof")
                    check_attempt = _check_b4_diagnostic_attempt if b4_diagnostic else _check_attempt
                    check_attempt(config, actual, scenario)
                    if b4_diagnostic:
                        memory.notify("live-owner-proof-start")
                    await owner_check(config, actual)
                    if b4_diagnostic:
                        memory.notify("live-owner-proof-done")
                attempts.append(actual)
                if actual.record.execution_status == "unresolved" or actual.record.state_commit_status == "unresolved":
                    raise FinalOnlyPendingError(config.config_id, tuple(attempts))
                previous = actual
                if actual.record.failure_class not in retry.retry_on:
                    break
            assert previous is not None
            await on_final(config, previous)
            settled_cells += 1
    return tuple(attempts)
