"""Run selected cases and save their results."""

import argparse
import asyncio
import json
from contextlib import AsyncExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic
from typing import Final

from incident_platform.contracts.baselines import B4, BASELINES
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, POLICY_HANDOFF
from incident_platform.contracts.reply_check_codes import (
    ACCEPTANCE_REASON_UNCLASSIFIED,
)
from incident_platform.contracts.run_names import is_routing_check
from incident_platform.evaluation.response_review import open_response_review, write_response_review
from incident_platform.experiments.commands.campaign_progress import (
    format_progress_bar,
    show_model_http_status,
    show_progress_message,
)
from incident_platform.experiments.commands.campaign_reports import (
    b4_routing_label,
    build_case_result,
    decision_agreement_detail,
    load_reviewed_answers,
    selected_b4_result,
    summarize_baselines,
    summarize_matching_defaults,
)
from incident_platform.experiments.commands.campaign_setup import (
    CampaignSetup,
    CampaignSetupError,
    credential_check,
    read_case_selection,
    transport_check,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import ObservedNativeConfig, ObservedNativePlan
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_MODEL_DEFAULTS_POLICY,
    OPENAI_REQUIRED_CLAIMS_POLICY,
    ObservedResponsesTransport,
    ObservedWorkerTransport,
)
from incident_platform.experiments.runs.batches import (
    durable_acceptance_detail,
)
from incident_platform.experiments.runs.call_limits import (
    MODEL_WORKER_RUN_SECONDS,
    DispatchReservations,
    SharedDispatchBudget,
)
from incident_platform.experiments.runs.model_adapters import ModelWorkerInstall
from incident_platform.experiments.runs.run_dependencies import ObservedCampaignInstallation
from incident_platform.experiments.runs.run_selected_cases import (
    CellProgress,
    UnconfirmedCaseError,
    case_run_key,
    run_selected_cases,
    select_scheduled_cases,
    selected_case_conditions,
)
from incident_platform.experiments.runs.set_up_case import (
    check_b4_plan_approval,
    install_observed_campaign,
)
from incident_platform.experiments.storage.archive import (
    ObservedNativeAttempt,
)
from incident_platform.experiments.storage.campaign_results import (
    attempt_measurements,
    save_case_attempt,
    start_campaign,
)
from incident_platform.guidance.settings import GuidanceSettings
from incident_platform.inference.model_reply_progress import (
    transport_observation_enabled,
)
from incident_platform.persistence.adaptive.routing_progress import RouteProgress
from incident_platform.tracing.source_counts import observe_source_context

_SLOW_CASE_NOTICE_SECONDS = 120




@dataclass
class _CellReport:
    started: float
    stage: str = "starting"
    headers: list[int | None] = field(default_factory=list)
    routes: tuple[RouteProgress, ...] = ()
    slow_timer: asyncio.TimerHandle | None = None

    def finish(self) -> None:
        if self.slow_timer is not None:
            self.slow_timer.cancel()


async def run_campaign(setup: CampaignSetup, arguments: argparse.Namespace) -> dict[str, object]:
    arguments.failed_transport = setup.template.common_factors.transport.kind
    show_progress = getattr(arguments, "progress", False)
    scope = read_case_selection(arguments)
    case_ids, baseline_ids = scope.case_ids, scope.baseline_ids
    exact_scope = scope.exact_cells
    explicit_scope = scope.explicit
    b4_selected = is_routing_check(setup.template.suite_id)
    routing_test_plan = setup.b4_test_plan
    requested_condition = getattr(arguments, "condition", "both")
    conditions = selected_case_conditions(requested_condition)
    execution_plans: dict[str, ObservedNativePlan] = {
        plan.configs[0].dt_condition: plan for plan in setup.plans
        if plan.configs[0].dt_condition in conditions
    }
    if set(execution_plans) != set(conditions):
        raise CampaignSetupError("CONDITION_NOT_IN_SAVED_SETUP", "The saved setup must include each selected Digital Twin condition.")
    approvals = {DIGITAL_TWIN_ON: getattr(arguments, "b4_on", None),
                 DIGITAL_TWIN_OFF: getattr(arguments, "b4_off", None)}
    if baseline_ids is None and any(approvals[condition] is not None for condition in conditions):
        baseline_ids = frozenset(BASELINES)
    try:
        schedule = select_scheduled_cases(
            execution_plans, case_ids=case_ids, baseline_ids=baseline_ids,
            cell_ids=exact_scope,
        )
    except ValueError as error:
        raise CampaignSetupError("CASE_SELECTION_INVALID", "Choose cases, conditions and repetitions from the saved plan.") from error
    for approval_condition in dict.fromkeys(
        config.dt_condition for config in schedule if config.configuration == B4 and not b4_selected
    ):
        arguments.selected_condition = approval_condition
        arguments.error_stage = "b4_admission"
        approval = approvals[approval_condition]
        if approval is None:
            raise CampaignSetupError("B4_APPROVAL_REQUIRED", f"Provide --b4-{approval_condition} for the saved plan.")
        try:
            check_b4_plan_approval(execution_plans[approval_condition], approval)
        except FileNotFoundError as error:
            raise CampaignSetupError(
                "B4_ADMISSION_INPUT_MISSING",
                "Check the selected B4 approval file and its referenced review file.",
            ) from error
    scheduled_conditions = {config.dt_condition for config in schedule}
    execution_plans = {condition: plan for condition, plan in execution_plans.items()
                       if condition in scheduled_conditions}
    if len(scheduled_conditions) == 1:
        requested_condition = schedule[0].dt_condition
        conditions = (requested_condition,)
    campaign_started = monotonic()
    cell_report: ContextVar[_CellReport | None] = ContextVar("cell_report", default=None)
    reports: dict[str, _CellReport] = {}

    def http_progress(transport: str, status: int | None) -> None:
        current = cell_report.get()
        if current is None:
            return
        if status is None:
            current.headers.append(None)
        elif current.headers:
            current.headers[-1] = status
        if show_progress and not transport_observation_enabled():
            show_model_http_status(transport, status, request_number=len(current.headers))

    arguments.selected_condition = None
    arguments.error_stage = "transport_check"
    if show_progress:
        show_progress_message("Checking run settings and credentials")
    transport_check(setup)
    worker_python = getattr(arguments, "worker_python", None)
    model_files = getattr(arguments, "model_files", None)
    transport = setup.template.common_factors.transport
    worker = None
    worker_deadline = None
    confirmed_worker = getattr(arguments, "confirm_model_run", False)
    if isinstance(transport, ObservedWorkerTransport):
        if (worker_python is None or model_files is None or setup.runtime.provider_key_env is not None
                or getattr(arguments, "workers", 1) != 1):
            raise CampaignSetupError(
                "WORKER_SETUP_REQUIRED",
                "Provide --worker-python and --model-files. Use one worker and leave out --key-env.",
            )
        if not confirmed_worker:
            raise CampaignSetupError("WORKER_CONFIRMATION_REQUIRED",
                             "Use --confirm-model-run after checking the approved settings and call limit.")
        deadline = monotonic() + MODEL_WORKER_RUN_SECONDS
        worker_deadline = asyncio.timeout_at(asyncio.get_running_loop().time() + MODEL_WORKER_RUN_SECONDS)
        worker = ModelWorkerInstall(worker_python, model_files, SharedDispatchBudget(
            max_calls=min(transport.max_model_calls, setup.runtime.max_total_model_calls),
            max_requested_output_tokens=setup.runtime.max_total_reserved_output_tokens,
            monotonic_deadline=deadline, restored=DispatchReservations(0, 0),
        ))
    elif worker_python is not None or model_files is not None or confirmed_worker:
        raise CampaignSetupError("WORKER_PROFILE_REQUIRED", "Use a profile for the installed model worker.")
    arguments.error_stage = "credentials"
    credential_check(setup, provider=worker is None)
    installations: dict[str, ObservedCampaignInstallation] = {}
    unresolved_config_id = None
    reviewed_answers = None if b4_selected else load_reviewed_answers(setup.root)
    agreements: dict[str, tuple[float | None, bool]] = {}
    review = None
    close_installations = AsyncExitStack()
    guidance_file = getattr(arguments, "guidance_settings", None)
    guidance_settings = GuidanceSettings.load(guidance_file) if guidance_file is not None else None
    results_dir = setup.work / "results"
    try:
        start_campaign(results_dir, schedule)
    except FileExistsError as error:
        raise CampaignSetupError("WORK_ALREADY_USED", "Open the saved results or choose a new work directory.") from error
    try:
        if getattr(arguments, "save_replies", False):
            review = open_response_review(setup.work)
        for condition, plan in execution_plans.items():
            arguments.selected_condition = condition
            arguments.error_stage = "runtime_installation"
            installation = await install_observed_campaign(
                plan=plan, repository_root=setup.root,
                authority_directory=setup.work / "private",
                bundle_directory=setup.work / "bundles",
                runtime_config=setup.directory / "runtime.json",
                http_progress=http_progress,
                b4_test_plan=routing_test_plan,
                guidance_settings=guidance_settings,
                worker=worker,
            )
            close_installations.push_async_callback(installation.close)
            installations[condition] = installation

        async def on_result(config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
            current = reports.pop(config.config_id)
            current.finish()
            if review is not None:
                write_response_review(review, attempt)
            agreement, rejected, unavailable_reason = (
                (None, False, "selected-b4-not-scored")
                if b4_selected else decision_agreement_detail(attempt, reviewed_answers)
            )
            score = (agreement, rejected)
            agreements[attempt.record.run_id] = score
            row = build_case_result(attempt, score, unavailable_reason=unavailable_reason,
                                     headers_by_request=tuple(current.headers))
            row["measurements"] = attempt_measurements(attempt)
            if b4_selected:
                row.update(selected_b4_result(attempt, current.routes, routing_test_plan=routing_test_plan))
                if show_progress and (location := row["failure_location"]) is not None:
                    show_progress_message("B4 failed in: " + json.dumps(location, sort_keys=True))
            if show_progress and (timeout := row.get("inference_timeout")) is not None:
                show_progress_message("Model request timed out. " + json.dumps(timeout, sort_keys=True))
            if guidance_settings is not None and attempt.record.final_outcome in (
                HUMAN_HANDOFF, POLICY_HANDOFF,
            ):
                row["guidance_receipt_id"] = attempt.record.decision_command_id
            print(json.dumps(row, sort_keys=True), flush=True)

        async def on_unresolved(config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
            current = reports.pop(config.config_id)
            row = build_case_result(
                attempt, (None, False), unavailable_reason="The original result could not be confirmed.",
                headers_by_request=tuple(current.headers),
            )
            row["measurements"] = attempt_measurements(attempt)
            if b4_selected:
                row.update(selected_b4_result(attempt, current.routes, routing_test_plan=routing_test_plan))
            if show_progress and (location := row.get("failure_location")) is not None:
                show_progress_message("B4 failed in: " + json.dumps(location, sort_keys=True))
            print(json.dumps(row, sort_keys=True), flush=True)

        def cell_label(config: ObservedNativeConfig) -> str:
            return (
                f"Digital Twin {config.dt_condition} {config.configuration} "
                f"{config.scenario.scenario_instance_id} rep {config.repetition_index}"
            )

        def slow_notice(config: ObservedNativeConfig, current: _CellReport) -> None:
            elapsed = max(0, int(monotonic() - current.started))
            show_progress_message(f"{cell_label(config)}: {elapsed}s elapsed at {current.stage}; still running")

        def on_cell_start(config: ObservedNativeConfig, settled: int, total: int) -> None:
            current = _CellReport(monotonic())
            reports[config.config_id] = current
            cell_report.set(current)
            if not show_progress:
                return
            elapsed = max(0, int(current.started - campaign_started))
            current.slow_timer = asyncio.get_running_loop().call_later(
                _SLOW_CASE_NOTICE_SECONDS, slow_notice, config, current,
            )
            show_progress_message(
                f"{format_progress_bar(settled, total)} settled; elapsed {elapsed}s; starting {cell_label(config)}"
            )

        def on_attempt_start(config: ObservedNativeConfig) -> None:
            current = reports[config.config_id]
            current.headers.clear()
            current.routes = ()

        def on_cell_finish(config: ObservedNativeConfig) -> None:
            reports[config.config_id].finish()

        def on_cell_update(config: ObservedNativeConfig, progress: CellProgress) -> None:
            current = reports[config.config_id]
            current.stage = progress.stage
            current.routes = progress.routing_progress
            if not show_progress:
                return
            if progress.stage == "routing" and current.routes:
                show_progress_message(f"{cell_label(config)} route: "
                          + json.dumps(current.routes[-1], sort_keys=True))
            elapsed = max(0, int(monotonic() - current.started))
            detail = durable_acceptance_detail(progress.acceptance_failure)
            acceptance = f"; acceptance failure: {detail}" if detail is not None else ""
            if progress.acceptance is not None:
                observed = progress.acceptance
                acceptance += f"; acceptance outcome: {observed.outcome}"
                if observed.rejection_stage is not None:
                    reasons = ",".join(observed.rejection_codes) or ACCEPTANCE_REASON_UNCLASSIFIED
                    acceptance += f" ({observed.rejection_stage}: {reasons})"
            model_error = f" ({progress.last_model_error_code})" if progress.last_model_error_code else ""
            failure = progress.source_failure
            source_error = (
                f"; source tool failure: {failure['operation'] or 'unclassified'}/"
                f"{failure['status']}/{failure['code'] or 'unclassified'}; "
                f"handler invoked: {'yes' if failure['handler_invoked'] else 'no'}"
                if failure is not None else ""
            )
            show_progress_message(
                f"{cell_label(config)}: {current.stage}; {elapsed}s elapsed; "
                f"model settled/reserved: {progress.settled_model_calls}/{progress.reserved_model_calls}; "
                f"last model: {progress.last_model_status or 'none'}{model_error}; tools: {progress.tool_executions}"
                + acceptance + source_error
            )

        arguments.selected_condition = None
        arguments.error_stage = "campaign_execution"
        try:
            async with worker_deadline or nullcontext():
                with observe_source_context() if show_progress else nullcontext():
                    attempts = await run_selected_cases(
                        installations=installations, on_result=on_result,
                        on_cell_start=on_cell_start, on_attempt_start=on_attempt_start,
                        on_cell_finish=on_cell_finish, workers=getattr(arguments, "workers", 1),
                        on_unresolved=on_unresolved,
                        max_new_attempts=getattr(arguments, "max_attempts_per_condition", None),
                        save_attempt=lambda attempt: save_case_attempt(results_dir, attempt),
                        on_cell_update=on_cell_update if show_progress or b4_selected else None,
                        case_ids=case_ids, baseline_ids=baseline_ids,
                        cell_ids=exact_scope,
                        requested_condition=requested_condition,
                    )
        except UnconfirmedCaseError as error:
            attempts, unresolved_config_id = error.attempts, error.unresolved_config_id
        except TimeoutError:
            if worker_deadline is None or not worker_deadline.expired():
                raise
            raise CampaignSetupError(
                "WORKER_TIME_LIMIT_REACHED",
                "Open the saved results to see which cases finished before the model run timed out.",
            ) from None
    finally:
        for current in reports.values():
            current.finish()
        try:
            await close_installations.aclose()
        finally:
            if review is not None:
                review.close()
    if b4_selected:
        return {
            "kind": "final_summary",
            "status": ("stopped-unresolved" if unresolved_config_id is not None else
                       "attempt-limit-reached" if len(agreements) < len(schedule) else CAMPAIGN_REPORT_COMPLETE),
            "mode": "selected_b4_results",
            **b4_routing_label(routing_test_plan),
            "audit_equivalent": False,
            "planned_b4_cells": len(schedule),
            **({"case_scope": "selected_cells",
                "scheduled_exact_cells": [":".join((*key[:3], str(key[3])))
                                          for key in map(case_run_key, schedule)]}
               if exact_scope is not None else {}),
            **({"condition_scope": "one_condition", "scheduled_conditions": list(conditions)}
               if len(conditions) == 1 else {}),
            "attempts": len(attempts),
            "settled_cells": len(agreements),
            "scheduled_cases": list(dict.fromkeys(
                config.scenario.scenario_instance_id for config in schedule
            )),
            "unresolved_config_id": unresolved_config_id,
        }
    return {
        "kind": "final_summary",
        "status": ("stopped-unresolved" if unresolved_config_id is not None else
                       "attempt-limit-reached" if len(agreements) < len(schedule) else CAMPAIGN_REPORT_COMPLETE),
        "mode": "decision_results",
        "planned_cells": len(schedule),
        "settled_cells": len(agreements),
        "b4_approval_needed": bool(
            scope.baseline_ids is None and baseline_ids is None
            and any(config.configuration == B4 for plan in execution_plans.values() for config in plan.configs)
        ),
        **({
            "baseline_scope": ("selected_cells" if exact_scope is not None else "selected_baselines"),
            "scheduled_baselines": [baseline for baseline in BASELINES if baseline in baseline_ids],
        } if baseline_ids is not None else {}),
        **({
            "case_scope": ("selected_cells" if exact_scope is not None else
                           "selected_comparison_cases" if explicit_scope else
                           "standard_case_set" if case_ids is not None else "all_comparison_cases"),
            "scheduled_cases": list(dict.fromkeys(
                config.scenario.scenario_instance_id for config in schedule
            )),
        } if case_ids is not None or baseline_ids is not None else {}),
        **({"scheduled_exact_cells": [":".join((*key[:3], str(key[3])))
                                      for key in map(case_run_key, schedule)]}
           if exact_scope is not None else {}),
        **({
            "matched_decision_type_score": summarize_matching_defaults(attempts, agreements, baseline_ids=baseline_ids),
        } if exact_scope is None and isinstance(setup.template.common_factors.transport, ObservedResponsesTransport)
             and setup.template.common_factors.transport.settings_evidence_policy in (OPENAI_MODEL_DEFAULTS_POLICY, OPENAI_REQUIRED_CLAIMS_POLICY)
          else {}),
        "unresolved_config_id": unresolved_config_id,
        "conditions": [{
            "condition": plan.configs[0].dt_condition,
            "baseline_summary": summarize_baselines(
                plan, attempts, reviewed_answers=reviewed_answers, agreements=agreements, case_ids=case_ids, baseline_ids=baseline_ids,
                exact_cells=exact_scope,
            ),
        } for plan in execution_plans.values()],
    }




CAMPAIGN_REPORT_COMPLETE: Final = "completed"
