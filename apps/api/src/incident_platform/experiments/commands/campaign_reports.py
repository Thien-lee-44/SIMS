"""Read, summarize and export comparison results."""

import argparse
from dataclasses import replace
from pathlib import Path

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.incident_reply import POLICY_HANDOFF
from incident_platform.contracts.reply_check_codes import (
    MODEL_PLANNING_OUTPUT_INVALID,
    MODEL_ROLE_RESPONSE_INVALID,
)
from incident_platform.contracts.run_names import is_routing_check
from incident_platform.evaluation.case_answers import (
    ANSWER_AUTHOR_ID,
    SAVED_CASE_REVIEWS,
    ReviewedExpectedResults,
    SavedCaseReviewSource,
    load_reviewed_expected_results,
)
from incident_platform.evaluation.metrics import ScoringInputError
from incident_platform.evaluation.review_claim_checks import verification_summary
from incident_platform.evaluation.saved_run_coverage import observed_campaign_report
from incident_platform.evaluation.score_saved_runs import score_saved_attempt
from incident_platform.experiments.commands.campaign_setup import (
    CampaignSetup,
    count_check_cases,
    credential_check,
)
from incident_platform.experiments.inputs.build_plan import (
    read_campaign_scope,
)
from incident_platform.experiments.inputs.case_matrix import campaign_matrix
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.runs.b4_progress import (
    B4RoutingTestPlan,
)
from incident_platform.experiments.runs.batches import (
    SavedCampaignReader,
)
from incident_platform.experiments.runs.case_failure_codes import (
    ORIGINAL_INFERENCE_REJECTED,
    ORIGINAL_INFERENCE_TIMEOUT,
    SOURCE_TOOL_FAILED,
)
from incident_platform.experiments.runs.plan_errors import (
    read_saved_plan_error,
)
from incident_platform.experiments.runs.run_selected_cases import (
    DEFAULT_SELECTED_BASELINES,
    CaseRunKey,
    case_run_key,
    select_exact_cases,
    select_run_cells,
    source_tool_failure,
)
from incident_platform.experiments.runs.set_up_case import (
    install_observed_campaign,
)
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.storage.archive import (
    ObservedNativeAttempt,
    _check_attempt,
    _check_selected_b4,
)
from incident_platform.experiments.storage.batch_checkpoints import (
    observed_checkpoint_directory,
)
from incident_platform.experiments.storage.campaign_results import (
    attempt_measurements,
    read_campaign_attempts,
)
from incident_platform.experiments.storage.run_records import (
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_TIMED_OUT,
    RUN_UNRESOLVED,
    STATE_SAVE_UNCONFIRMED,
)
from incident_platform.inference.model import (
    CALL_REJECTED,
    CALL_TIMED_OUT,
    INVALID_ADAPTER_RESPONSE,
    STATUS_ERROR_CODES,
)
from incident_platform.inference.port import OPENAI_REPLY_PROBLEMS
from incident_platform.persistence.adaptive.routing_progress import RouteProgress, failure_location
from incident_platform.tracing.model import FinishedEvent, RoutingResult, VerificationResult


def _measured_summary(values: list[int | None]) -> dict[str, int | None]:
    known = [value for value in values if value is not None]
    return {
        "measured_total": sum(known) if known else None,
        "measured_attempts": len(known),
        "saved_attempts": len(values),
    }


def decision_agreement_detail(
    attempt: ObservedNativeAttempt, reviewed_answers: ReviewedExpectedResults | None,
) -> tuple[float | None, bool, str | None]:
    if reviewed_answers is None:
        return None, False, "reviewed_answers_unavailable"
    if attempt.acceptance is None or attempt.acceptance.result.output is None:
        return None, False, "no_saved_accepted_output"
    try:
        decision_check = score_saved_attempt(attempt, reviewed_answers)
    except (ScoringInputError, ArtifactRejectedError, KeyError):
        return None, True, "score_input_rejected"
    accepted = decision_check.accepted
    if accepted.decision_type_agreement is not None:
        return accepted.decision_type_agreement, False, None
    reason = accepted.unavailable_reason
    if reason not in {
        "original_attempt_not_completed",
        "independent_original_basis_unavailable",
        "saved_acceptance_differs_from_policy_handoff",
    }:
        reason = "score_unavailable"
    return None, False, reason


def _decision_agreement(
    attempt: ObservedNativeAttempt, reviewed_answers: ReviewedExpectedResults | None,
) -> tuple[float | None, bool]:
    agreement, rejected, _ = decision_agreement_detail(attempt, reviewed_answers)
    return agreement, rejected


def load_reviewed_answers(root: Path) -> ReviewedExpectedResults | None:
    if not SAVED_CASE_REVIEWS:
        return None
    try:
        return load_reviewed_expected_results(
            root, review_source=SavedCaseReviewSource(root),
            review_ids=tuple(row[0] for row in SAVED_CASE_REVIEWS),
            content_author_ids=frozenset({ANSWER_AUTHOR_ID}),
        )
    except (ArtifactRejectedError, OSError, ValueError, TypeError, KeyError):
        # A rejected score source must not erase original saved results.
        return None


def summarize_baselines(
    plan: ObservedNativePlan, attempts: tuple[ObservedNativeAttempt, ...] = (),
    *, unfinished_config_id: str | None = None, reviewed_answers: ReviewedExpectedResults | None = None,
    agreements: dict[str, tuple[float | None, bool]] | None = None,
    case_ids: frozenset[str] | None = None,
    baseline_ids: frozenset[str] | None = None,
    exact_cells: frozenset[CaseRunKey] | None = None,
) -> list[dict[str, object]]:
    """Summarize original in-memory outcomes; perform no archive reads."""
    result: list[dict[str, object]] = []
    scheduled = select_run_cells(plan, case_ids, baseline_ids=baseline_ids)
    if exact_cells is not None:
        scheduled = select_exact_cases(scheduled, exact_cells, require_all=False)
    for baseline in dict.fromkeys(config.configuration for config in scheduled):
        planned = {config.config_id for config in scheduled if config.configuration == baseline}
        matched_attempts = [attempt for attempt in attempts if attempt.record.config_id in planned]
        records = [attempt.record for attempt in matched_attempts]
        # Archive order is the validated retry order. Count the latest cell
        # outcome, but count every saved attempt for cost and duration.
        latest = {attempt.record.config_id: attempt for attempt in matched_attempts}
        unfinished_config_ids = {unfinished_config_id} if unfinished_config_id in planned else set()
        settled = [
            attempt for config_id, attempt in latest.items()
            if config_id not in unfinished_config_ids and attempt.record.execution_status in (
                RUN_COMPLETED, RUN_FAILED, RUN_TIMED_OUT, RUN_CANCELLED
            ) and attempt.record.state_commit_status != STATE_SAVE_UNCONFIRMED
        ]
        valid = [
            attempt for attempt in settled
            if attempt.record.execution_status == RUN_COMPLETED and attempt.record.final_outcome is not None
        ]
        outcomes = [
            _decision_agreement(attempt, reviewed_answers) if agreements is None
            else agreements.get(attempt.record.run_id, (None, False))
            for attempt in valid
        ]
        scored = [agreement for agreement, _ in outcomes if agreement is not None]
        rejected_scores = sum(rejected for _, rejected in outcomes)
        result.append({
            "baseline": baseline,
            "planned_cells": len(planned),
            "settled_cells": len(settled),
            "valid_decision_cells": len(valid),
            "failed_cells": len(settled) - len(valid),
            "cells_with_unfinished_attempts": len(unfinished_config_ids),
            "unresolved_cells": len(set(latest) - unfinished_config_ids) - len(settled),
            "missing_cells": len(planned - set(latest) - unfinished_config_ids),
            "saved_attempts": len(records),
            "attempt_wall_duration_ms": _measured_summary([record.duration_ms for record in records]),
            "provider_reported_latency_ms": _measured_summary([
                record.usage.provider_latency_ms.value for record in records
            ]),
            "input_tokens": _measured_summary([record.usage.input_tokens.value for record in records]),
            "output_tokens": _measured_summary([record.usage.output_tokens.value for record in records]),
            "decision_type_score": {
                "value": sum(scored) / len(scored) if scored else None,
                "correct_cells": sum(value == 1 for value in scored),
                "scored_cells": len(scored),
                "unscored_valid_cells": len(valid) - len(scored),
                "rejected_score_inputs": rejected_scores,
                "reviewed_answers_available": reviewed_answers is not None,
            },
            "full_task_accuracy": None,
            "full_task_accuracy_reason": "Reviewed answers score the type of decision.",
        })
    return result


def _observed_default_sets(attempt: ObservedNativeAttempt) -> tuple[tuple[frozenset[float], bool], ...]:
    calls = tuple(
        call.result for call in attempt.calls
        if call.result is not None and call.result.adapter_invoked
    )
    evidence = []
    for name in ("temperature", "top_p"):
        values = [
            item.effective for call in calls for item in call.effective_settings
            if item.name == name and item.requested is None and item.status == "applied"
            and item.effective is not None
        ]
        evidence.append((frozenset(float(value) for value in values), bool(calls) and len(values) == len(calls)))
    return tuple(evidence)


def summarize_matching_defaults(
    attempts: tuple[ObservedNativeAttempt, ...], agreements: dict[str, tuple[float | None, bool]],
    *, baseline_ids: frozenset[str] | None = None,
) -> list[dict[str, object]]:
    """Compare accuracy only when both sides report the same defaults. Keep the recorded values private."""
    latest = {
        (a.record.configuration, a.record.scenario_instance_id, a.record.scenario_input_id,
         a.record.repetition_index, a.record.dt_condition): a for a in attempts
    }
    summaries = []
    for baseline in DEFAULT_SELECTED_BASELINES:
        if baseline_ids is not None and baseline not in baseline_ids:
            continue
        matched = different = unknown = correct_on = correct_off = 0
        for key, on in latest.items():
            if key[0] != baseline or key[-1] != DIGITAL_TWIN_ON:
                continue
            off = latest.get((*key[:-1], DIGITAL_TWIN_OFF))
            if off is None:
                continue
            on_score = agreements.get(on.record.run_id, (None, False))[0]
            off_score = agreements.get(off.record.run_id, (None, False))[0]
            if on_score is None or off_score is None:
                continue
            observed = tuple(zip(_observed_default_sets(on), _observed_default_sets(off), strict=True))
            if any((left and right and left != right) or len(left) > 1 or len(right) > 1
                   for (left, _), (right, _) in observed):
                different += 1
            elif any(not (known_left and known_right) for (_, known_left), (_, known_right) in observed):
                unknown += 1
            else:
                matched += 1
                correct_on += on_score == 1
                correct_off += off_score == 1
        summaries.append({
            "baseline": baseline, "scored_pairs": matched,
            "excluded_different_observed_defaults": different,
            "excluded_unreported_defaults": unknown,
            "dt_on_accuracy": correct_on / matched if matched else None,
            "dt_off_accuracy": correct_off / matched if matched else None,
        })
    return summaries


async def inspect_saved_campaign(setup: CampaignSetup, arguments: argparse.Namespace) -> list[dict[str, object]]:
    """Read earlier archives for reports without starting the run."""
    results: list[dict[str, object]] = []
    authority, bundles = setup.work / "private", setup.work / "bundles"
    for plan in setup.plans:
        condition = plan.configs[0].dt_condition
        if arguments.condition not in ("both", condition):
            continue
        row: dict[str, object] = {
            "condition": condition, **count_check_cases(plan), "status": "not-started",
            "runtime_verified": False, "planned_cells": len(plan.configs), "saved_attempts": 0,
            "missing_cells": len(plan.configs), "has_unfinished_attempt": False,
        }
        if observed_checkpoint_directory(authority, plan).exists():
            arguments.selected_condition = condition
            arguments.error_stage = "checkpoint_inspection"
            credential_check(setup, provider=False)
            installation = await install_observed_campaign(
                plan=plan, repository_root=setup.root, authority_directory=authority,
                bundle_directory=bundles, runtime_config=setup.directory / "runtime.json",
                inspection_only=True,
            )
            try:
                checkpoint = await SavedCampaignReader(
                    installation, authority_directory=authority,
                ).inspect()
                if checkpoint is not None:
                    manifest = checkpoint.verified.manifest
                    row.update(
                        directory=str(checkpoint.directory), manifest_sha256=checkpoint.manifest_sha256,
                        status="saved", runtime_verified=True, planned_cells=manifest.planned_run_count,
                        saved_attempts=len(checkpoint.verified.attempts),
                        missing_cells=len(manifest.missing_or_unexecuted),
                        has_unfinished_attempt=manifest.in_flight is not None,
                    )
            finally:
                await installation.close()
        results.append(row)
    return results


def inference_timeout_detail(
    attempt: ObservedNativeAttempt, headers_by_request: tuple[int | None, ...],
) -> dict[str, str | int | bool | None] | None:
    details = attempt.record.failure_details
    if details is None or details.get("code") != ORIGINAL_INFERENCE_TIMEOUT or not attempt.calls:
        return None
    call = attempt.calls[-1]
    result = call.result
    if result is None or result.status != CALL_TIMED_OUT:
        return None
    invoked = sum(item.result is not None and item.result.adapter_invoked for item in attempt.calls)
    exact_observation = (
        result.requested_model.provider == "openai" and result.adapter_invoked
        and bool(headers_by_request) and len(headers_by_request) == invoked
    )
    stage = details.get("stage")
    return {
        "reason": "application_model_call_deadline_exceeded",
        "phase": stage if stage in ("reasoning", "verification") and isinstance(stage, str) else None,
        "call_index": len(attempt.calls),
        "adapter_invoked": result.adapter_invoked,
        "configured_request_timeout_ms": call.request.timeout_ms,
        "response_headers_observed": headers_by_request[-1] is not None if exact_observation else None,
    }


def build_case_result(
    attempt: ObservedNativeAttempt, score: tuple[float | None, bool],
    *, unavailable_reason: str | None = None, headers_by_request: tuple[int | None, ...] = (),
) -> dict[str, object]:
    record, usage = attempt.record, attempt.record.usage
    agreement, score_rejected = score
    details = record.failure_details
    rejection = None
    planning = (
        read_saved_plan_error(details.get("planning_rejection"))
        if details is not None and details.get("code") in (
            MODEL_PLANNING_OUTPUT_INVALID, MODEL_ROLE_RESPONSE_INVALID,
        ) else None
    )
    if details is not None and details.get("code") == ORIGINAL_INFERENCE_REJECTED and attempt.calls:
        last = attempt.calls[-1].result
        if last is not None and last.status == CALL_REJECTED and last.error is not None:
            code = last.error.code
            stage = details.get("stage")
            rejection = {
                "code": code if code in STATUS_ERROR_CODES[CALL_REJECTED] else None,
                "stage": stage if isinstance(stage, str) and stage in {"reasoning", "verification"} else None,
                "recorded_call_count": len(attempt.calls),
                "adapter_invoked": last.adapter_invoked,
            }
            subtype = last.error.provider_code
            if (last.requested_model.provider == "openai" and code == INVALID_ADAPTER_RESPONSE
                    and subtype in OPENAI_REPLY_PROBLEMS):
                rejection["subtype"] = subtype
    tool_failure = (
        source_tool_failure(attempt.tools, attempt.action_trace)
        if details is not None and details.get("code") == SOURCE_TOOL_FAILED else None
    )
    timeout = inference_timeout_detail(attempt, headers_by_request)
    return {
        "kind": "case_result",
        "condition": record.dt_condition,
        "baseline": record.configuration,
        "case_id": record.scenario_instance_id,
        "repetition": record.repetition_index,
        "status": record.execution_status,
        "final_outcome": record.final_outcome,
        "failure_class": record.failure_class,
        "failure_code": (
            record.failure_details.get("code") if record.failure_details is not None else None
        ),
        "inference_rejection": rejection,
        **({"inference_timeout": timeout} if timeout is not None else {}),
        **({"source_tool_failure": tool_failure} if tool_failure is not None else {}),
        **({"planning_rejection": planning} if planning is not None else {}),
        "wall_duration_ms": record.duration_ms,
        "provider_reported_latency_ms": usage.provider_latency_ms.value,
        "input_tokens": usage.input_tokens.value,
        "output_tokens": usage.output_tokens.value,
        "decision_type_agreement": agreement,
        "decision_type_score_rejected": score_rejected,
        "decision_type_score_reason": unavailable_reason,
        "run_id": record.run_id,
        "config_id": record.config_id,
    }


def b4_routing_label(routing_test_plan: B4RoutingTestPlan | None) -> dict[str, object]:
    if routing_test_plan is None:
        return {"routing_mode": "incident_state_rules"}
    return {
        "routing_mode": "routing_test_rules",
        "authority": routing_test_plan.authority,
        "official_quality_comparison": False,
        "production_authority": False,
    }


from incident_platform.experiments.runs.check_reported_locations import (
    latest_reported_location_coverage,
    reported_location_coverage_enabled,
)


def selected_b4_result(
    attempt: ObservedNativeAttempt, routes: tuple[RouteProgress, ...],
    *, routing_test_plan: B4RoutingTestPlan | None = None,
) -> dict[str, object]:
    record = attempt.record
    adapter_calls = sum(
        call.result is not None and call.result.adapter_invoked for call in attempt.calls
    )
    return {
        "mode": "selected_b4_results",
        **b4_routing_label(routing_test_plan),
        "record_schema_id": record.schema_id,
        "audit_equivalent": False,
        "adapter_model_calls": adapter_calls,
        "policy_only_handoff": adapter_calls == 0 and record.final_outcome == POLICY_HANDOFF,
        "model_call_records": len(attempt.calls),
        "confirmed_router_observations": routes,
        "failure_location": failure_location(
            record.failure_details, adapter_invoked=bool(
                attempt.calls and attempt.calls[-1].result and attempt.calls[-1].result.adapter_invoked
            ),
        ),
        "routing_observations": [
            {"decision": result.decision, "reason_codes": result.reason_codes}
            for event in attempt.action_trace.events if isinstance(event, FinishedEvent)
            and isinstance(result := event.details.result, RoutingResult)
        ],
        "verification_verdicts": [
            result.verdict for event in attempt.action_trace.events if isinstance(event, FinishedEvent)
            and isinstance(result := event.details.result, VerificationResult)
        ],
        "source_receipts": len(attempt.source_receipts),
        **({"reported_location_coverage": latest_reported_location_coverage(
                 tuple(call.request for call in attempt.calls),
             ) or {"status": "planning_input_missing"}}
           if reported_location_coverage_enabled(B4, record.suite_id, ROLE_PLANNING) else {}),
        "semantic_verifier": verification_summary(
            attempt.acceptance.result.verification if attempt.acceptance is not None else None,
        ),
        "acceptance_outcome": attempt.acceptance.result.outcome if attempt.acceptance else None,
    }




def read_campaign_results(
    setup: CampaignSetup,
) -> tuple[tuple[str, ...], tuple[ObservedNativeAttempt, ...]]:
    results = setup.work / "results"
    selected, attempts = read_campaign_attempts(results, setup.plans)
    cases = {case.case_id: case.scenario for case in load_comparison_cases(setup.root)}
    configs = {config.config_id: config for plan in setup.plans for config in plan.configs}
    check = _check_selected_b4 if is_routing_check(setup.template.suite_id) else _check_attempt
    for attempt in attempts:
        config = configs[attempt.record.config_id]
        check(config, attempt, cases[config.scenario.scenario_instance_id])
    return selected, attempts


def campaign_status(setup: CampaignSetup, arguments: argparse.Namespace) -> list[dict[str, object]]:
    selected, attempts = read_campaign_results(setup)
    rows: list[dict[str, object]] = []
    for plan in setup.plans:
        condition = plan.configs[0].dt_condition
        if arguments.condition not in ("both", condition):
            continue
        configs = {config.config_id: config for config in plan.configs}
        missing = set(selected) & configs.keys()
        saved = [attempt for attempt in attempts if attempt.record.dt_condition == condition]
        missing -= {attempt.record.config_id for attempt in saved}
        rows.append({
            "condition": condition,
            "status": "saved" if saved else "no_results_saved",
            "runtime_verified": False,
            "planned_cells": len(set(selected) & configs.keys()),
            "saved_attempts": len(saved),
            "missing_cells": len(missing),
            "missing": [case_run_key(config) for key, config in configs.items() if key in missing],
            "unconfirmed": [
                case_run_key(configs[attempt.record.config_id]) for attempt in saved
                if (attempt.record.execution_status == RUN_UNRESOLVED
                    or attempt.record.state_commit_status == STATE_SAVE_UNCONFIRMED)
            ],
        })
    return rows


async def export_campaign_results(setup: CampaignSetup, arguments: argparse.Namespace) -> dict[str, object]:
    selected, attempts = read_campaign_results(setup)
    saved_by_condition: dict[str, tuple[ObservedNativeAttempt, ...]] = {}
    plans: dict[str, ObservedNativePlan] = {plan.configs[0].dt_condition: plan for plan in setup.plans}
    for condition, plan in plans.items():
        saved = tuple(attempt for attempt in attempts if attempt.record.dt_condition == condition)
        if not saved:
            continue
        arguments.selected_condition = condition
        arguments.error_stage = "credentials"
        credential_check(setup, provider=False)
        arguments.error_stage = "report_export"
        installation = await install_observed_campaign(
            plan=plan, repository_root=setup.root, authority_directory=setup.work / "private",
            bundle_directory=setup.work / "bundles", runtime_config=setup.directory / "runtime.json",
            inspection_only=True,
        )
        try:
            checker = installation.check_recorded_attempt
            assert checker is not None
            configs = {config.config_id: config for config in plan.configs}
            for attempt in saved:
                await checker(configs[attempt.record.config_id], attempt)
        finally:
            await installation.close()
        saved_by_condition[condition] = saved
    if is_routing_check(setup.template.suite_id):
        report: dict[str, object] = {
            "scope": "Results for selected B4 cases",
            "score_unavailable_reason": "Selected B4 cases are not part of a scored comparison.",
            "attempts": [attempt.record.model_dump(mode="json") for attempt in attempts],
            "attempt_measurements": {
                attempt.record.run_id: attempt_measurements(attempt) for attempt in attempts
            },
        }
    else:
        matrix = campaign_matrix(
            setup.root, model_key=setup.template.suite_id,
            repetitions=tuple(item.repetition_index for item in setup.template.repetitions),
        )
        if read_campaign_scope(setup.template.suite_id) == "b4_case_check":
            matrix = replace(matrix, cases=tuple(case for case in matrix.cases if case.in_b4_check))
        report = observed_campaign_report(
            matrix, plans=plans, inspected={}, reviewed_answers=load_reviewed_answers(setup.root),
            saved_attempts=saved_by_condition,
        )
    report["scheduled_config_ids"] = selected
    return report
