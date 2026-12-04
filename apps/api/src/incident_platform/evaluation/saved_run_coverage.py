"""Show which planned results are saved and which are missing."""

from collections.abc import Callable, Mapping

from pydantic import TypeAdapter

from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.evaluation.campaign_coverage import MetricCoverage, run_metric_coverage
from incident_platform.evaluation.case_answers import ReviewedExpectedResults
from incident_platform.evaluation.run_score_coverage import (
    CampaignScoreCoverage,
    CellDecisionObservations,
    summarize_run_scores,
)
from incident_platform.evaluation.score_saved_runs import (
    SavedDecisionDetails,
    score_saved_attempt,
)
from incident_platform.experiments.inputs.case_matrix import CampaignMatrix
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_CONDITIONS,
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedNativePlan,
    ObservedNativeRun,
    ObservedRoleConfiguration,
    SelectedB4Run,
)
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_DEFAULTS_POLICY,
    ObservedGeminiTransport,
    ObservedResponsesTransport,
)
from incident_platform.experiments.storage.archive import (
    InspectedObservedArchive,
    ObservedNativeAttempt,
)
from incident_platform.experiments.storage.campaign_results import attempt_measurements
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    RUN_UNRESOLVED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
)

type SavedRun = ObservedNativeRun | SelectedB4Run


def _paired_telemetry(
    completed: Mapping[tuple[str, int, str], Mapping[str, SavedRun]],
) -> list[dict[str, object]]:
    """Compare only completed matched tips; never substitute zero for missing usage."""
    result: list[dict[str, object]] = []
    for baseline in (B1, B2, B3, B4):
        matched = [
            (row[DIGITAL_TWIN_ON], row[DIGITAL_TWIN_OFF]) for key, row in completed.items()
            if key[2] == baseline and set(row) == set(DIGITAL_TWIN_CONDITIONS)
        ]
        row: dict[str, object] = {"configuration": baseline, "completed_pairs": len(matched)}
        measurements: tuple[tuple[str, Callable[[SavedRun], int | None]], ...] = (
            ("duration_ms", lambda item: item.duration_ms),
            ("input_tokens", lambda item: item.usage.input_tokens.value),
            ("output_tokens", lambda item: item.usage.output_tokens.value),
        )
        for label, extract in measurements:
            values = [
                (on, off) for a, b in matched
                if (on := extract(a)) is not None and (off := extract(b)) is not None
            ]
            row[label] = {
                "measured_pairs": len(values),
                "dt_on_mean": sum(on for on, _ in values) / len(values) if values else None,
                "dt_off_mean": sum(off for _, off in values) / len(values) if values else None,
            }
        result.append(row)
    return result


def pair_saved_b3_b4(
    plan: ObservedNativePlan, view: InspectedObservedArchive,
) -> list[dict[str, object]]:
    """Join verified campaign results by the inputs shared by both workflows."""
    if view.manifest.plan != plan:
        raise ValueError("inspected view differs from the comparison plan")
    unfinished = view.manifest.in_flight
    return _pair_finished_attempts(
        plan, view.attempts, unfinished.reservation.config_id if unfinished is not None else None,
    )


def _pair_finished_attempts(
    plan: ObservedNativePlan, attempts: tuple[ObservedNativeAttempt, ...],
    unfinished_config_id: str | None = None,
) -> list[dict[str, object]]:
    tips = {attempt.record.config_id: attempt for attempt in attempts
            if attempt.record.config_id != unfinished_config_id}
    candidates: dict[tuple[str, str, int], dict[str, ObservedNativeConfig]] = {}
    for config in plan.configs:
        tip = tips.get(config.config_id)
        if (config.configuration in (B3, B4) and tip is not None
                and tip.record.execution_status == RUN_COMPLETED
                and tip.record.state_commit_status == STATE_SAVED):
            key = (config.dt_condition, config.scenario.scenario_instance_id, config.repetition_index)
            candidates.setdefault(key, {})[config.configuration] = config

    pairs: list[dict[str, object]] = []
    for (condition, case_id, repetition), group in candidates.items():
        fixed, adaptive = group.get(B3), group.get(B4)
        if fixed is None or adaptive is None:
            continue
        first, second = fixed.configuration_specific, adaptive.configuration_specific
        if (fixed.scenario != adaptive.scenario or fixed.randomness != adaptive.randomness
                or fixed.common_factors != adaptive.common_factors
                or not isinstance(first, ObservedRoleConfiguration)
                or not isinstance(second, ObservedRoleConfiguration)
                or first.roles != second.roles
                or first.initial_state_declarations != second.initial_state_declarations
                or any(getattr(first.orchestration, field) != getattr(second.orchestration, field)
                       for field in RoleExecutionPolicy.model_fields)):
            continue
        records = (tips[fixed.config_id].record, tips[adaptive.config_id].record)
        if (all(record.usage.llm_calls.value for record in records)
                and (records[0].seed, records[0].seed_support) != (records[1].seed, records[1].seed_support)):
            continue
        pairs.append({
            "case_id": case_id, "scenario_input_id": fixed.scenario.scenario_input_id,
            "dt_condition": condition, "repetition_index": repetition,
            **{record.configuration.lower(): {
                "run_id": record.run_id, "outcome": record.final_outcome,
                "duration_ms": record.duration_ms,
                "model_calls": record.usage.llm_calls.value,
                "input_tokens": record.usage.input_tokens.value,
                "output_tokens": record.usage.output_tokens.value,
            } for record in records},
        })
    return pairs


def observed_campaign_report(
    matrix: CampaignMatrix, *, plans: Mapping[str, ObservedNativePlan],
    inspected: Mapping[str, InspectedObservedArchive], reviewed_answers: ReviewedExpectedResults | None,
    saved_attempts: Mapping[str, tuple[ObservedNativeAttempt, ...]] | None = None,
) -> dict[str, object]:
    """Keep all planned cells; select only tips from original validated retry order.

    The caller validates the complete independent two-condition plan and invokes
    load_saved_run with the original run verifier for every view.
    A reserved attempt without a final result keeps its score unavailable, including reservations
    with a finalized attempt that has not yet been published into the run list.
    """
    saved = saved_attempts or {}
    if (set(plans) != set(DIGITAL_TWIN_CONDITIONS) or not (set(inspected) | set(saved)) <= set(plans)
            or set(inspected) & set(saved)):
        raise ValueError("observed report requires both independent plans and known conditions")
    expected = {(cell.condition, *cell.key) for cell in matrix.cells}
    planned = {(condition, config.scenario.scenario_instance_id, config.repetition_index,
                config.configuration) for condition, plan in plans.items() for config in plan.configs}
    if planned != expected:
        raise ValueError("The saved plans differ from the required case and run settings.")
    rows: list[dict[str, object]] = []
    observations: list[CellDecisionObservations] = []
    manifests: list[dict[str, object]] = []
    decision_check_adapter = TypeAdapter(SavedDecisionDetails)
    completed: dict[tuple[str, int, str], dict[str, SavedRun]] = {}
    gemini_policies: set[str] = set()
    openai_policies: set[str] = set()
    for condition in DIGITAL_TWIN_CONDITIONS:
        plan, view = plans[condition], inspected.get(condition)
        if view is not None and view.manifest.plan != plan:
            raise ValueError("inspected observed view differs from independent plan")
        if view is not None:
            manifests.append({
                "condition": condition, "family": view.manifest.schema_id,
                "sha256": hash_bytes(view.content["manifest.json"]),
                "checkpoint_sequence": view.manifest.checkpoint_sequence,
                "original_total_usage": view.manifest.total_attempt_usage.model_dump(mode="json"),
                "artifact_index": [item.model_dump(mode="json") for item in view.manifest.artifact_index],
            })
        attempts = view.attempts if view is not None else saved.get(condition, ())
        for config in plan.configs:
            transport = config.common_factors.transport
            if isinstance(transport, ObservedGeminiTransport):
                gemini_policies.add(transport.settings_evidence_policy)
                exploratory = True
            elif (
                isinstance(transport, ObservedResponsesTransport)
                and transport.settings_evidence_policy == OPENAI_DEFAULTS_POLICY
            ):
                openai_policies.add(OPENAI_DEFAULTS_POLICY)
                exploratory = True
            else:
                exploratory = False
            original = tuple(attempt for attempt in attempts if attempt.record.config_id == config.config_id)
            decision_checks = (
                tuple(score_saved_attempt(attempt, reviewed_answers) for attempt in original)
                if reviewed_answers is not None
                else ()
            )
            unfinished_attempt = view.manifest.in_flight if view else None
            if unfinished_attempt is not None and unfinished_attempt.reservation.config_id != config.config_id:
                unfinished_attempt = None
            if unfinished_attempt is not None:
                status, resolved, reason = "result_unconfirmed", None, "original_reserved_attempt_not_published"
            elif not original:
                status, resolved, reason = "missing_or_unexecuted", None, "planned_case_has_no_saved_attempt"
            elif (original[-1].record.execution_status == RUN_UNRESOLVED
                  or original[-1].record.state_commit_status == STATE_SAVE_UNCONFIRMED):
                status, resolved, reason = "unresolved", None, "saved_attempt_unresolved"
            else:
                # Ordered chain and original predecessor edges were checked by the
                # native inspector; this is not a last-file/last-timestamp heuristic.
                status, resolved, reason = original[-1].record.execution_status, original[-1].record.run_id, None
            if exploratory and resolved is not None and status == RUN_COMPLETED:
                key = (
                    config.scenario.scenario_instance_id, config.repetition_index, config.configuration,
                )
                completed.setdefault(key, {})[condition] = original[-1].record
            observations.append(CellDecisionObservations(
                condition, config.scenario.scenario_instance_id, config.scenario.scenario_input_id,
                config.repetition_index, config.configuration, status, decision_checks,
                resolved, reason, config_id=config.config_id,
            ))
            rows.append({
                "dt_condition": condition, "config_id": config.config_id,
                "case_id": config.scenario.scenario_instance_id,
                "scenario_input_id": config.scenario.scenario_input_id,
                "repetition_index": config.repetition_index, "configuration": config.configuration,
                "status": status, "resolved_run_id": resolved, "resolution_reason": reason,
                "original_records": [attempt.record.model_dump(mode="json") for attempt in original],
                "attempt_measurements": {
                    attempt.record.run_id: attempt_measurements(attempt) for attempt in original
                },
                "decision_checks": [decision_check_adapter.dump_python(item, mode="json") for item in decision_checks],
                "unfinished_attempt": ({
                    "reservation": unfinished_attempt.reservation.model_dump(mode="json"),
                    "stage": unfinished_attempt.stage, "incident_id": unfinished_attempt.incident_id,
                    "ingestion_trace_id": unfinished_attempt.ingestion_trace_id,
                    "execution": unfinished_attempt.execution.model_dump(mode="json") if unfinished_attempt.execution else None,
                    "completed_original_record": (unfinished_attempt.completed_attempt.record.model_dump(mode="json")
                                                  if unfinished_attempt.completed_attempt else None),
                    "score": None, "score_unavailable_reason": "The run service has yet to save a final result.",
                } if unfinished_attempt else None),
            })
    score_coverage = None
    if reviewed_answers is not None:
        coverage = summarize_run_scores(matrix, tuple(observations))
        score_coverage = TypeAdapter(CampaignScoreCoverage).dump_python(coverage, mode="json")
    report: dict[str, object] = {
        "scope": "Saved run coverage and decision agreement",
        "model_key": matrix.model_key, "planned_original_cells": len(matrix.cells),
        "cells": rows, "manifests": manifests,
        "score_coverage": score_coverage,
        "metric_coverage": TypeAdapter(tuple[MetricCoverage, ...]).dump_python(
            run_metric_coverage(), mode="json"),
        "answer_review_scope": reviewed_answers.review_scope if reviewed_answers is not None else None,
        "reviewed_answer_count": reviewed_answers.full_reviewed_case_count if reviewed_answers is not None else 0,
        "selected_case_count": len(matrix.cases),
        "task_scores": None, "task_scores_reason": "Decision agreement covers the decision type only",
        "b3_b4_pairs": [
            pair for condition in DIGITAL_TWIN_CONDITIONS
            for pair in (
                pair_saved_b3_b4(plans[condition], inspected[condition]) if condition in inspected
                else _pair_finished_attempts(plans[condition], saved.get(condition, ()))
            )
        ],
        "paired_effects": None, "paired_effects_reason": "descriptive pair availability only; no new estimator",
        "confidence_interval": None,
        "confidence_interval_reason": "The confidence interval needs all cases in the paired-run plan.",
    }
    if reviewed_answers is None:
        report["score_unavailable_reason"] = "Scoring needs two independent reviews of the current answers."
    if gemini_policies or openai_policies:
        report["exploratory_paired_telemetry"] = _paired_telemetry(completed)
    if gemini_policies:
        report["settings_evidence"] = {
            "scope": "Gemini exploratory settings evidence",
            "transport": "gemini_generate_content",
            "policies": sorted(gemini_policies),
            "basis": "requested settings saved with the run",
            "effective_settings_attested": False,
        }
    elif openai_policies:
        report["settings_evidence"] = {
            "scope": "OpenAI Responses exploratory provider defaults evidence",
            "transport": "openai_responses",
            "policies": sorted(openai_policies),
            "basis": "Saved request settings. The provider chose any sampling settings the request left out.",
            "effective_settings_attested": False,
            "provider_default_fields": ["temperature", "top_p"],
        }
    return report
