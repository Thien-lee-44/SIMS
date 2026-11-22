"""Descriptive DEV30 export from already independently inspected manifest8 views.

This module performs no owner installation, replay, provider call or acceptance.
The archive reader's original ordered retry inventory is a prerequisite.
"""

from collections.abc import Callable, Mapping
from hashlib import sha256

from pydantic import TypeAdapter

from incident_platform.evaluation.campaign_coverage import MetricCoverage, native_metric_coverage
from incident_platform.evaluation.dev30_gold import Dev30GoldSelection
from incident_platform.evaluation.dev30_score_coverage import (
    CampaignScoreCoverage,
    CellDecisionObservations,
    summarize_dev30_scores,
)
from incident_platform.evaluation.dev30_scoring import (
    NativeDecisionDiagnostic,
    score_dev30_observed_attempt,
)
from incident_platform.experiments.dev30_campaign import CONDITIONS, Dev30CampaignMatrix
from incident_platform.experiments.observed_native_archive import InspectedObservedArchive
from incident_platform.experiments.observed_native_records import (
    ObservedNativePlan,
    ObservedNativeRun,
)
from incident_platform.experiments.observed_transport import (
    OPENAI_DEFAULTS_POLICY,
    ObservedGeminiTransport,
    ObservedResponsesTransport,
)


def _paired_telemetry(
    completed: Mapping[tuple[str, int, str], Mapping[str, ObservedNativeRun]],
) -> list[dict[str, object]]:
    """Compare only completed matched tips; never substitute zero for missing usage."""
    result: list[dict[str, object]] = []
    for baseline in ("B1", "B2", "B3", "B4"):
        matched = [
            (row["on"], row["off"]) for key, row in completed.items()
            if key[2] == baseline and set(row) == set(CONDITIONS)
        ]
        row: dict[str, object] = {"configuration": baseline, "completed_pairs": len(matched)}
        measurements: tuple[tuple[str, Callable[[ObservedNativeRun], int | None]], ...] = (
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


def observed_campaign_report(
    matrix: Dev30CampaignMatrix, *, plans: Mapping[str, ObservedNativePlan],
    inspected: Mapping[str, InspectedObservedArchive], gold: Dev30GoldSelection,
) -> dict[str, object]:
    """Keep all planned cells; select only tips from original validated retry order.

    The caller validates the complete independent two-condition plan and invokes
    inspect_observed_archive with its original-owner verifier for every view.
    Pending reservations always suppress resolved scores, including reservations
    with a finalized attempt that has not yet been published into the run list.
    """
    if set(plans) != set(CONDITIONS) or not set(inspected) <= set(plans):
        raise ValueError("observed report requires both independent plans and known conditions")
    expected = {(cell.condition, *cell.key) for cell in matrix.cells}
    planned = {(condition, config.scenario.scenario_instance_id, config.repetition_index,
                config.configuration) for condition, plan in plans.items() for config in plan.configs}
    if planned != expected:
        raise ValueError("observed plans differ from full prospective DEV30 matrix")
    rows: list[dict[str, object]] = []
    observations: list[CellDecisionObservations] = []
    manifests: list[dict[str, object]] = []
    diagnostic_adapter = TypeAdapter(NativeDecisionDiagnostic)
    completed: dict[tuple[str, int, str], dict[str, ObservedNativeRun]] = {}
    gemini_policies: set[str] = set()
    openai_policies: set[str] = set()
    for condition in CONDITIONS:
        plan, view = plans[condition], inspected.get(condition)
        if view is not None and view.manifest.plan != plan:
            raise ValueError("inspected observed view differs from independent plan")
        if view is not None:
            manifests.append({
                "condition": condition, "family": "manifest8",
                "sha256": sha256(view.content["manifest.json"]).hexdigest(),
                "checkpoint_sequence": view.manifest.checkpoint_sequence,
                "original_total_usage": view.manifest.total_attempt_usage.model_dump(mode="json"),
                "artifact_index": [item.model_dump(mode="json") for item in view.manifest.artifact_index],
            })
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
            original = tuple(attempt for attempt in view.attempts
                             if attempt.record.config_id == config.config_id) if view else ()
            diagnostics = tuple(score_dev30_observed_attempt(attempt, gold) for attempt in original)
            pending = view.manifest.in_flight if view else None
            if pending is not None and pending.reservation.config_id != config.config_id:
                pending = None
            if pending is not None:
                status, resolved, reason = "pending", None, "original_reserved_attempt_not_published"
            elif not original:
                status, resolved, reason = "missing_or_unexecuted", None, "planned_cell_has_no_retained_attempt"
            elif original[-1].record.execution_status == "unresolved":
                status, resolved, reason = "unresolved", None, "original_attempt_ownership_unresolved"
            else:
                # Ordered chain and original predecessor edges were checked by the
                # native inspector; this is not a last-file/last-timestamp heuristic.
                status, resolved, reason = original[-1].record.execution_status, original[-1].record.run_id, None
            if exploratory and resolved is not None and status == "completed":
                key = (
                    config.scenario.scenario_instance_id, config.repetition_index, config.configuration,
                )
                completed.setdefault(key, {})[condition] = original[-1].record
            observations.append(CellDecisionObservations(
                condition, config.scenario.scenario_instance_id, config.scenario.scenario_version,
                config.repetition_index, config.configuration, status, diagnostics,
                resolved, reason, config_id=config.config_id,
            ))
            rows.append({
                "dt_condition": condition, "config_id": config.config_id,
                "case_id": config.scenario.scenario_instance_id,
                "scenario_version": config.scenario.scenario_version,
                "repetition_index": config.repetition_index, "configuration": config.configuration,
                "status": status, "resolved_run_id": resolved, "resolution_reason": reason,
                "original_records": [attempt.record.model_dump(mode="json") for attempt in original],
                "decision_diagnostics": [diagnostic_adapter.dump_python(item, mode="json") for item in diagnostics],
                "pending": ({
                    "reservation": pending.reservation.model_dump(mode="json"),
                    "stage": pending.stage, "incident_id": pending.incident_id,
                    "ingestion_trace_id": pending.ingestion_trace_id,
                    "execution": pending.execution.model_dump(mode="json") if pending.execution else None,
                    "completed_original_record": (pending.completed_attempt.record.model_dump(mode="json")
                                                  if pending.completed_attempt else None),
                    "score": None, "score_unavailable_reason": "pending owner publication is not a finalized cell",
                } if pending else None),
            })
    coverage = summarize_dev30_scores(matrix, tuple(observations))
    report: dict[str, object] = {
        "scope": "original-native8-output4-pilot-class-diagnostics; not full-task quality",
        "model_key": matrix.model_key, "planned_original_cells": len(matrix.cells),
        "cells": rows, "manifests": manifests,
        "score_coverage": TypeAdapter(CampaignScoreCoverage).dump_python(coverage, mode="json"),
        "metric_coverage": TypeAdapter(tuple[MetricCoverage, ...]).dump_python(
            native_metric_coverage(), mode="json"),
        "gold_review_scope": gold.review_scope,
        "gold_full_reviewed_case_count": gold.full_reviewed_case_count,
        "selected_case_count": len(matrix.cases),
        "task_scores": None, "task_scores_reason": "pilot class agreement is not native full-task correctness",
        "paired_effects": None, "paired_effects_reason": "descriptive pair availability only; no new estimator",
        "confidence_interval": None,
        "confidence_interval_reason": "DEV30 descriptive coverage does not satisfy the unchanged ADR0029 full statistical input",
    }
    if gemini_policies or openai_policies:
        report["exploratory_paired_telemetry"] = _paired_telemetry(completed)
    if gemini_policies:
        report["settings_evidence"] = {
            "scope": "Gemini exploratory settings evidence",
            "transport": "gemini_generate_content",
            "policies": sorted(gemini_policies),
            "basis": "frozen requested settings; not provider-attested effective settings",
            "effective_settings_attested": False,
        }
    elif openai_policies:
        report["settings_evidence"] = {
            "scope": "OpenAI Responses exploratory provider defaults evidence",
            "transport": "openai_responses",
            "policies": sorted(openai_policies),
            "basis": "frozen requested settings; omitted sampling settings left to the provider",
            "effective_settings_attested": False,
            "provider_default_fields": ["temperature", "top_p"],
        }
    return report
