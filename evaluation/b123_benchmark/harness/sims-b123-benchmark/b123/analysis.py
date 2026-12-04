"""Write tables from paired benchmark rows without making new model requests."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import TypeAlias

from b123.scoring import SETTLED_FAILURE_STATUSES, UNEXECUTED_STATUSES

Record: TypeAlias = Mapping[str, object]
Row: TypeAlias = dict[str, object]
CONFIGURATIONS = ("B1", "B2", "B3")
PAIRS = (("B1", "B2"), ("B2", "B3"), ("B1", "B3"))
PAIRED_METRICS = (
    "synthetic_complete_agreement", "candidate_decision_agreement",
    "accepted_decision_agreement", "native_validation_passed", "candidate_accepted",
    "evidence_group_precision", "evidence_group_recall", "evidence_review_valid",
    "conflict_precision", "conflict_recall", "missing_information_agreement",
    "action_step_coverage", "action_steps_permitted", "duration_ms", "llm_calls",
    "input_tokens", "output_tokens", "estimated_cost_usd",
)
QUALITY_METRICS = (
    "synthetic_complete_agreement", "candidate_decision_agreement",
    "accepted_decision_agreement", "native_validation_passed", "candidate_accepted",
    "evidence_group_precision", "evidence_group_recall", "evidence_references_resolve",
    "evidence_review_valid", "conflict_precision", "conflict_recall", "missing_information_agreement",
    "action_step_coverage", "action_steps_permitted", "model_claim_support_rate",
)
USAGE_METRICS = (
    "duration_ms", "llm_calls", "agent_calls", "tool_calls", "retrieval_calls",
    "input_tokens", "cached_input_tokens", "output_tokens", "estimated_cost_usd", "provider_cost_usd",
)


class AnalysisInputError(ValueError):
    """A result table is not a valid paired study table."""


def _numeric(value: object) -> float | None:
    if isinstance(value, (bool, int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise AnalysisInputError("A measurement must be finite")
        return number
    if value is not None:
        raise AnalysisInputError("A measurement must be numeric or null")
    return None


def _text(row: Record, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise AnalysisInputError(f"{key} must be a nonempty string")
    return value


def _repetition(row: Record) -> int:
    value = row.get("repetition_index")
    if type(value) is not int or value < 1:
        raise AnalysisInputError("repetition_index must be a positive integer")
    return value


def _cell_key(row: Record) -> tuple[str, str, int]:
    return _text(row, "case_id"), _text(row, "configuration"), _repetition(row)


def check_rows(rows: Sequence[Record]) -> None:
    """Require one settled selection or unexecuted row for every planned cell."""
    seen: set[tuple[str, str, int]] = set()
    case_metadata: dict[str, tuple[str, str, str, str]] = {}
    base_splits: dict[str, str] = {}
    for row in rows:
        key = _cell_key(row)
        if key in seen:
            raise AnalysisInputError("Repeated planned cell; select one retry-chain result first")
        seen.add(key)
        if key[1] not in CONFIGURATIONS:
            raise AnalysisInputError("Only B1, B2 and B3 are compared")
        metadata = (_text(row, "base_id"), _text(row, "split"), _text(row, "family"), _text(row, "condition"))
        if key[0] in case_metadata and case_metadata[key[0]] != metadata:
            raise AnalysisInputError("Case metadata changes between compared runs")
        case_metadata[key[0]] = metadata
        base, split, _, _ = metadata
        if base in base_splits and base_splits[base] != split:
            raise AnalysisInputError("A base case occurs in more than one split")
        base_splits[base] = split
        if split not in {"development", "holdout"}:
            raise AnalysisInputError("The split must be development or holdout")
        status = _text(row, "execution_status")
        if status not in UNEXECUTED_STATUSES | SETTLED_FAILURE_STATUSES | {"completed"}:
            raise AnalysisInputError("Unknown execution status")


def _values(rows: Sequence[Record], metric: str) -> list[float]:
    return [number for row in rows if (number := _numeric(row.get(metric))) is not None]


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _group_summary(rows: Sequence[Record], keys: tuple[str, ...]) -> list[Row]:
    groups: dict[tuple[str, ...], list[Record]] = defaultdict(list)
    for row in rows:
        groups[tuple(_text(row, key) for key in keys)].append(row)
    results: list[Row] = []
    for group, items in sorted(groups.items()):
        summary: Row = dict(zip(keys, group, strict=True))
        summary.update({
            "planned_runs": len(items),
            "base_cases": len({_text(item, "base_id") for item in items}),
            "evidence_cases": len({_text(item, "case_id") for item in items}),
            "completed_runs": sum(item.get("execution_status") == "completed" for item in items),
            "failed_runs": sum(item.get("execution_status") in SETTLED_FAILURE_STATUSES for item in items),
            "unexecuted_runs": sum(item.get("execution_status") in UNEXECUTED_STATUSES for item in items),
            "runs_with_declared_reference_issue": sum(bool(item.get("reference_issue")) for item in items),
            "score_scope": "agreement_with_unreviewed_synthetic_answers",
        })
        for metric in QUALITY_METRICS:
            values = _values(items, metric)
            summary[f"{metric}_available"] = len(values)
            summary[f"{metric}_mean_available"] = mean(values) if values else None
            # A complete-plan estimate is unavailable while any cell is unknown.
            summary[f"{metric}_complete_plan_mean"] = mean(values) if len(values) == len(items) else None
        agreements = _values(items, "synthetic_complete_agreement")
        summary["synthetic_complete_agreements"] = int(sum(agreements))
        summary["synthetic_complete_agreement_planned_lower_fraction"] = sum(agreements) / len(items)
        summary["synthetic_complete_agreement_planned_upper_fraction"] = (
            sum(agreements) + len(items) - len(agreements)) / len(items)
        for metric in USAGE_METRICS:
            values = _values(items, metric)
            summary[f"{metric}_available"] = len(values)
            summary[f"{metric}_observed_sum"] = sum(values) if values else None
            summary[f"{metric}_mean_available"] = mean(values) if values else None
            summary[f"{metric}_median_available"] = median(values) if values else None
            summary[f"{metric}_p95_available"] = _percentile(values, 0.95) if values else None
        results.append(summary)
    return results


def _paired_cell_rows(rows: Sequence[Record], left: str, right: str) -> list[tuple[Record | None, Record | None]]:
    table: dict[tuple[str, int], dict[str, Record]] = defaultdict(dict)
    for row in rows:
        table[(_text(row, "case_id"), _repetition(row))][_text(row, "configuration")] = row
    return [(table[key].get(left), table[key].get(right)) for key in sorted(table)]


def _shared_pair(first: Record, second: Record) -> bool:
    left = first.get("comparison_inputs_hash")
    right = second.get("comparison_inputs_hash")
    return isinstance(left, str) and bool(left) and left == right


def _pair_metrics(
    rows: Sequence[Record], split: str, left: str, right: str,
    *, bootstrap_samples: int, bootstrap_seed: int,
) -> list[Row]:
    pairs = _paired_cell_rows(rows, left, right)
    result: list[Row] = []
    all_bases = sorted({_text(row, "base_id") for row in rows})
    for metric in PAIRED_METRICS:
        effects: dict[str, list[float]] = defaultdict(list)
        reasons: set[str] = set()
        missing = 0
        drift = 0
        same = 0
        right_only = 0
        left_only = 0
        both_fail = 0
        for first, second in pairs:
            if first is None or second is None:
                missing += 1
                reasons.add("missing_planned_configuration")
                continue
            if not _shared_pair(first, second):
                drift += 1
                reasons.add("shared_settings_mismatch_or_unavailable")
                continue
            a, b = _numeric(first.get(metric)), _numeric(second.get(metric))
            if a is None or b is None:
                missing += 1
                reasons.add("measurement_unavailable")
                continue
            effects[_text(first, "base_id")].append(b - a)
            if metric == "synthetic_complete_agreement":
                same += int(a == 1 and b == 1)
                right_only += int(a == 0 and b == 1)
                left_only += int(a == 1 and b == 0)
                both_fail += int(a == 0 and b == 0)
        base_values = {base: mean(values) for base, values in sorted(effects.items())}
        if len(base_values) != len(all_bases):
            reasons.add("base_case_incomplete")
        # Each base has equal weight; the selected stress conditions rotate between bases.
        counts: dict[str, int] = defaultdict(int)
        condition_repetitions: dict[str, set[tuple[str, int]]] = defaultdict(set)
        case_repetitions: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        for first, second in pairs:
            item = first if first is not None else second
            if item is not None:
                base = _text(item, "base_id")
                counts[base] += 1
                condition_repetitions[base].add((_text(item, "condition"), _repetition(item)))
                case_repetitions[base][_text(item, "case_id")].add(_repetition(item))
        repetition_coverage = {
            tuple(sorted(tuple(sorted(repeats)) for repeats in cases.values()))
            for cases in case_repetitions.values()
        }
        if len(set(counts.values())) > 1 or len(repetition_coverage) > 1:
            reasons.add("unbalanced_base_case_plan")
        complete = not reasons
        estimate: float | None = mean(list(base_values.values())) if complete else None
        low: float | None = None
        high: float | None = None
        base_effects: object = base_values
        if complete and len(base_values) >= 2:
            values = list(base_values.values())
            rng = random.Random(bootstrap_seed)
            boot = [mean([values[rng.randrange(len(values))] for _ in values])
                    for _ in range(bootstrap_samples)]
            low, high = _percentile(boot, 0.025), _percentile(boot, 0.975)
        elif complete:
            reasons.add("too_few_base_cases_for_interval")
        result.append({
            "split": split, "left": left, "right": right, "contrast": f"{right} minus {left}",
            "metric": metric, "unit": "fraction" if metric in QUALITY_METRICS else metric,
            "planned_pairs": len(pairs), "available_pairs": sum(len(values) for values in effects.values()),
            "unavailable_pairs": missing, "drift_pairs": drift,
            "planned_base_cases": len(all_bases), "available_base_cases": len(base_values),
            "estimate_right_minus_left": estimate, "ci95_low": low, "ci95_high": high,
            "primary_status": "available" if estimate is not None else "unavailable",
            "interval_status": "available" if low is not None else "unavailable",
            "unavailable_reasons": sorted(reasons), "base_effects": base_effects,
            "both_agree": same if metric == "synthetic_complete_agreement" else None,
            "right_only_agrees": right_only if metric == "synthetic_complete_agreement" else None,
            "left_only_agrees": left_only if metric == "synthetic_complete_agreement" else None,
            "neither_agrees": both_fail if metric == "synthetic_complete_agreement" else None,
            "bootstrap_samples": bootstrap_samples, "bootstrap_seed": bootstrap_seed,
            "sampling_unit": "base_case", "multiplicity": "unadjusted_descriptive_intervals",
            "condition_coverage": {base: sorted({condition for condition, _ in coverage})
                                   for base, coverage in sorted(condition_repetitions.items())},
            "estimand": "equal_base_mean_difference_on_declared_selected_cases",
        })
    return result


def paired_tables(rows: Sequence[Record], *, bootstrap_samples: int, bootstrap_seed: int) -> list[Row]:
    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise AnalysisInputError("bootstrap_samples must be a positive integer")
    output: list[Row] = []
    for split in sorted({_text(row, "split") for row in rows}):
        selected = [row for row in rows if row.get("split") == split]
        for left, right in PAIRS:
            output.extend(_pair_metrics(selected, split, left, right,
                                        bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed))
    return output


def stability_table(rows: Sequence[Record]) -> list[Row]:
    groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for row in rows:
        groups[(_text(row, "case_id"), _text(row, "configuration"))].append(row)
    results: list[Row] = []
    for (case_id, configuration), items in sorted(groups.items()):
        completed = [item for item in items if item.get("execution_status") == "completed"]
        candidates = {str(item.get("candidate_decision")) for item in completed if item.get("candidate_decision") is not None}
        accepted = {str(item.get("accepted_decision")) for item in completed if item.get("accepted_decision") is not None}
        full = len(items) >= 2 and len(completed) == len(items)
        results.append({
            "case_id": case_id, "base_id": items[0].get("base_id"), "split": items[0].get("split"),
            "condition": items[0].get("condition"), "configuration": configuration,
            "planned_repetitions": len(items), "completed_repetitions": len(completed),
            "candidate_decision_stable": len(candidates) == 1 if full and len(candidates) and all(
                item.get("candidate_decision") is not None for item in completed) else None,
            "accepted_decision_stable": len(accepted) == 1 if full and len(accepted) and all(
                item.get("accepted_decision") is not None for item in completed) else None,
            "candidate_decisions": sorted(candidates), "accepted_decisions": sorted(accepted),
            "limitation": ("At least two completed repetitions are needed to assess stability."
                           if len(items) < 2 else "A stable answer can still be wrong."),
        })
    return results


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv_cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return value


def _write_csv(path: Path, rows: Sequence[Record]) -> None:
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows({key: _csv_cell(value) for key, value in row.items()} for row in rows)


def _markdown_report(summary: Sequence[Record], progress: Record) -> str:
    text = [
        "# B1–B3 saved-run summary", "",
        ("Scores below compare outputs with authored synthetic expected answers. "
         "They are not independently reviewed operational accuracy."), "",
        (f"Planned: {progress['planned_runs']}; completed: {progress['completed_runs']}; "
         f"failed: {progress['failed_runs']}; not finished: {progress['unexecuted_runs']}."), "",
        ("The development and evaluation sets are reported separately. "
         "The saved split name holdout identifies the evaluation set; its inputs and source rules "
         "were inspected during benchmark correction. It is not a wholly unseen validation sample."), "",
        "| Split | Setup | Planned | Complete | Failed | Synthetic complete agreement |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        rate = row.get("synthetic_complete_agreement_complete_plan_mean")
        if isinstance(rate, (int, float)):
            formatted = f"{float(rate) * 100:.1f}%"
        elif row.get("unexecuted_runs", 0):
            formatted = "Unavailable: unfinished runs"
        elif row.get("runs_with_declared_reference_issue", 0):
            formatted = "Unavailable: declared reference issue"
        else:
            formatted = "Unavailable: missing measurement"
        text.append(f"| {row['split']} | {row['configuration']} | {row['planned_runs']} | "
                    f"{row['completed_runs']} | {row['failed_runs']} | {formatted} |")
    text.extend([
        "", "## Interpretation", "",
        ("The complete synthetic score requires the native output checks, an accepted candidate, "
        "the expected decision, citation coverage, a valid common evidence-review annotation, "
        "conflict and required-information agreement, "
         "and the expected procedure-step references. It does not independently judge free-text actions."), "",
        ("Conflict and missing-information scores use the same benchmark-only annotation in all three arms. "
         "They are not inferred from State-only fields or from citations occurring together. "
         "The native semantic verifier assesses the inner output, not this annotation."), "",
        ("`paired_differences.csv` gives right-minus-left differences with percentile intervals "
        "from resampling whole base cases. The declared repetitions and three selected evidence variants are kept "
        "inside each base case. Stress conditions rotate between bases according to the selected-case manifest. "
        "Each base receives equal weight. Incomplete or mismatched pairs block the primary interval. "
         "Intervals are descriptive and have no correction for multiple endpoints."), "",
        ("`summary_by_split.csv` reports available-value means with their counts. "
        "A complete-plan mean stays empty when any required value is unknown. "
         "The lower and upper planned fractions show progress; they are not confidence intervals."), "",
        ("Provider failures, timeouts and cancellations remain unsuccessful task deliveries. "
         "Unexecuted runs remain unknown. No failed case is removed to improve a reported rate."), "",
        ("A declared reference issue in air_handler_fan_fault.conflicting leaves its decision, "
         "conflict, missing-information and complete-agreement scores unavailable. "
         "All three planned development runs remain in the tables, including their execution "
         "failures, native checks, source measurements, duration and cost."), "",
        ("Resource totals use the usage scope recorded by the runner. The selected reply comes "
        "from its recorded attempt; resuming reuses saved responses and does not create a new repetition. "
         "Unknown provider usage stays empty. Estimated cost is separate from billed cost."), "",
        ("The model verifier is part of SIMS. Its claim checks are reported as model observations, "
         "not independent labels or proof that B3 is better."), "",
    ])
    return "\n".join(text)


def export_analysis(
    rows: Sequence[Record], output_dir: Path, *, bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20261202,
) -> Row:
    """Export all planned cells, grouped measures and paired base-case intervals."""
    check_rows(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=_cell_key)
    summary = _group_summary(ordered, ("split", "configuration"))
    by_family = _group_summary(ordered, ("split", "family", "configuration"))
    by_condition = _group_summary(ordered, ("split", "condition", "configuration"))
    paired = paired_tables(ordered, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)
    stability = stability_table(ordered)
    progress: Row = {
        "planned_runs": len(rows),
        "completed_runs": sum(row.get("execution_status") == "completed" for row in rows),
        "failed_runs": sum(row.get("execution_status") in SETTLED_FAILURE_STATUSES for row in rows),
        "unexecuted_runs": sum(row.get("execution_status") in UNEXECUTED_STATUSES for row in rows),
        "unique_base_cases": len({_text(row, "base_id") for row in rows}),
        "unique_evidence_cases": len({_text(row, "case_id") for row in rows}),
        "full_operational_correctness": None,
        "independent_answer_review": "not_available",
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": bootstrap_seed,
        "quality_sets_pooled": False,
    }
    for name, table in (("per_run", ordered), ("summary_by_split", summary),
                        ("summary_by_family", by_family), ("summary_by_condition", by_condition),
                        ("paired_differences", paired), ("stability", stability)):
        _write_csv(output_dir / f"{name}.csv", table)
        _write_json(output_dir / f"{name}.json", table)
    _write_json(output_dir / "progress.json", progress)
    (output_dir / "REPORT.md").write_text(_markdown_report(summary, progress), encoding="utf-8")
    return progress
