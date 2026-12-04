"""Pool saved, paired case scores without calling a model or changing scores."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import TypeGuard

from .common import JsonObject, load_json, read_jsonl, sha256_file, write_json
from .dataset import data_hash
from .paths import output_directory
from .scoring import FINISHED_STATUSES, METHODS, quantile, write_csv

CASE_METADATA = ("building_id", "group", "layout_group", "split", "room_count")
QUALITY_METRICS = (
    "task_success",
    "valid_decision",
    "decision_produced",
    "status_correct",
    "outcome_correct",
    "location_exact",
    "monitor_exact",
    "measurement_selection_correct",
    "required_actions_met",
    "action_targets_correct",
    "appropriate_handoff",
    "appropriate_information_request",
    "excessive_handoff",
    "unexpected_abstention",
    "unsupported_fault_status",
    "false_normal_status",
    "nonexistent_entity_decision",
    "first_proposal_task_success",
    "first_proposal_valid_decision",
    "first_proposal_decision_produced",
    "first_proposal_status_correct",
    "first_proposal_measurement_selection_correct",
)
COUNT_METRICS = (
    "missed_rooms",
    "extra_rooms",
    "unreported_required_rooms",
    "forbidden_action_count",
    "unlisted_action_count",
    "action_target_error_count",
    "wrong_measurement_count",
    "decision_proposals",
)
RESOURCE_METRICS = (
    "wall_seconds",
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "process_cpu_seconds",
    "tool_calls",
    "model_calls",
    "sensor_reads",
    "query_wall_seconds",
    "context_setup_seconds",
    "attempt_count",
)
SHARED_FIELDS = (
    "engine_mode",
    "source_hash",
    "provider",
    "reported_model_at_start",
    "immutable_provider_revision",
    "methods",
    "repeats",
    "order_seed",
    "generation",
    "context",
    "limits",
)


def _number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _object(path: Path) -> JsonObject:
    value = load_json(path)
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain an object")
    return value


def _rows(path: Path) -> list[JsonObject]:
    value = load_json(path)
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise TypeError("Per-case scores must contain a list of objects")
    return value


def _check_comparison(record: JsonObject) -> None:
    if record.get("comparison_valid") is False or record.get("model_drift_detected") is True:
        raise ValueError("Saved results have model or shared-setting drift; keep them separate")


def _shared_profile(summary: JsonObject, run: JsonObject) -> JsonObject:
    profile: JsonObject = {}

    def add(field: str, value: object) -> None:
        if value is None:
            return
        if field in profile and profile[field] != value:
            raise ValueError(f"Run metadata and scored summary differ for {field}")
        profile[field] = value

    for record in (summary, run):
        _check_comparison(record)
        for field in SHARED_FIELDS[:5]:
            if field in record:
                add(field, record[field])
        config = record.get("config")
        if isinstance(config, dict):
            for field in ("methods", "repeats", "order_seed", "generation", "context"):
                if field in config:
                    add(field, config[field])
            limits = config.get("limits")
            if isinstance(limits, dict):
                # A total spending stop changes how far a run gets, not the per-case loop.
                add(
                    "limits",
                    {
                        key: value
                        for key, value in limits.items()
                        if key != "estimated_cost_limit_usd"
                    },
                )
        preparation = record.get("context_preparation")
        if isinstance(preparation, dict):
            add("source_hash", preparation.get("source_hash"))
    return profile


def _check_row(row: JsonObject, cases: dict[str, JsonObject]) -> None:
    case_id, method = row.get("case_id"), row.get("method")
    if not isinstance(case_id, str) or case_id not in cases:
        raise ValueError("A scored case has no matching workspace input")
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("Per-case scores contain an unknown method")
    if type(row.get("repeat")) is not int or row["repeat"] != 0:
        raise ValueError("Pooled summaries require exactly one pass, repeat zero")
    if row.get("status") not in FINISHED_STATUSES | {"not_started", "in_progress"}:
        raise ValueError("Per-case scores contain an unknown execution status")
    for field in CASE_METADATA:
        if field not in row or row[field] != cases[case_id].get(field):
            raise ValueError("Per-case metadata differs from the supplied inputs")
    if row["split"] != "evaluation":
        raise ValueError("Pooled comparison requires evaluation cases")
    for field in ("task_success", "valid_decision"):
        if type(row.get(field)) is not bool:
            raise ValueError(f"Per-case scores must contain a boolean {field}")
    for field in QUALITY_METRICS:
        if row.get(field) is not None and type(row[field]) is not bool:
            raise ValueError(f"Quality metric is not a boolean: {field}")
    for field in COUNT_METRICS + RESOURCE_METRICS:
        value = row.get(field)
        if value is not None and (not _number(value) or value < 0):
            raise ValueError(f"Measurement must be nonnegative and finite: {field}")
    _check_comparison(row)


def _aggregate(quality_rows: list[JsonObject], resource_rows: list[JsonObject]) -> JsonObject:
    result: JsonObject = {
        "quality_cases": len(quality_rows),
        "quality_buildings": len({row["building_id"] for row in quality_rows}),
        "resource_cases": len(resource_rows),
    }
    for field in QUALITY_METRICS:
        values = [row[field] for row in quality_rows if row.get(field) is not None]
        result[field + "_count"] = sum(values)
        result[field + "_n"] = len(values)
        result[field + "_rate"] = mean(values) if values else None
    for field in COUNT_METRICS:
        values = [row[field] for row in quality_rows if row.get(field) is not None]
        result[field + "_sum"] = sum(values)
        result[field + "_n"] = len(values)
        result[field + "_mean"] = mean(values) if values else None
    for field in RESOURCE_METRICS:
        values = [row[field] for row in resource_rows if _number(row.get(field))]
        result[field + "_n"] = len(values)
        result[field + "_mean"] = mean(values) if values else None
        if field in {"wall_seconds", "total_tokens"}:
            result[field + "_p50"] = quantile(values, 0.5)
            result[field + "_p95"] = quantile(values, 0.95)
            result[field + "_max"] = max(values) if values else None
    return result


def _inclusion(
    by_case: dict[str, list[JsonObject]],
    cases: dict[str, JsonObject],
) -> tuple[list[JsonObject], set[str], set[str], set[str]]:
    included: list[JsonObject] = []
    quality_ids: set[str] = set()
    resource_ids: set[str] = set()
    finished_ids: set[str] = set()
    for case_id, rows in sorted(by_case.items()):
        if len(rows) != len(METHODS) or {row["method"] for row in rows} != set(METHODS):
            raise ValueError("Every planned case needs exactly six method rows")
        finished = all(row["status"] in FINISHED_STATUSES for row in rows)
        if finished:
            finished_ids.add(case_id)
        valid = finished and all(
            row["status"] == "completed" and row["valid_decision"] is True for row in rows
        )
        if valid:
            quality_ids.add(case_id)
        resources = valid and all(
            row.get("operational_measurements_complete") is True
            and row.get("usage_available") is True
            and _number(row.get("wall_seconds"))
            and _number(row.get("total_tokens"))
            for row in rows
        )
        if resources:
            resource_ids.add(case_id)
        if valid:
            reason = "included_valid_final_outputs_all_six_methods"
        elif finished:
            reason = "execution_or_final_output_error_in_one_or_more_methods"
        elif any(row["status"] != "not_started" for row in rows):
            reason = "incomplete_six_method_case"
        else:
            reason = "six_method_case_not_started"
        input_bytes = json.dumps(
            cases[case_id], sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        included.append(
            {
                "case_id": case_id,
                "source_wave": rows[0]["source_wave"],
                **{field: rows[0][field] for field in CASE_METADATA},
                "quality_included": valid,
                "resources_included": resources,
                "quality_reason": reason,
                "resources_reason": (
                    "common_complete_usage_and_wall_measurements"
                    if resources
                    else "incomplete_operational_totals_in_one_or_more_methods"
                    if valid
                    else "outside_quality_population"
                ),
                "method_statuses": "; ".join(
                    row["method"] + "=" + row["status"]
                    for row in sorted(rows, key=lambda item: item["method"])
                ),
                "error_methods": "; ".join(
                    row["method"] + "=" + row["status"]
                    for row in rows
                    if row["status"] in FINISHED_STATUSES
                    and (row["status"] != "completed" or row["valid_decision"] is not True)
                ),
                "input_case_sha256": hashlib.sha256(input_bytes).hexdigest(),
            }
        )
    return included, quality_ids, resource_ids, finished_ids


def _paired(quality: list[JsonObject], quality_ids: set[str]) -> list[JsonObject]:
    typed = {row["case_id"]: row["task_success"] for row in quality if row["method"] == "typed_dt"}
    pairs: list[JsonObject] = []
    for method in METHODS:
        if method == "typed_dt":
            continue
        other = {row["case_id"]: row["task_success"] for row in quality if row["method"] == method}
        counts = Counter((typed[case_id], other[case_id]) for case_id in quality_ids)
        pairs.append(
            {
                "comparator": method,
                "n": len(quality_ids),
                "both_correct": counts[True, True],
                "typed_only_correct": counts[True, False],
                "other_only_correct": counts[False, True],
                "both_unsuccessful": counts[False, False],
                "difference_percentage_points": (
                    100 * (counts[True, False] - counts[False, True]) / len(quality_ids)
                    if quality_ids
                    else None
                ),
                "interpretation": "descriptive pooled selected synthetic cases with valid matched outputs",
            }
        )
    return pairs


def summarize_runs(root: Path, run_dirs: list[Path], output: Path) -> dict[str, object]:
    """Write one matched analysis for existing scored runs with disjoint case IDs."""
    root = root.resolve()
    output = output_directory(output)
    if output.is_relative_to(root / "data"):
        raise ValueError("Keep summary output outside the workspace data folder")
    if not run_dirs:
        raise ValueError("Provide at least one scored run folder")
    folders = [folder.resolve() for folder in run_dirs]
    if len(set(folders)) != len(folders):
        raise ValueError("The same run folder was supplied more than once")
    case_file = root / "data/inputs/cases.jsonl"
    answer_file = root / "data/answers/answers.jsonl"
    if not case_file.is_file() or not answer_file.is_file():
        raise ValueError("Generate the matching workspace inputs before summarizing")
    inputs = read_jsonl(case_file)
    cases = {case["case_id"]: case for case in inputs}
    if not inputs or len(cases) != len(inputs):
        raise ValueError("Input case IDs are missing or repeated")
    expected = {"data_hash": data_hash(root), "answer_file_sha256": sha256_file(answer_file)}
    rows: list[JsonObject] = []
    by_case: defaultdict[str, list[JsonObject]] = defaultdict(list)
    case_ids: set[str] = set()
    seen_slots: set[tuple[str, str, int]] = set()
    source_hashes: JsonObject = {}
    profiles: list[JsonObject] = []
    source_runs: list[JsonObject] = []
    labels: set[str] = set()
    for folder in folders:
        label = folder.name
        suffix = 1
        while label in labels:
            suffix += 1
            label = f"{folder.name}-{suffix}"
        labels.add(label)
        score_path, summary_path = (
            folder / "analysis/per_case.json",
            folder / "analysis/summary.json",
        )
        if not score_path.is_file() or not summary_path.is_file():
            raise ValueError("A run has no scored analysis; run score before summarize")
        current, summary = _rows(score_path), _object(summary_path)
        if not current:
            raise ValueError("A scored run has no planned method rows")
        for field, checksum in expected.items():
            if summary.get(field) != checksum:
                raise ValueError(f"Saved {field} differs from the workspace inputs or answers")
        if summary.get("methods", list(METHODS)) != list(METHODS):
            raise ValueError("Scored summary must contain the six declared methods in plan order")
        if summary.get("repetitions", [0]) != [0]:
            raise ValueError("Pooled summaries require one saved pass per case")
        if summary.get("planned_records", len(current)) != len(current):
            raise ValueError("Saved row count differs from the scored summary")
        run_path = folder / "run.json"
        if not run_path.is_file():
            run_path = folder / "run/run.json"
        run = _object(run_path) if run_path.is_file() else {}
        for field, checksum in expected.items():
            if field in run and run[field] != checksum:
                raise ValueError(f"Run metadata differs from its scored summary for {field}")
        if run.get("run_id") and summary.get("run_id") and run["run_id"] != summary["run_id"]:
            raise ValueError("Run identity differs from the scored summary")
        profile = _shared_profile(summary, run)
        profiles.append(profile)
        current_ids: set[str] = set()
        for item in current:
            _check_row(item, cases)
            case_id, method, repeat = item["case_id"], item["method"], item["repeat"]
            if case_id in case_ids:
                raise ValueError("Case IDs overlap across run folders; do not pool them")
            current_ids.add(case_id)
            slot = case_id, method, repeat
            if slot in seen_slots:
                raise ValueError("Duplicate method/case/repetition record")
            seen_slots.add(slot)
            if (
                item.get("engine_mode") is not None
                and profile.get("engine_mode") is not None
                and item["engine_mode"] != profile["engine_mode"]
            ):
                raise ValueError("Per-case execution mode differs from the run")
            row = dict(item, source_wave=label)
            rows.append(row)
            by_case[case_id].append(row)
        if summary.get("case_count", len(current_ids)) != len(current_ids):
            raise ValueError("Saved case count differs from the scored summary")
        case_ids.update(current_ids)
        source_hashes[label + "/analysis/per_case.json"] = sha256_file(score_path)
        source_hashes[label + "/analysis/summary.json"] = sha256_file(summary_path)
        source_runs.append(
            {
                "source_wave": label,
                "folder": str(folder),
                "run_id": summary.get("run_id"),
                "run_metadata_available": bool(run),
                "shared_fields_not_provided": [
                    field for field in SHARED_FIELDS if field not in profile
                ],
            }
        )
    checked_fields: JsonObject = {}
    for field in SHARED_FIELDS:
        values = [profile[field] for profile in profiles if field in profile]
        if values and any(value != values[0] for value in values[1:]):
            raise ValueError(f"Shared reasoning settings or provider differ: {field}")
        checked_fields[field] = {
            "runs_with_value": len(values),
            "run_count": len(profiles),
            "all_runs_provide_value": len(values) == len(profiles),
        }
    inclusion, quality_ids, resource_ids, finished_ids = _inclusion(by_case, cases)
    quality = [row for row in rows if row["case_id"] in quality_ids]
    resources = [row for row in rows if row["case_id"] in resource_ids]
    summary_rows = [
        {
            "method": method,
            **_aggregate(
                [row for row in quality if row["method"] == method],
                [row for row in resources if row["method"] == method],
            ),
        }
        for method in METHODS
    ]
    paired = _paired(quality, quality_ids)
    unique_quality = [by_case[case_id][0] for case_id in sorted(quality_ids)]
    coverage = {
        field: dict(Counter(row[field] for row in unique_quality))
        for field in ("group", "room_count", "layout_group", "building_id")
    }
    compact: JsonObject = {
        "planned_unique_cases": len(by_case),
        "finished_six_method_cases": len(finished_ids),
        "quality_cases": len(quality_ids),
        "resource_cases": len(resource_ids),
        "method_count": len(METHODS),
        "quality_records": len(quality),
        "resource_records": len(resources),
        "quality_buildings": len(coverage["building_id"]),
        "source_waves_have_disjoint_case_ids": True,
        "input_and_answer_hashes_match_across_waves": True,
        "case_metadata_match_supplied_inputs": True,
        "source_hashes": source_hashes,
        "source_runs": source_runs,
        "shared_metadata_checks": checked_fields,
        "coverage": coverage,
        "excluded_finished_cases": [
            row
            for row in inclusion
            if not row["quality_included"] and row["quality_reason"].startswith("execution_")
        ],
        "quality_cases_without_complete_resources": [
            row["case_id"]
            for row in inclusion
            if row["quality_included"] and not row["resources_included"]
        ],
        "methods": summary_rows,
        "paired": paired,
        "definitions": {
            "quality": "One common set with completed status and a valid final decision in every method. Valid wrong and inconclusive responses remain included.",
            "resources": "One common subset with complete usage and wall measurements in every method. No latency cutoff or selection by outcome is applied.",
            "excluded_errors": "An API failure or invalid final output removes the entire case from conditional quality estimates. Every planned row stays in the supplied analysis and inclusion list.",
            "statistics": "Descriptive paired differences only; no interval, significance test or equivalence claim.",
            "stages": "First-proposal values are read from saved per-case scores. Missing original traces cannot be reconstructed by this command; stage differences do not isolate validator effects.",
            "time": "Wall time includes preparation, program work and model/API time. CPU and virtual replay time are separate measurements.",
            "shared_metadata": "Available saved settings must match. Missing provider or generation metadata is listed and is not evidence of parity.",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "pooled_summary.csv", summary_rows)
    write_json(output / "pooled_summary.json", summary_rows)
    for field, name in (("group", "group"), ("room_count", "scale"), ("layout_group", "layout")):
        table: list[JsonObject] = []
        for value in sorted({row[field] for row in quality}):
            for method in METHODS:
                table.append(
                    {
                        field: value,
                        "method": method,
                        **_aggregate(
                            [
                                row
                                for row in quality
                                if row[field] == value and row["method"] == method
                            ],
                            [
                                row
                                for row in resources
                                if row[field] == value and row["method"] == method
                            ],
                        ),
                    }
                )
        write_csv(
            output / ("pooled_by_" + name + ".csv"), table, fields=[field, *summary_rows[0].keys()]
        )
    write_csv(output / "paired_descriptive.csv", paired)
    write_csv(output / "case_inclusion.csv", inclusion)
    write_json(output / "case_inclusion.json", inclusion)
    write_json(output / "pooled_quality_per_case.json", quality)
    write_json(output / "pooled_resource_per_case.json", resources)
    write_json(output / "compact_report_values.json", compact)
    return compact
