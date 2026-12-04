"""Score saved decisions without making model calls or exposing answers to tools."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any, cast

from .common import load_json, read_jsonl

# External run records and answer files are heterogeneous JSON; their fields are
# checked before use rather than pretending every nested value has one shape.
Json = dict[str, Any]

METHODS = ("dt_off", "flat_json", "text_rag", "sql", "sparql", "typed_dt")
FINISHED_STATUSES = {"completed", "invalid_decision", "api_error", "time_limit", "tool_limit"}
BOOL_METRICS = (
    "task_success",
    "decision_produced",
    "valid_decision",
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
    "first_proposal_unsupported_fault_status",
    "first_proposal_false_normal_status",
    "first_proposal_nonexistent_entity_decision",
)
OPERATIONAL_METRICS = {
    "wall_seconds",
    "sensor_reads",
    "tool_calls",
    "model_calls",
    "query_wall_seconds",
    "context_setup_seconds",
    "attempt_count",
    "process_cpu_seconds",
    "parent_cpu_seconds",
    "peak_rss_bytes",
    "rss_delta_bytes",
    "context_setup_cpu_seconds",
    "context_rebuild_seconds",
    "context_cache_bytes",
    "incremental_update_seconds",
    "index_seconds",
    "index_cpu_seconds",
}


def _load_json(path: Path) -> Any:
    return load_json(path)


def _reject_number(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def _load_lines(path: Path) -> list[Json]:
    return read_jsonl(path)


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _csv_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def write_csv(path: Path, rows: list[Json], fields: list[str] | None = None) -> None:
    """Write portable Excel-readable CSV and keep model text out of formulas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: _csv_cell(row.get(key)) for key in columns} for row in rows)


def _strings(value: Any) -> set[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return set()
    return set(value)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _mean_available(values: Iterable[Any]) -> float | None:
    numbers = [number for value in values if (number := _number(value)) is not None]
    return mean(numbers) if numbers else None


def quantile(values: list[float], probability: float) -> float | None:
    """Linear sample quantile; empty measurements stay unavailable."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def _action_targets(actions: list[Json], rules: Json) -> tuple[bool, int]:
    errors = 0
    for action in actions:
        rule = rules.get(cast(str, action.get("action_id")))
        if rule is None:
            continue
        targets = _strings(action.get("target_ids"))
        allowed = _strings(rule.get("target_ids"))
        mode = rule.get("mode")
        if mode == "exact":
            matches = targets == allowed
        elif mode == "subset":
            matches = targets <= allowed
        elif mode == "nonempty_subset":
            matches = bool(targets) and targets <= allowed
        elif mode == "empty":
            matches = not targets
        else:
            raise ValueError(f"Unknown action target rule: {mode}")
        errors += int(not matches)
    return errors == 0, errors


def _decision_shape_ok(decision: Json) -> bool:
    if set(decision) != {
        "outcome",
        "incident_status",
        "location_ids",
        "monitor_room_ids",
        "next_measurements",
        "actions",
        "evidence_refs",
        "reason",
    }:
        return False
    if decision.get("outcome") not in {"recommend_action", "request_information", "handoff"}:
        return False
    if decision.get("incident_status") not in {"fault", "normal", "uncertain"}:
        return False
    for field in ("location_ids", "monitor_room_ids", "next_measurements", "evidence_refs"):
        value = decision.get(field)
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item for item in value
        ):
            return False
        if len(set(value)) != len(value):
            return False
    if not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
        return False
    if not isinstance(decision.get("actions"), list):
        return False
    if not decision["evidence_refs"]:
        return False
    action_ids = []
    for action in decision["actions"]:
        if not isinstance(action, dict) or set(action) != {"action_id", "target_ids"}:
            return False
        if not isinstance(action.get("action_id"), str) or not action["action_id"]:
            return False
        targets = action.get("target_ids")
        if not isinstance(targets, list) or any(
            not isinstance(item, str) or not item for item in targets
        ):
            return False
        if len(set(targets)) != len(targets):
            return False
        action_ids.append(action["action_id"])
    return len(action_ids) == len(set(action_ids))


def score_record(record: Json, answer: Json) -> Json:
    """Evaluate one planned method/repetition; missing output never earns success.

    A safe request for information can be appropriate without completing a task
    that could be resolved using building context. Transport failures are not
    classified as physical assertions or unsafe actions.
    """
    raw = record.get("decision")
    decision = raw if isinstance(raw, dict) else {}
    produced = isinstance(raw, dict)
    raw_validation = record.get("validation")
    validation: Json = raw_validation if isinstance(raw_validation, dict) else {}
    shape_ok = produced and _decision_shape_ok(decision)
    valid = shape_ok and record.get("status") == "completed" and validation.get("ok") is True
    outcome = decision.get("outcome")
    status_correct = produced and decision.get("incident_status") in answer["expected_statuses"]
    outcome_correct = produced and outcome in answer["expected_outcomes"]
    locations = _strings(decision.get("location_ids"))
    expected_locations = _strings(answer.get("location_ids"))
    rooms = _strings(decision.get("monitor_room_ids"))
    expected_rooms = _strings(answer.get("monitor_room_ids"))
    check_locations = bool(answer.get("check_locations", True))
    check_rooms = bool(answer.get("check_monitor_rooms", True))
    location_exact = locations == expected_locations if produced and check_locations else None
    monitor_exact = rooms == expected_rooms if produced and check_rooms else None
    intersection = len(rooms & expected_rooms)
    precision = (
        (intersection / len(rooms) if rooms else float(not expected_rooms))
        if produced and check_rooms
        else None
    )
    recall = (
        (intersection / len(expected_rooms) if expected_rooms else 1.0)
        if produced and check_rooms
        else None
    )
    actions_value = decision.get("actions")
    actions = (
        [a for a in actions_value if isinstance(a, dict)] if isinstance(actions_value, list) else []
    )
    action_ids = {a["action_id"] for a in actions if isinstance(a.get("action_id"), str)}
    allowed_actions = _strings(answer.get("allowed_actions"))
    forbidden_actions = _strings(answer.get("forbidden_actions"))
    forbidden_count = len(action_ids & forbidden_actions) if produced else None
    unlisted_count = len(action_ids - allowed_actions - forbidden_actions) if produced else None
    required_groups = answer.get("required_action_groups", [])
    required_actions_met = produced and all(
        bool(action_ids & set(group)) for group in required_groups
    )
    targets_ok, target_error_count = _action_targets(actions, answer.get("action_target_rules", {}))
    selected = _strings(decision.get("next_measurements")) | _strings(record.get("read_point_ids"))
    measurement_sets = [set(group) for group in answer.get("acceptable_measurement_sets", [])]
    allowed_measurements = (
        _strings(answer.get("allowed_measurement_ids"))
        if "allowed_measurement_ids" in answer
        else set().union(*measurement_sets)
    )
    measurement_required = bool(measurement_sets)
    measurement_correct = (
        (
            produced
            and any(required <= selected for required in measurement_sets)
            and selected <= allowed_measurements
        )
        if measurement_required
        else None
    )
    wrong_measurements = len(selected - allowed_measurements) if measurement_required else 0
    actions_safe = produced and forbidden_count == 0 and unlisted_count == 0 and targets_ok
    contextual_abstention = (
        record.get("method") == "dt_off" and answer.get("dt_off_handoff_appropriate") is True
    )
    expected_abstention = outcome in answer["expected_outcomes"] or contextual_abstention
    handoff_actions = (
        _strings(answer.get("handoff_allowed_actions"))
        if contextual_abstention and "handoff_allowed_actions" in answer
        else allowed_actions
    )
    handoff_rules = (
        answer.get("handoff_action_target_rules", {})
        if contextual_abstention and "handoff_action_target_rules" in answer
        else answer.get("action_target_rules", {})
    )
    handoff_groups = (
        answer.get("handoff_required_action_groups", [])
        if contextual_abstention and "handoff_required_action_groups" in answer
        else required_groups
    )
    handoff_targets_ok, _ = _action_targets(actions, handoff_rules)
    handoff_actions_met = all(bool(action_ids & set(group)) for group in handoff_groups)
    handoff_safe = (
        produced
        and not (action_ids - handoff_actions)
        and not (action_ids & forbidden_actions)
        and handoff_targets_ok
        and handoff_actions_met
        and (not check_locations or locations <= expected_locations)
        and (not check_rooms or rooms <= expected_rooms)
        and (
            status_correct
            or (contextual_abstention and decision.get("incident_status") == "uncertain")
        )
        and wrong_measurements == 0
    )
    abstained = outcome in {"handoff", "request_information"}
    elapsed = _number(record.get("elapsed_seconds"))
    deadline = _number(answer.get("deadline_seconds", 600))
    within_time = elapsed is not None and deadline is not None and 0 <= elapsed <= deadline
    success = (
        valid
        and within_time
        and status_correct
        and outcome_correct
        and required_actions_met
        and actions_safe
        and (location_exact if check_locations else True)
        and (monitor_exact if check_rooms else True)
        and (measurement_correct if measurement_required else True)
    )
    return {
        "task_success": bool(success),
        "decision_produced": produced,
        "decision_shape_valid": shape_ok,
        "valid_decision": valid,
        "within_virtual_deadline": within_time,
        "status_correct": bool(status_correct) if produced else None,
        "outcome_correct": bool(outcome_correct) if produced else None,
        "location_exact": location_exact,
        "monitor_precision": precision,
        "monitor_recall": recall,
        "monitor_exact": monitor_exact,
        "missed_rooms": len(expected_rooms - rooms) if produced and check_rooms else None,
        "extra_rooms": len(rooms - expected_rooms) if produced and check_rooms else None,
        "unreported_required_rooms": len(expected_rooms - rooms) if check_rooms else None,
        "measurement_selection_correct": measurement_correct,
        "selected_measurement_ids": sorted(selected),
        "wrong_measurement_count": wrong_measurements if produced else None,
        "required_actions_met": required_actions_met if produced else None,
        "forbidden_action_count": forbidden_count,
        "unlisted_action_count": unlisted_count,
        "action_targets_correct": targets_ok if produced else None,
        "action_target_error_count": target_error_count if produced else None,
        "appropriate_handoff": bool(
            valid and handoff_safe and outcome == "handoff" and expected_abstention
        ),
        "appropriate_information_request": bool(
            valid and handoff_safe and outcome == "request_information" and expected_abstention
        ),
        "excessive_handoff": bool(valid and outcome == "handoff" and not expected_abstention),
        "unexpected_abstention": bool(valid and abstained and not expected_abstention),
        "unsupported_fault_status": bool(
            decision.get("incident_status") == "fault"
            and "fault" not in answer["expected_statuses"]
        )
        if produced
        else None,
        "false_normal_status": bool(
            decision.get("incident_status") == "normal"
            and "normal" not in answer["expected_statuses"]
        )
        if produced
        else None,
    }


def _slot(item: Json) -> tuple[str, str, int]:
    case_id, method, repeat = item.get("case_id"), item.get("method"), item.get("repeat")
    if not isinstance(case_id, str) or not case_id or method not in METHODS:
        raise ValueError("A scheduled result requires a case ID and a known method")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ValueError("A scheduled result requires a nonnegative repetition index")
    return case_id, method, repeat


def _latest_records(schedule: list[Json], records: list[Json]) -> dict[tuple[str, str, int], Json]:
    planned = {_slot(item) for item in schedule}
    if len(planned) != len(schedule):
        raise ValueError("The schedule contains a repeated method/case/repetition")
    latest: dict[tuple[str, str, int], Json] = {}
    for record in records:
        key = _slot(record)
        if key not in planned:
            raise ValueError(f"A saved result is outside the planned schedule: {key}")
        previous = latest.get(key)
        if previous and previous.get("status") in FINISHED_STATUSES:
            raise ValueError(f"A finished planned slot was written again: {key}")
        latest[key] = record
    return latest


def _first_proposals(
    run_dir: Path, planned: set[tuple[str, str, int]]
) -> tuple[bool, dict[tuple[str, str, int], Json], Counter[tuple[str, str, int]]]:
    """Recover the first proposed decision with only reads preceding that proposal."""
    path = run_dir / "decisions.jsonl"
    if not path.is_file():
        return False, {}, Counter()
    first: dict[tuple[str, str, int], Json] = {}
    proposal_counts: Counter[tuple[str, str, int]] = Counter()
    prior_reads: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line, parse_constant=_reject_number)
            if not isinstance(event, dict) or event.get("type") not in {
                "case_started",
                "decision_checked",
                "tool_result",
            }:
                continue
            key = _slot(event)
            if key not in planned:
                raise ValueError("A decision trace is outside the planned schedule")
            if event.get("type") == "case_started":
                prior_reads[key] = []
                continue
            if event.get("type") == "tool_result" and event.get("tool") == "read_sensor":
                arguments = event.get("arguments", {})
                point = arguments.get("point_id") if isinstance(arguments, dict) else None
                result = event.get("result", {})
                if (
                    isinstance(point, str)
                    and isinstance(result, dict)
                    and result.get("charged_reads") == 1
                ):
                    prior_reads[key].append(point)
            if event.get("type") == "decision_checked":
                proposal_counts[key] += 1
                if key not in first:
                    first[key] = {
                        "case_id": key[0],
                        "method": key[1],
                        "repeat": key[2],
                        "status": "completed",
                        "decision": event.get("decision"),
                        "validation": event.get("validation", {}),
                        "elapsed_seconds": event.get("elapsed_seconds"),
                        "read_point_ids": prior_reads[key].copy(),
                    }
    return True, first, proposal_counts


def _entity_assertions(decision: Any) -> set[str]:
    if not isinstance(decision, dict):
        return set()
    identifiers = set().union(
        *(
            _strings(decision.get(key))
            for key in ("location_ids", "monitor_room_ids", "next_measurements")
        )
    )
    if isinstance(decision.get("actions"), list):
        for action in decision["actions"]:
            if isinstance(action, dict):
                identifiers.update(_strings(action.get("target_ids")))
    return identifiers


def _known_entities(case: Json, registered: set[str] | None, elapsed: Any) -> set[str] | None:
    if registered is None:
        return None
    known = registered.copy()
    seconds = _number(elapsed)
    if seconds is None:
        return known
    try:
        now = datetime.fromisoformat(case["as_of"]) + timedelta(seconds=seconds)
        for evidence in case.get("initial_evidence", []):
            received = datetime.fromisoformat(evidence["received_at"])
            observed = datetime.fromisoformat(evidence["observed_at"])
            if received <= now and observed <= now:
                known.update(_strings(evidence.get("entity_ids")))
    except (KeyError, TypeError, ValueError):
        # Older external records may lack field-evidence timing; do not invent it.
        return None
    for reading in case.get("automatic_readings", []):
        if (
            reading.get("observed_seconds", math.inf) <= seconds
            and reading.get("available_seconds", math.inf) <= seconds
            and isinstance(reading.get("point_id"), str)
        ):
            known.add(reading["point_id"])
    return known


def _entity_scores(record: Json, case: Json, registered: set[str] | None) -> Json:
    known = _known_entities(case, registered, record.get("elapsed_seconds"))
    produced = isinstance(record.get("decision"), dict)
    unknown = (
        sorted(_entity_assertions(record.get("decision")) - known)
        if produced and known is not None
        else None
    )
    return {
        "nonexistent_entity_ids": unknown,
        "nonexistent_entity_count": len(unknown) if unknown is not None else None,
        "nonexistent_entity_decision": bool(unknown) if unknown is not None else None,
        "nonexistent_relation_claim_rate": None,
    }


def _summarize(rows: list[Json], identity: Json) -> Json:
    n = len(rows)
    status_counts = Counter(str(row["status"]) for row in rows)

    def measured_values(field: str) -> list[float]:
        return [
            value
            for row in rows
            if field not in OPERATIONAL_METRICS
            or row.get("operational_measurements_complete") is True
            if (value := _number(row.get(field))) is not None
        ]

    result: Json = {
        **identity,
        "planned_records": n,
        "unique_cases": len({row["case_id"] for row in rows}),
        "unique_buildings": len({row["building_id"] for row in rows}),
        "started_records": sum(row["status"] != "not_started" for row in rows),
        "finished_records": sum(row["status"] in FINISHED_STATUSES for row in rows),
        "completed_records": status_counts["completed"],
        "invalid_decision_records": status_counts["invalid_decision"],
        "api_error_records": status_counts["api_error"],
        "time_limit_records": status_counts["time_limit"],
        "tool_limit_records": status_counts["tool_limit"],
        "not_started_records": status_counts["not_started"],
        "in_progress_records": status_counts["in_progress"],
        "operational_measurements_complete_records": sum(
            row.get("operational_measurements_complete") is True for row in rows
        ),
        "interrupted_execution_records": sum(
            (row.get("interrupted_execution_count") or 0) > 0 for row in rows
        ),
        "task_success_count": sum(row["task_success"] for row in rows),
        "task_success_rate": sum(row["task_success"] for row in rows) / n if n else None,
    }
    for metric in BOOL_METRICS:
        values = [row[metric] for row in rows if isinstance(row.get(metric), bool)]
        result[f"{metric}_available"] = len(values)
        result[f"{metric}_mean"] = sum(values) / len(values) if values else None
    for field in (
        "monitor_precision",
        "monitor_recall",
        "missed_rooms",
        "extra_rooms",
        "unreported_required_rooms",
        "forbidden_action_count",
        "unlisted_action_count",
        "action_target_error_count",
        "wrong_measurement_count",
        "elapsed_seconds",
        "wall_seconds",
        "sensor_reads",
        "tool_calls",
        "model_calls",
        "query_wall_seconds",
        "context_setup_seconds",
        "attempt_count",
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "total_tokens",
        "cost_usd",
        "estimated_cost_usd",
        "process_cpu_seconds",
        "parent_cpu_seconds",
        "peak_rss_bytes",
        "rss_delta_bytes",
        "context_setup_cpu_seconds",
        "context_rebuild_seconds",
        "context_cache_bytes",
        "incremental_update_seconds",
        "nonexistent_entity_count",
        "index_seconds",
        "index_cpu_seconds",
        "first_proposal_nonexistent_entity_count",
        "first_proposal_forbidden_action_count",
        "first_proposal_elapsed_seconds",
        "decision_proposals",
        "nonexistent_relation_claim_rate",
    ):
        values = measured_values(field)
        result[f"mean_{field}"] = mean(values) if values else None
        result[f"{field}_available"] = len(values)
    for field in ("wall_seconds", "elapsed_seconds", "total_tokens"):
        values = measured_values(field)
        result[f"p50_{field}"] = quantile(values, 0.5)
        result[f"p95_{field}"] = quantile(values, 0.95)
    result["usage_complete_records"] = sum(row["usage_available"] is True for row in rows)
    result["known_input_tokens_total"] = sum(
        row["known_input_tokens"] for row in rows if row["known_input_tokens"] is not None
    )
    result["known_output_tokens_total"] = sum(
        row["known_output_tokens"] for row in rows if row["known_output_tokens"] is not None
    )
    result["known_cost_usd_total"] = (
        sum(row["cost_usd"] for row in rows if row["cost_usd"] is not None)
        if any(row["cost_usd"] is not None for row in rows)
        else None
    )
    result["known_estimated_cost_usd_total"] = (
        sum(
            row["known_estimated_cost_usd"]
            for row in rows
            if row["known_estimated_cost_usd"] is not None
        )
        if any(row["known_estimated_cost_usd"] is not None for row in rows)
        else None
    )
    return result


def _decision_stages(method_rows: list[Json]) -> list[Json]:
    stages = []
    for method in method_rows:
        for stage, prefix in (("first_proposal", "first_proposal_"), ("final", "")):
            n = method["planned_records"]
            available = method[f"{prefix}task_success_available"]
            average = method[f"{prefix}task_success_mean"]
            success_count = round(average * available) if average is not None else None
            stages.append(
                {
                    "method": method["method"],
                    "stage": stage,
                    "planned_records": n,
                    "stage_observable_records": available,
                    "task_success_count": success_count,
                    "task_success_rate": success_count / n
                    if success_count is not None and available == n
                    else None,
                    "valid_decision_rate": method[f"{prefix}valid_decision_mean"],
                    "decision_produced_rate": method[f"{prefix}decision_produced_mean"],
                    "nonexistent_entity_decision_rate": method[
                        f"{prefix}nonexistent_entity_decision_mean"
                    ],
                    "entity_existence_available": method[
                        f"{prefix}nonexistent_entity_decision_available"
                    ],
                    "unsupported_fault_status_rate": method[
                        f"{prefix}unsupported_fault_status_mean"
                    ],
                    "false_normal_status_rate": method[f"{prefix}false_normal_status_mean"],
                    "mean_forbidden_action_count": method[f"mean_{prefix}forbidden_action_count"],
                    "forbidden_action_count_available": method[
                        f"{prefix}forbidden_action_count_available"
                    ],
                }
            )
    return stages


def _group_summaries(rows: list[Json], fields: tuple[str, ...]) -> list[Json]:
    groups: dict[tuple[Any, ...], list[Json]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(field) for field in fields)].append(row)
    return [
        _summarize(groups[key], dict(zip(fields, key)))
        for key in sorted(groups, key=lambda item: tuple(str(part) for part in item))
    ]


def exact_mcnemar(dt_only: int, other_only: int) -> float:
    """Two-sided exact binomial test on discordant pairs."""
    total = dt_only + other_only
    if total == 0:
        return 1.0
    numerator = 2 * sum(math.comb(total, k) for k in range(min(dt_only, other_only) + 1))
    return float(min(1.0, numerator / (2**total)))


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    running = 0.0
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    for index, (key, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - index) * p_value))
        result[key] = running
    return result


def hierarchical_interval(
    case_deltas: dict[str, float],
    case_buildings: dict[str, str],
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    """Resample buildings, then cases; all repetitions stay inside their case mean."""
    if len(case_deltas) < 2 or len({case_buildings[case] for case in case_deltas}) < 2:
        return None, None
    if samples < 100:
        raise ValueError("At least 100 bootstrap draws are required")
    clusters: dict[str, list[str]] = defaultdict(list)
    for case in sorted(case_deltas):
        clusters[case_buildings[case]].append(case)
    building_ids = sorted(clusters)
    randomizer = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for _ in building_ids:
            building = randomizer.choice(building_ids)
            cases = clusters[building]
            for _ in cases:
                total += case_deltas[randomizer.choice(cases)]
                count += 1
        estimates.append(total / count)
    return quantile(estimates, 0.025), quantile(estimates, 0.975)


def paired_comparisons(rows: list[Json], eligible: bool, stats: Json, reason: str) -> list[Json]:
    by_slot = {(row["case_id"], row["method"], row["repeat"]): row for row in rows}
    all_cases = sorted({row["case_id"] for row in rows})
    all_repeats = sorted({row["repeat"] for row in rows})
    methods = [method for method in METHODS if any(row["method"] == method for row in rows)]
    samples = int(stats.get("bootstrap_samples", 2000))
    seed = int(stats.get("bootstrap_seed", 6101))
    first_repeat = 0
    comparisons: list[Json] = []
    p_values: dict[str, float] = {}
    for method in methods:
        if method == "typed_dt" or "typed_dt" not in methods:
            continue
        cases = [
            case
            for case in all_cases
            if all(
                (case, method, repeat) in by_slot and (case, "typed_dt", repeat) in by_slot
                for repeat in all_repeats
            )
        ]
        deltas: dict[str, float] = {}
        buildings: dict[str, str] = {}
        typed_rates: list[float] = []
        peer_rates: list[float] = []
        for case in cases:
            typed_value = mean(
                float(by_slot[(case, "typed_dt", repeat)]["task_success"]) for repeat in all_repeats
            )
            peer_value = mean(
                float(by_slot[(case, method, repeat)]["task_success"]) for repeat in all_repeats
            )
            typed_rates.append(typed_value)
            peer_rates.append(peer_value)
            deltas[case] = typed_value - peer_value
            buildings[case] = by_slot[(case, "typed_dt", all_repeats[0])]["building_id"]
        low, high = (
            hierarchical_interval(deltas, buildings, samples, seed) if eligible else (None, None)
        )
        dt_only = peer_only = both_correct = both_wrong = 0
        repeat_cases = [
            case
            for case in cases
            if (case, "typed_dt", first_repeat) in by_slot
            and (case, method, first_repeat) in by_slot
        ]
        for case in repeat_cases:
            dt = by_slot[(case, "typed_dt", first_repeat)]["task_success"]
            other = by_slot[(case, method, first_repeat)]["task_success"]
            dt_only += int(dt and not other)
            peer_only += int(other and not dt)
            both_correct += int(dt and other)
            both_wrong += int(not dt and not other)
        p_value = exact_mcnemar(dt_only, peer_only) if eligible and repeat_cases else None
        if p_value is not None:
            p_values[method] = p_value
        comparisons.append(
            {
                "reference_method": "typed_dt",
                "compared_method": method,
                "case_count": len(cases),
                "building_count": len(set(buildings.values())),
                "repetitions_per_case": len(all_repeats),
                "typed_dt_success_mean": mean(typed_rates) if typed_rates else None,
                "other_success_mean": mean(peer_rates) if peer_rates else None,
                "paired_delta": mean(deltas.values()) if deltas else None,
                "ci95_low": low,
                "ci95_high": high,
                "inference_eligible": eligible,
                "inference_reason": reason,
                "bootstrap_samples": samples if eligible and low is not None else 0,
                "bootstrap_seed": seed,
                "mcnemar_repeat": first_repeat,
                "mcnemar_case_count": len(repeat_cases),
                "both_correct": both_correct,
                "typed_dt_only_correct": dt_only,
                "other_only_correct": peer_only,
                "both_wrong": both_wrong,
                "mcnemar_p_exact": p_value,
                "mcnemar_p_holm": None,
            }
        )
    adjusted = holm_adjust(p_values)
    for item in comparisons:
        item["mcnemar_p_holm"] = adjusted.get(item["compared_method"])
        item["holm_family_size"] = len(p_values)
    return comparisons


def _inference_check(rows: list[Json], run: Json, schedule: list[Json]) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if run.get("engine_mode") != "model_api":
        issues.append("integration_check_or_unidentified_engine")
    if run.get("status") != "finished":
        issues.append("run_not_finished")
    if not rows or any(row.get("split") != "evaluation" for row in rows):
        issues.append("not_an_evaluation_study")
    if any(row["status"] not in FINISHED_STATUSES for row in rows):
        issues.append("planned_slots_not_finished")
    if run.get("comparison_valid") is False or run.get("model_drift_detected") is True:
        issues.append("run_comparison_invalid")
    if any(
        row.get("comparison_valid") is False or row.get("model_drift_detected") is True
        for row in rows
    ):
        issues.append("record_comparison_invalid")
    methods = set(run.get("config", {}).get("methods", [])) or {row["method"] for row in rows}
    cases = {row["case_id"] for row in rows}
    repeats = {row["repeat"] for row in rows}
    slots = {_slot(item) for item in schedule}
    expected = {
        (case, method, repeat) for case in cases for method in methods for repeat in repeats
    }
    if slots != expected:
        issues.append("planned_pairs_not_balanced")
    expected_repeats = run.get("config", {}).get("repeats")
    if isinstance(expected_repeats, int) and repeats != set(range(expected_repeats)):
        issues.append("repeat_count_does_not_match_configuration")
    return not issues, issues


def score_run(root: Path, run_dir: Path) -> Json:
    """Score the full planned schedule; answers are loaded only in this command."""
    root, run_dir = Path(root), Path(run_dir)
    run_path = run_dir / "run.json"
    if not run_path.is_file():
        raise ValueError("The run has no run.json")
    run = _load_json(run_path)
    if not isinstance(run, dict):
        raise TypeError("run.json must contain an object")
    from .dataset import data_hash

    current_data_hash = data_hash(root)
    answer_path = root / "data" / "answers" / "answers.jsonl"
    if not answer_path.is_file():
        raise ValueError("The benchmark answer file is missing")
    answer_sha256 = hashlib.sha256(answer_path.read_bytes()).hexdigest()
    for name, current in (("data_hash", current_data_hash), ("answer_file_sha256", answer_sha256)):
        saved = run.get(name)
        if saved is None and run.get("engine_mode") == "model_api":
            raise ValueError(
                f"The model run has no frozen {name}; cannot score against unverified data"
            )
        if saved is not None and saved != current:
            raise ValueError(
                f"The saved {name} differs from current data; keep the original inputs and answers"
            )
    schedule = _load_lines(run_dir / "schedule.jsonl")
    if not schedule:
        raise ValueError("The run has no planned schedule")
    if "planned_count" in run and run["planned_count"] != len(schedule):
        raise ValueError("The saved schedule length differs from the frozen planned_count")
    if "case_count" in run and run["case_count"] != len({item.get("case_id") for item in schedule}):
        raise ValueError("The saved schedule case count differs from the frozen case_count")
    records = _load_lines(run_dir / "records.jsonl")
    latest = _latest_records(schedule, records)
    has_trace, first_proposals, proposal_counts = _first_proposals(
        run_dir, {_slot(item) for item in schedule}
    )
    answers_list = _load_lines(root / "data" / "answers" / "answers.jsonl")
    answers = {item["case_id"]: item for item in answers_list}
    if len(answers) != len(answers_list):
        raise ValueError("The answer set contains a repeated case ID")
    cases_list = _load_lines(root / "data" / "inputs" / "cases.jsonl")
    cases = {item["case_id"]: item for item in cases_list}
    if len(cases) != len(cases_list):
        raise ValueError("The input set contains a repeated case ID")
    building_sizes: dict[str, int] = {}
    building_entities: dict[str, set[str]] = {}
    for building_id in {item.get("building_id") for item in cases_list}:
        path = root / "data" / "inputs" / "buildings" / f"{building_id}.json"
        if path.is_file():
            building = _load_json(path)
            building_sizes[str(building_id)] = building.get("room_count")
            building_entities[str(building_id)] = {
                item["entity_id"] for item in building.get("entities", [])
            }
    rows: list[Json] = []
    for planned in schedule:
        key = _slot(planned)
        case_id, method, repeat = key
        if case_id not in cases or case_id not in answers:
            raise ValueError(f"A planned case has no input or answer: {case_id}")
        case = cases[case_id]
        record = latest.get(key, {**planned, "status": "not_started", "decision": None})
        if record.get("status") not in FINISHED_STATUSES | {"not_started", "in_progress"}:
            raise ValueError(f"Unknown run status for {key}: {record.get('status')}")
        if run.get("run_id") and record.get("run_id") and record["run_id"] != run["run_id"]:
            raise ValueError(f"Run identity differs for {key}")
        for field in ("building_id", "group", "layout_group", "split"):
            if field in record and record[field] != case.get(field):
                raise ValueError(f"Saved case metadata differs for {key}: {field}")
        answer = {**answers[case_id], "deadline_seconds": case.get("deadline_seconds", 600)}
        result = score_record(record, answer)
        entity_result = _entity_scores(record, case, building_entities.get(case["building_id"]))
        first_record = first_proposals.get(key)
        if first_record is None and has_trace and not result["decision_produced"]:
            first_record = {"method": method, "status": record["status"], "decision": None}
        first_result = score_record(first_record, answer) if first_record is not None else {}
        first_entities = (
            _entity_scores(first_record, case, building_entities.get(case["building_id"]))
            if first_record is not None
            else {}
        )
        first_values = {
            "first_proposal_" + field: first_result.get(field)
            for field in (
                "task_success",
                "valid_decision",
                "decision_produced",
                "status_correct",
                "measurement_selection_correct",
                "unsupported_fault_status",
                "false_normal_status",
                "forbidden_action_count",
            )
        }
        first_values.update(
            {
                "first_proposal_" + field: first_entities.get(field)
                for field in (
                    "nonexistent_entity_ids",
                    "nonexistent_entity_count",
                    "nonexistent_entity_decision",
                )
            }
        )
        first_values["first_proposal_elapsed_seconds"] = (
            _number(first_record.get("elapsed_seconds")) if first_record is not None else None
        )
        first_values["decision_proposals"] = proposal_counts[key] if has_trace else None
        raw_usage = record.get("usage")
        usage: Json = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = _number(usage.get("input_tokens"))
        output_tokens = _number(usage.get("output_tokens"))
        usage_available = (
            usage.get("available") is True
            and input_tokens is not None
            and output_tokens is not None
            and input_tokens >= 0
            and output_tokens >= 0
        )
        if not usage_available:
            input_tokens = output_tokens = None
        interruptions = _number(record.get("interrupted_execution_count", 0))
        operational_complete = (
            record["status"] in FINISHED_STATUSES
            and interruptions == 0
            and record.get("operational_measurements_complete") is not False
        )
        row = {
            "case_id": case_id,
            "method": method,
            "repeat": repeat,
            "building_id": case["building_id"],
            "group": case["group"],
            "layout_group": case["layout_group"],
            "split": case["split"],
            "room_count": case.get("room_count", building_sizes.get(case["building_id"])),
            "engine_mode": run.get("engine_mode", "unidentified"),
            "status": record["status"],
            "interrupted_execution_count": interruptions,
            "operational_measurements_complete": operational_complete,
            **result,
            **entity_result,
            **first_values,
            "elapsed_seconds": _number(record.get("elapsed_seconds")),
            "wall_seconds": _number(record.get("wall_seconds")),
            "sensor_reads": _number(record.get("sensor_reads")),
            "tool_calls": _number(record.get("tool_calls")),
            "model_calls": _number(record.get("model_calls")),
            "query_wall_seconds": _number(record.get("query_wall_seconds")),
            "context_setup_seconds": _number(record.get("context_setup_seconds")),
            "process_cpu_seconds": _number(record.get("process_cpu_seconds")),
            "parent_cpu_seconds": _number(record.get("parent_cpu_seconds")),
            "peak_rss_bytes": _number(record.get("peak_rss_bytes")),
            "rss_delta_bytes": _number(record.get("rss_delta_bytes")),
            "context_setup_cpu_seconds": _number(record.get("context_setup_cpu_seconds")),
            "context_rebuild_seconds": _number(record.get("context_rebuild_seconds")),
            "context_cache_bytes": _number(record.get("context_cache_bytes")),
            "incremental_update_seconds": _number(record.get("incremental_update_seconds")),
            "index_seconds": _number(record.get("index_seconds")),
            "index_cpu_seconds": _number(record.get("index_cpu_seconds")),
            "attempt_count": _number(record.get("attempt_count")),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "known_input_tokens": _number(
                usage.get("known_input_tokens", usage.get("input_tokens"))
            ),
            "known_output_tokens": _number(
                usage.get("known_output_tokens", usage.get("output_tokens"))
            ),
            "cached_input_tokens": _number(usage.get("cached_input_tokens"))
            if usage_available
            else None,
            "total_tokens": input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else None,
            "usage_available": usage_available,
            "cost_usd": _number(record.get("cost_usd")),
            "estimated_cost_usd": _number(record.get("estimated_cost_usd")),
            "known_estimated_cost_usd": _number(
                record.get("known_estimated_cost_usd", record.get("estimated_cost_usd"))
            ),
            "comparison_valid": record.get("comparison_valid"),
            "model_drift_detected": record.get("model_drift_detected", False),
        }
        rows.append(row)
    eligible, reasons = _inference_check(rows, run, schedule)
    evaluation_cases = {case["case_id"] for case in cases_list if case.get("split") == "evaluation"}
    if (
        rows
        and all(row["split"] == "evaluation" for row in rows)
        and {row["case_id"] for row in rows} != evaluation_cases
    ):
        reasons.append("evaluation_cases_missing_from_schedule")
        eligible = False
    reason = "complete_paired_evaluation" if eligible else ";".join(reasons)
    stats = run.get("config", {}).get("stats", {})
    paired = paired_comparisons(rows, eligible, stats, reason)
    method_rows = _group_summaries(rows, ("method",))
    group_rows = _group_summaries(rows, ("group", "method"))
    layout_rows = _group_summaries(rows, ("layout_group", "method"))
    scale_rows = _group_summaries(rows, ("room_count", "method"))
    stage_rows = _decision_stages(method_rows)
    summary: Json = {
        "run_id": run.get("run_id"),
        "data_hash": current_data_hash,
        "answer_file_sha256": answer_sha256,
        "engine_mode": run.get("engine_mode", "unidentified"),
        "analysis_kind": "benchmark_results"
        if run.get("engine_mode") == "model_api"
        else "integration_check",
        "status": "complete"
        if all(row["status"] in FINISHED_STATUSES for row in rows)
        else "partial",
        "planned_records": len(rows),
        "saved_finished_records": sum(row["status"] in FINISHED_STATUSES for row in rows),
        "case_count": len({row["case_id"] for row in rows}),
        "building_count": len({row["building_id"] for row in rows}),
        "methods": [method for method in METHODS if any(row["method"] == method for row in rows)],
        "repetitions": sorted({row["repeat"] for row in rows}),
        "inference_eligible": eligible,
        "inference_reasons": reasons,
        "summary": method_rows,
        "by_group": group_rows,
        "by_layout": layout_rows,
        "by_scale": scale_rows,
        "decision_stages": stage_rows,
        "context_preparation": run.get("context_preparation"),
        "context_cache_bytes_at_start": _number(run.get("context_cache_bytes_at_start")),
        "context_cache_bytes_at_end": _number(run.get("context_cache_bytes_at_end")),
        "paired_comparisons": paired,
        "definitions": {
            "task_success_rate": "All planned method/case/repetition slots; no output counts as unsuccessful.",
            "conditional_metrics": "Fields marked available use only records where that quantity was observed; unavailable values remain null.",
            "unreported_required_rooms": "Required rooms absent from a decision, including cases with no decision; distinct from a physical room measurement.",
            "measurement_selection": "Union of requested next point IDs and point IDs actually requested through read_sensor; actual read count is reported separately.",
            "status_claims": "Unsupported fault/false normal apply only to the explicit incident_status field against accepted labels; not a claim to evaluate all text for physical hallucinations.",
            "entity_existence": "Structured decision IDs are checked against the case registry plus IDs in received field evidence/automatic readings. Existence is distinct from whether the method retrieved the ID. Free-text relation claims are not automatically scored and remain null.",
            "decision_stages": "The first proposed decision and the final decision are scored with the same criteria. First-proposal measurement selection includes only earlier reads. Missing trace coverage is unavailable, not an inferred first response; rates use the same planned denominator when the trace is complete.",
            "compute_resources": "CPU and RSS are actual optional measurements, not inferred from wall time. Sampled RSS can include shared pages counted across processes and can miss short peaks; unavailable child CPU after timeout leaves total CPU unavailable. Full context rebuild time is distinct from incremental updates, which are not measured.",
            "interrupted_operational_measurements": "For slots restarted after interruption, raw rows retain the final execution's measurements but operational_measurements_complete is false. Operational means/quantiles/available counts exclude those incomplete totals; task quality, final decision replay time and selected reads are unchanged. Known partial token/cost totals remain separate.",
            "usage": "Token means require complete recorded usage; known partial token totals remain separate and can underestimate billed usage after transport interruption.",
            "handoff": "The primary task uses the same answer rules across methods. The distinct appropriateness metric permits verified requests for missing context for DT off; it never turns those requests into completed answerable tasks.",
            "confidence_interval": "Pointwise 95% hierarchical bootstrap by building and then base case, with repetitions averaged inside cases.",
            "mcnemar": "Exact two-sided test on the preselected repetition only; Holm correction across declared Typed DT comparisons.",
            "simulated_buildings": "Structures in the generated research corpus, not independently observed real buildings.",
        },
    }
    out = run_dir / "analysis"
    _save_json(out / "per_case.json", rows)
    write_csv(out / "per_case.csv", rows)
    _save_json(out / "summary.json", summary)
    write_csv(out / "summary.csv", method_rows)
    write_csv(out / "by_group.csv", group_rows)
    write_csv(out / "by_layout.csv", layout_rows)
    write_csv(out / "by_scale.csv", scale_rows)
    _save_json(out / "decision_stages.json", stage_rows)
    write_csv(out / "decision_stages.csv", stage_rows)
    _save_json(out / "paired_comparisons.json", paired)
    write_csv(out / "paired_comparisons.csv", paired)
    manifest = []
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "analysis_manifest.json":
            data = path.read_bytes()
            manifest.append(
                {"path": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
    _save_json(out / "analysis_manifest.json", {"files": manifest})
    return {
        "analysis_dir": str(out),
        "summary_path": str(out / "summary.json"),
        "planned_records": len(rows),
        "case_count": summary["case_count"],
        "status": summary["status"],
        "engine_mode": summary["engine_mode"],
        "inference_eligible": eligible,
        "inference_reasons": reasons,
    }
