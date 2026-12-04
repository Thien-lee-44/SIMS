"""Auditable public-source corrections, independent of benchmark answers.

The native SOP evaluator is deliberately unchanged.  These amendments retain
every original observation and make the synthetic public task's time scope and
missing factual prerequisites explicit in its own generated source documents.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]
AMENDMENT_VERSION = "public_source_scope_and_prerequisites_v1"
REFERENCE_ISSUES = {
    "air_handler_fan_fault.conflicting": {
        "code": "cross_quantity_discrepancy_not_adjudicated",
        "content_score_available": False, "technical_score_available": True,
        "affected_metrics": ["decision", "missing_information", "conflict", "case_success"],
        "reason": "The preserved reference treats fan-status=fault and airflow=normal as a contradiction although they measure different quantities; its rationale also cites a technician report unavailable at the 180-second checkpoint. The original labels are retained for provenance pending independent reference review.",
        "handling": "Execute all selected configurations. Report validators, source validity, latency and cost; mark affected content scores unavailable rather than pass or fail. Keep every technical failure in its denominator.",
    },
}

# The operator's current incident interval, fixed per base for all six variants.
# Earlier command/test records below belong to that same current interval; the
# previous-day camera archive and injected historical readings do not.
INTERVAL_START_OVERRIDES = {
    "fan_command_feedback_mismatch": -10_000,
    "scheduled_ahu_shutdown": -60_000,
    "scheduled_detector_test": -60_000,
    "ups_alarm_then_restoration_request": -60_000,
}

# These are exact public observations, not an outcome-dependent adjudication.
# The condition, answer file and model output are never read by these rules.
PUBLIC_PREREQUISITES = {
    "camera_archive_and_current_alarm": {
        "field": "current_independent_observation",
        "evidence_id": "e03",
        "source_id": "smoke_response-report",
        "fact": {"status": "unknown", "reason": "The received guard report explicitly says the room has not been checked during the current alarm interval."},
        "question": "Has a current independent room observation been obtained for this alarm interval?",
        "rationale": "The public task asks whether current independent evidence is sufficient; a previous-day camera archive does not provide it.",
    },
    "scheduled_ahu_shutdown": {
        "field": "independent_shutdown_observation",
        "evidence_id": "e03",
        "source_id": "equipment_fault_response-report",
        "fact": {"status": "known", "value": True},
        "question": "Is the independent site observation for the current scheduled shutdown available?",
        "rationale": "The public task explicitly requires comparison of command, feedback and independent site observation; e03 supplies that observation when received.",
    },
    "scheduled_detector_test": {
        "field": "current_test_schedule_match",
        "evidence_id": "e04",
        "source_id": "smoke_response-report",
        "fact": {"status": "known", "value": True},
        "question": "Has the current test signal been matched to its published test schedule?",
        "rationale": "The control desk's e04 observation explicitly supplies the current signal-to-schedule match requested by the public task.",
    },
}


def observation_window(base: JsonObject, cutoff_ms: int) -> JsonObject:
    return {
        "start_observed_offset_ms": INTERVAL_START_OVERRIDES.get(base["scenario_id"], 0),
        "end_observed_offset_ms": cutoff_ms,
        "basis": "current incident interval declared by the public operator task; identical across evidence variants",
    }


def _requirement(requirement_id: str, field: str, source_id: str,
                 question: str, rationale: str) -> JsonObject:
    return {
        "requirement_id": requirement_id,
        "kind": "evidence", "question": question, "required_by": rationale,
        "mandatory": True, "value_type": {"kind": "boolean"},
        "source_specs": [{"kind": "evidence_field", "source_id": source_id,
                          "payload_path": [field], "value_encoding": "tagged_fact"}],
        "candidate_source_or_tool_ids": [],
    }


def amend_procedure(base: JsonObject, procedure: JsonObject,
                    public_task: JsonObject) -> JsonObject:
    """Create a procedure copy; neither native source nor validators are edited."""
    amended = copy.deepcopy(procedure)
    base_id = base["scenario_id"]
    prerequisite = PUBLIC_PREREQUISITES.get(base_id)
    needs_impact_verification = (
        "impact" in public_task["initial_sop_step_ids"]
        and any(event["evidence_input"]["payload"].get("impact_unknown")
                == {"status": "known", "value": True} for event in base["events"])
    )
    for step in amended["steps"]:
        if prerequisite and step["step_id"] == "intake":
            step["requirements"].append(_requirement(
                "req-current-task-observation", prerequisite["field"],
                prerequisite["source_id"], prerequisite["question"],
                prerequisite["rationale"],
            ))
        if step["step_id"] == "impact" and needs_impact_verification:
            # Knowing that impact_unknown=true is not knowing the impact.  The
            # flag still governs the step's applicability; this separate fact
            # expresses the actual information needed by the public task.
            step["requirements"].append(_requirement(
                "req-service-impact-verification", "service_impact_verified",
                "equipment_fault_response-report",
                "Has the service-impact information required by this task been verified?",
                "The public task requests affected-service information. A known flag saying that information is unknown cannot satisfy the factual prerequisite.",
            ))
        for requirement in step["requirements"]:
            for spec in requirement["source_specs"]:
                if spec["kind"] == "evidence_field":
                    spec["payload_path"] = ["current_interval", *spec["payload_path"]]
    return amended


def amend_events(base: JsonObject, events: list[JsonObject], cutoff_ms: int,
                 procedure: JsonObject) -> tuple[list[JsonObject], list[JsonObject]]:
    """Add only declared current-interval typed facts; preserve original fields.

    Every added fact depends on that same observation and its observed time.
    No later event, answer, or model output can affect an earlier annotation.
    """
    amended = copy.deepcopy(events)
    changes: list[JsonObject] = []
    window = observation_window(base, cutoff_ms)
    wanted: dict[str, set[str]] = {}
    for step in procedure["steps"]:
        for requirement in step["requirements"]:
            for spec in requirement["source_specs"]:
                if spec["kind"] == "evidence_field":
                    wanted.setdefault(spec["source_id"], set()).add(spec["payload_path"][1])
    prerequisite = PUBLIC_PREREQUISITES.get(base["scenario_id"])
    for event in amended:
        record = event["evidence_input"]
        observed = record["observed_offset_ms"]
        if not window["start_observed_offset_ms"] <= observed <= window["end_observed_offset_ms"]:
            continue
        original = record["payload"]
        scoped = {key: copy.deepcopy(value) for key, value in original.items()
                  if key in wanted.get(record["source_id"], set())}
        reasons = ["copy existing typed facts only when their observed time is inside the declared current incident interval"]
        if (record["source_id"] == "equipment_fault_response-report"
                and "service_impact_verified" in wanted.get(record["source_id"], set())
                and original.get("impact_unknown") == {"status": "known", "value": True}):
            scoped["service_impact_verified"] = {
                "status": "unknown",
                "reason": "The same received report explicitly marks service-impact information as unknown; no verified impact assessment is supplied.",
            }
            reasons.append("separate the known impact_unknown flag from the still-unknown service-impact fact")
        if (prerequisite and record["evidence_id"] == prerequisite["evidence_id"]
                and record["source_id"] == prerequisite["source_id"]):
            scoped[prerequisite["field"]] = copy.deepcopy(prerequisite["fact"])
            reasons.append(prerequisite["rationale"])
        if scoped:
            original["current_interval"] = scoped
            changes.append({
                "evidence_id": record["evidence_id"],
                "path": ["payload", "current_interval"],
                "added_value": copy.deepcopy(scoped),
                "reasons": reasons,
            })
    return amended, changes


def semantic_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def source_hashes(root: Path, case: JsonObject) -> dict[str, str]:
    paths = [f"data/bases/{case['base_id']}.json", "data/task_requests.json",
             case["sources"]["sop_path"], case["sources"]["map_path"]]
    return {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}
