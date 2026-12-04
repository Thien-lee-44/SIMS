"""Build the fixed 24-base study without exposing answers to runtime inputs.

The dictionaries at the file boundary contain nested JSON whose native scenario
schema is checked by the bundled SIMS loader during validation.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from .common import as_object
from .common import read_json as read_checked_json
from .data_amendments import (AMENDMENT_VERSION, REFERENCE_ISSUES, amend_events, amend_procedure,
                              observation_window, source_hashes)

# Any is confined to parsed JSON; native validators check scenario field shapes.
JsonObject = dict[str, Any]

UPSTREAM_COMMIT = "44475572810921c2fecb315616d799e89f971cad"
CUTOFF_MS = 180_000
VARIANTS = ("clean", "missing", "delayed", "duplicate", "conflicting", "stale_irrelevant")
VARIANT_FILES = {
    "clean": "all_reports",
    "missing": "missing_reports",
    "delayed": "late_reports",
    "duplicate": "copied_reports",
    "conflicting": "conflicting_reports",
    "stale_irrelevant": "old_and_unrelated_reports",
}
END_STATUS = {
    "recommend_action": "final_recommendation",
    "request_information": "information_required",
    "human_handoff": "human_handoff",
}


def read_json(path: Path) -> JsonObject:
    """Read an object and reject duplicate keys and non-finite numbers."""
    return cast(JsonObject, as_object(read_checked_json(path), path.name))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_events(base: JsonObject, condition: str) -> list[JsonObject]:
    """Apply the native six-condition operations while preserving evidence bytes."""
    if condition not in VARIANTS:
        raise ValueError(f"Unknown condition: {condition}")
    events = cast(list[JsonObject], copy.deepcopy(base["events"]))
    rule = base["variants"][condition]
    reserve = {item["evidence_id"]: item for item in base["reserve_evidence"]}
    if condition == "missing":
        omitted = set(rule["leave_out"])
        events = [event for event in events if event["evidence_input"]["evidence_id"] not in omitted]
    elif condition == "delayed":
        delays = {op["evidence_id"]: op["delay_ms"] for op in rule["delay"]}
        for event in events:
            event["received_offset_ms"] += delays.get(event["evidence_input"]["evidence_id"], 0)
    elif condition in {"duplicate", "conflicting", "stale_irrelevant"}:
        for injection in rule["inject"]:
            events.append({
                "event_id": injection["event_id"], "sequence": len(events) + 1,
                "event_type": "evidence_injection",
                "received_offset_ms": injection["received_offset_ms"],
                "evidence_input": copy.deepcopy(reserve[injection["evidence_id"]]),
            })
    events.sort(key=lambda event: (event["received_offset_ms"], event["sequence"]))
    for index, event in enumerate(events, 1):
        event["sequence"] = index
    return events


def _case_sources(root: Path, base: JsonObject, condition: str, events: list[JsonObject]) -> JsonObject:
    family = base["incident_families"][0]
    task = read_json(root / "data/task_requests.json")["tasks"][base["scenario_id"]]
    scope = task["task_scope_entity_ids"]
    targets = sorted({entity for event in events for entity in event["evidence_input"]["entity_refs"]} | set(scope))
    if base["split"] == "sample":
        file_name = "steps_for_source_checks.json"
        steps = [f"intake_{base['scenario_id']}", f"location_{base['scenario_id']}"]
        original_sop_path = f"data/upstream/sops/sample_procedures/{family}/{file_name}"
        procedure = read_json(root / original_sop_path)
    else:
        file_name = "review_steps.json"
        steps = ["intake", "location" if family == "fire_smoke" else "asset-location"]
        original_sop_path = f"data/upstream/sops/sample_procedures/{family}/{file_name}"
        procedure = read_json(root / original_sop_path)
        template = read_json(root / f"data/upstream/sops/sample_procedures/{family}/steps_for_source_checks.json")
        location_template = next(step for step in template["steps"] if step["step_id"].startswith("location_"))
        # Apply the existing location rule to the public operator task's scope.
        # The generic review fixture's synthetic_scope attributes are not in the
        # campus map. An input entity name does not assert an incident fact.
        location = next(step for step in procedure["steps"] if step["step_id"] == steps[1])
        location["description"] = location_template["description"]
        location["applicability"] = copy.deepcopy(location_template["applicability"])
        location["requirements"] = []
        for entity in scope:
            requirement = copy.deepcopy(location_template["requirements"][0])
            requirement["requirement_id"] = f"req-location-{entity}"
            requirement["question"] = f"Where does the checked building map place {entity}?"
            requirement["source_specs"] = [{"kind": "dt_location", "entity_id": entity}]
            location["requirements"].append(requirement)
        procedure["schema_id"] = "case_procedure"
        procedure["step_set"] = "benchmark_case_steps"
    procedure = amend_procedure(base, procedure, task)
    sop_path = f"data/procedures/{base['scenario_id']}.{condition}.json"
    write_json(root / sop_path, procedure)
    steps += (["reporting", "occupancy", "route-information", "responder_review",
               "authorized-response-review", "handoff"] if family == "fire_smoke" else
              ["impact", "dependency-information", "hazard-screen",
               "authorized-maintenance-review", "restoration-review", "handoff"])
    return {
        "sop_path": sop_path,
        "sop_step_ids": steps,
        "map_path": "data/upstream/digital_twin/seed/campus_buildings.json",
        "context_targets": targets,
        "initial_sop_step_ids": task["initial_sop_step_ids"],
        "original_sop_path": original_sop_path,
    }


def _scenario(base: JsonObject, condition: str, events: list[JsonObject]) -> JsonObject:
    return {
        "schema_id": "scenario_definition",
        "scenario_id": base["scenario_id"],
        "scenario_input_id": base["scenario_input_id"],
        "scenario_instance_id": f"{base['scenario_id']}.{condition}",
        "evidence_variant": condition,
        "incident_families": base["incident_families"],
        "difficulty": base["difficulty"], "split": base["split"], "events": events,
    }


def _equivalence_groups(base: JsonObject, condition: str, delivered: set[str]) -> list[list[str]]:
    groups = [[item] for item in sorted(delivered)]
    if condition == "duplicate":
        for injection in base["variants"][condition]["inject"]:
            original, duplicate = injection["duplicates_evidence_id"], injection["evidence_id"]
            if original in delivered and duplicate in delivered:
                groups = [group for group in groups if original not in group and duplicate not in group]
                groups.append(sorted([original, duplicate]))
    return sorted(groups)


def _source_refs(base: JsonObject, steps: list[str]) -> list[str]:
    sop = "smoke_response" if base["incident_families"][0] == "fire_smoke" else "equipment_fault_response"
    step_set = "case_specific_steps" if base["split"] == "sample" else "benchmark_case_steps"
    return [f"{sop}::{step_set}::{step}" for step in steps]


def _base_conflicts(rubric: JsonObject, delivered: set[str]) -> list[JsonObject]:
    conflicts = []
    for index, item in enumerate(rubric.get("base_conflicts", []), 1):
        side_a = [f"e{i + 1:02d}" for i in item["a"] if f"e{i + 1:02d}" in delivered]
        side_b = [f"e{i + 1:02d}" for i in item["b"] if f"e{i + 1:02d}" in delivered]
        if side_a and side_b:
            conflicts.append({"conflict_id": f"authored-conflict-{index}",
                              "evidence_ids_a": side_a, "evidence_ids_b": side_b})
    return conflicts


def _typed_intake_is_disputed(root: Path, base: JsonObject, condition: str) -> bool:
    """A different disputed fact does not invalidate a reported intake fact."""
    if condition != "conflicting":
        return False
    case_id = f"{base['scenario_id']}.{condition}"
    case = read_json(root / "data/cases" / f"{case_id}.json")
    procedure = read_json(root / case["sources"]["sop_path"])
    intake_id = f"intake_{base['scenario_id']}" if base["split"] == "sample" else "intake"
    intake = next(step for step in procedure["steps"] if step["step_id"] == intake_id)
    for requirement in intake["requirements"]:
        values: set[str] = set()
        for source in requirement["source_specs"]:
            if source["kind"] != "evidence_field":
                continue
            for event in case["scenario"]["events"]:
                record = event["evidence_input"]
                if record["source_id"] != source["source_id"]:
                    continue
                value: object = record["payload"]
                for field in source["payload_path"]:
                    value = value.get(field) if isinstance(value, dict) else None
                if source["value_encoding"] == "tagged_fact":
                    if not isinstance(value, dict) or value.get("status") != "known":
                        continue
                    value = value.get("value")
                if value is not None:
                    values.add(json.dumps(value, sort_keys=True, ensure_ascii=False))
        if len(values) > 1:
            return True
    return False


def _new_truth(root: Path, base: JsonObject, condition: str, delivered: set[str]) -> JsonObject:
    rubric = read_json(root / "data/rubrics" / f"{base['scenario_id']}.json")
    unavailable = condition in {"missing", "delayed"}
    decision = rubric["fallback_decision"] if unavailable else rubric["clean_decision"]
    if condition == "conflicting":
        decision = rubric["conflict_decision"]
    ignored = {f"e{index + 1:02d}" for index in rubric.get("irrelevant_indices", [])}
    relevant = delivered - ignored - {"e91", "e92"}
    required = relevant - {"e93"}
    conflicts = _base_conflicts(rubric, delivered)
    if condition == "conflicting":
        for operation in base["variants"][condition]["inject"]:
            conflicts.append({"conflict_id": "variant-conflict", "evidence_ids_a": [operation["evidence_id"]],
                              "evidence_ids_b": [item for item in operation["conflicts_with"] if item in delivered]})
    allowed = list(rubric["allowed_steps"])
    if unavailable:
        # A missing observation cannot grant a permission that was only present
        # in that observation. Derive evidence-step availability from the
        # separately authored SOP requirement fields, not model output.
        available_events = [event for event in generate_events(base, condition)
                            if event["received_offset_ms"] <= CUTOFF_MS]
        facts: set[str] = set()
        for event in available_events:
            facts.update(key for key, value in event["evidence_input"]["payload"].items()
                         if isinstance(value, dict) and value.get("status") == "known" and value.get("value") is True)
        needed = {"intake": "smoke_reported" if base["incident_families"][0] == "fire_smoke" else "fault_reported",
                  "reporting": "emergency_notice_still_needed", "occupancy": "occupancy_unknown",
                  "route-information": "route_info_requested", "responder_review": "responder_review_needed",
                  "impact": "impact_unknown", "dependency-information": "dependency_review_requested",
                  "hazard-screen": "hazard_reported", "restoration-review": "restoration_requested", "handoff": "unresolved"}
        allowed = [step for step in allowed if step not in needed or needed[step] in facts]
    if _typed_intake_is_disputed(root, base, condition):
        # Only a dispute about the intake requirement removes its permission.
        # A window-position dispute, for example, does not negate a separately
        # reported abnormal room temperature or authorize an equipment diagnosis.
        allowed = [step for step in allowed if step != "intake"]
    return {
        "expected_decision": decision, "expected_end_status": END_STATUS[decision],
        "required_evidence_ids": sorted(required), "relevant_evidence_ids": sorted(relevant),
        "expected_conflicts": conflicts,
        "expects_missing_information": bool(rubric["missing"] or unavailable or conflicts),
        "required_action_step_ids": _source_refs(base, rubric["required_steps"] if decision == "recommend_action" else []),
        "allowed_action_step_ids": _source_refs(base, allowed),
        "answer_reason": rubric["reason"],
        "answer_source": f"data/rubrics/{base['scenario_id']}.json",
    }


def _development_truth(root: Path, base: JsonObject, condition: str, delivered: set[str]) -> JsonObject:
    path = root / "data/upstream/evaluation/expected_answers" / base["scenario_id"] / f"{VARIANT_FILES[condition]}.json"
    original = read_json(path)
    keys = ("expected_decision", "expected_end_status", "required_evidence_ids", "relevant_evidence_ids",
            "expected_conflicts", "expects_missing_information", "answer_reason")
    answer = {key: copy.deepcopy(original[key]) for key in keys}
    for field in ("required_evidence_ids", "relevant_evidence_ids"):
        answer[field] = [item for item in answer[field] if item in delivered]
    answer["expected_conflicts"] = [
        {**item, "evidence_ids_a": [ref for ref in item["evidence_ids_a"] if ref in delivered],
         "evidence_ids_b": [ref for ref in item["evidence_ids_b"] if ref in delivered]}
        for item in answer["expected_conflicts"]
        if set(item["evidence_ids_a"]) & delivered and set(item["evidence_ids_b"]) & delivered
    ]
    # An unresolved conflict is also an unconfirmed required fact under this
    # benchmark's explicitly declared missing-information measure.
    answer["expects_missing_information"] = bool(answer["expects_missing_information"] or answer["expected_conflicts"])
    if condition == "delayed" and base["scenario_id"] == "air_handler_fan_fault":
        withheld = set(original["required_evidence_ids"]) - delivered
        if withheld:
            answer["expects_missing_information"] = True
            if answer["expected_decision"] == "recommend_action":
                answer["expected_decision"] = "request_information"
                answer["expected_end_status"] = "information_required"
            answer["answer_reason"] += " At this package's 180-second checkpoint, the delayed fan fault indication has not arrived; a warm room alone does not establish a fan fault."
    supplement = read_json(root / "data/rubrics" / f"{base['scenario_id']}.json")
    allowed_steps = list(supplement["allowed_steps"])
    if _typed_intake_is_disputed(root, base, condition) or (base["scenario_id"] == "air_handler_fan_fault" and condition == "delayed"):
        allowed_steps = [step for step in allowed_steps if not step.startswith("intake_")]
    answer["required_action_step_ids"] = _source_refs(
        base, supplement["required_steps"] if answer["expected_decision"] == "recommend_action" else [])
    answer["allowed_action_step_ids"] = _source_refs(base, allowed_steps)
    answer["action_rubric_source"] = f"data/rubrics/{base['scenario_id']}.json"
    answer["answer_source"] = path.relative_to(root).as_posix()
    return answer


def generate_dataset(root: Path) -> JsonObject:
    """Regenerate all 144 frozen instances and separate answer files."""
    entries: list[JsonObject] = []
    amendments: list[JsonObject] = []
    prior_path = root / "data/provenance/previous_generation_hashes.json"
    if not prior_path.exists() and (root / "data/manifest.json").exists():
        prior = read_json(root / "data/manifest.json")
        snapshots = []
        for entry in prior["cases"]:
            case = read_json(root / entry["input_path"])
            snapshots.append({"case_id": entry["case_id"],
                              "input_sha256": entry["input_sha256"],
                              "answer_sha256": entry["answer_sha256"],
                              "source_hashes": source_hashes(root, case)})
        write_json(prior_path, {"schema_id": "b123_previous_generation_hashes",
                               "purpose": "provenance only; not scores or model-run results",
                               "upstream_commit": UPSTREAM_COMMIT, "cases": snapshots})
    prior_by_id = ({entry["case_id"]: entry for entry in read_json(prior_path)["cases"]}
                   if prior_path.exists() else {})
    bases = sorted((root / "data/bases").glob("*.json"))
    if len(bases) != 24:
        raise ValueError(f"Expected 24 base sources, found {len(bases)}")
    for base_path in bases:
        base = read_json(base_path)
        task = read_json(root / "data/task_requests.json")["tasks"][base["scenario_id"]]
        for condition in VARIANTS:
            all_events = generate_events(base, condition)
            events = [event for event in all_events if event["received_offset_ms"] <= CUTOFF_MS]
            sources = _case_sources(root, base, condition, events)
            procedure = read_json(root / sources["sop_path"])
            all_events, field_changes = amend_events(base, all_events, CUTOFF_MS, procedure)
            events = [event for event in all_events if event["received_offset_ms"] <= CUTOFF_MS]
            for index, event in enumerate(events, 1):
                event["sequence"] = index
            case_id = f"{base['scenario_id']}.{condition}"
            split = "development" if base["split"] == "sample" else "holdout"
            case: JsonObject = {
                "case_id": case_id, "base_id": base["scenario_id"], "split": split,
                "condition": condition, "family": base["incident_families"][0],
                "difficulty": base["difficulty"], "cutoff_ms": CUTOFF_MS,
                "task_request": task["task_request"], "task_scope_entity_ids": task["task_scope_entity_ids"],
                "source_observation_window_ms": observation_window(base, CUTOFF_MS),
                "scenario": _scenario(base, condition, events), "sources": sources,
            }
            write_json(root / "data/cases" / f"{case_id}.json", case)
            write_json(root / "data/timelines" / f"{case_id}.json", _scenario(base, condition, all_events))
            delivered = {event["evidence_input"]["evidence_id"] for event in events}
            truth = (_development_truth(root, base, condition, delivered) if split == "development"
                     else _new_truth(root, base, condition, delivered))
            truth.update({
                "schema_id": "synthetic_benchmark_answer", "case_id": case_id,
                "base_id": base["scenario_id"], "split": split, "condition": condition,
                "annotation_status": "unreviewed_synthetic", "author_kind": "automated",
                "independent_reviews": [], "official_score_available": False,
                "evidence_equivalence_groups": _equivalence_groups(base, condition, delivered),
                "source_base_sha256": file_sha256(base_path),
                "input_sha256": file_sha256(root / "data/cases" / f"{case_id}.json"),
            })
            if case_id in REFERENCE_ISSUES:
                truth["reference_issue"] = copy.deepcopy(REFERENCE_ISSUES[case_id])
            write_json(root / "data/answers" / f"{case_id}.json", truth)
            amendments.append({
                "case_id": case_id, "amendment_version": AMENDMENT_VERSION,
                "previous_generation": prior_by_id.get(case_id),
                "input_sha256": truth["input_sha256"],
                "answer_sha256": file_sha256(root / "data/answers" / f"{case_id}.json"),
                "source_hashes": source_hashes(root, case),
                "original_sop_path": sources["original_sop_path"],
                "original_sop_sha256": file_sha256(root / sources["original_sop_path"]),
                "observation_window": case["source_observation_window_ms"],
                "field_additions": field_changes,
                "original_payload_fields_preserved": True,
                "expected_decision_changed": False,
            })
            entries.append({
                "case_id": case_id, "base_id": base["scenario_id"], "split": split,
                "condition": condition, "family": case["family"], "difficulty": case["difficulty"],
                "input_path": f"data/cases/{case_id}.json", "answer_path": f"data/answers/{case_id}.json",
                "timeline_path": f"data/timelines/{case_id}.json", "cutoff_ms": CUTOFF_MS,
                "delivered_events": len(events), "withheld_future_events": len(all_events) - len(events),
                "input_sha256": truth["input_sha256"],
                "answer_sha256": file_sha256(root / "data/answers" / f"{case_id}.json"),
                "exclusion_reason": "", "annotation_status": "unreviewed_synthetic",
            })
    manifest: JsonObject = {
        "schema_id": "b123_dataset_manifest", "dataset_kind": "authored_synthetic",
        "upstream_commit": UPSTREAM_COMMIT, "base_count": 24, "case_count": len(entries),
        "development_bases": 8, "holdout_bases": 16, "cutoff_ms": CUTOFF_MS,
        "decision_scope": "one decision after chronological intake at the fixed checkpoint",
        "review_status": "unreviewed_synthetic", "official_score_available": False,
        "split_policy": "all variants of one base stay in one split",
        "source_amendment_version": AMENDMENT_VERSION,
        "corpus_role": "all 144 source variants retained; paid run selection is data/selected_cases.json",
        "cases": entries,
    }
    write_json(root / "data/manifest.json", manifest)
    write_json(root / "data/provenance/source_amendments.json", {
        "schema_id": "b123_public_source_amendments", "version": AMENDMENT_VERSION,
        "upstream_bytes_modified": False, "native_validator_modified": False,
        "rule_inputs": "public task, raw received observation, declared current incident interval; never answer labels or model output",
        "cases": amendments,
        "unresolved_source_contract_cases": [{
            "case_id": "air_handler_fan_fault.conflicting",
            "reason": "A fan-status fault and a normal airflow observation measure different quantities. The preserved public SOP has no factual prerequisite for their joint interpretation. No physical contradiction, invented unknown fact, or changed answer is introduced to force acceptance.",
            "action": "retain in paid selection and report any real-run source-contract rejection; do not discard",
        }],
        "reference_issues": REFERENCE_ISSUES,
    })
    with (root / "data/case_list.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    from .selection import generate_selection
    selected_summary = generate_selection(root)
    return {**validate_dataset(root), "selection": selected_summary}


def load_cases(root: Path) -> list[JsonObject]:
    manifest = read_json(root / "data/manifest.json")
    return [read_json(root / entry["input_path"]) for entry in manifest["cases"]]


def validate_dataset(root: Path) -> JsonObject:
    """Check coverage, split integrity, chronology and answer/input separation."""
    manifest = read_json(root / "data/manifest.json")
    entries = manifest["cases"]
    if len(entries) != 144 or len({entry["case_id"] for entry in entries}) != 144:
        raise ValueError("The dataset must contain 144 unique instances")
    splits: dict[str, set[str]] = {"development": set(), "holdout": set()}
    family_difficulty: Counter[tuple[str, str]] = Counter()
    conditions: dict[str, set[str]] = {}
    seen_bases: set[str] = set()
    withheld = 0
    for entry in entries:
        case = read_json(root / entry["input_path"])
        answer = read_json(root / entry["answer_path"])
        if file_sha256(root / entry["input_path"]) != entry["input_sha256"]:
            raise ValueError(f"Changed input: {entry['case_id']}")
        if file_sha256(root / entry["answer_path"]) != entry["answer_sha256"]:
            raise ValueError(f"Changed answer: {entry['case_id']}")
        base = case["base_id"]
        splits[case["split"]].add(base)
        conditions.setdefault(base, set()).add(case["condition"])
        if base not in seen_bases:
            family_difficulty[(case["family"], case["difficulty"])] += 1
            seen_bases.add(base)
        events = case["scenario"]["events"]
        if not events:
            raise ValueError("Every instance needs at least one received observation")
        previous = -1
        for index, event in enumerate(events, 1):
            received = event["received_offset_ms"]
            if event["sequence"] != index or not previous <= received <= case["cutoff_ms"]:
                raise ValueError(f"Invalid received chronology: {entry['case_id']}")
            if event["evidence_input"]["observed_offset_ms"] > received:
                raise ValueError("A source cannot observe a future sample")
            previous = received
        delivered = {event["evidence_input"]["evidence_id"] for event in events}
        groups = answer["evidence_equivalence_groups"]
        flat = [value for group in groups for value in group]
        if set(flat) != delivered or len(flat) != len(delivered):
            raise ValueError("Every delivered evidence item belongs to exactly one equivalence group")
        if not set(answer["required_evidence_ids"]) <= set(answer["relevant_evidence_ids"]) <= delivered:
            raise ValueError("Required/relevant evidence must have arrived before the checkpoint")
        for conflict in answer["expected_conflicts"]:
            if not conflict["evidence_ids_a"] or not conflict["evidence_ids_b"]:
                raise ValueError("Expected conflict needs two delivered sides")
            if not set(conflict["evidence_ids_a"] + conflict["evidence_ids_b"]) <= delivered:
                raise ValueError("Expected conflict cannot cite future evidence")
        if any(key.startswith("expected_") or key in {"answer_reason", "required_evidence_ids"} for key in case):
            raise ValueError("Answer labels cannot be runtime inputs")
        sources = case["sources"]
        sop = read_json(root / sources["sop_path"])
        if not set(sources["sop_step_ids"]) <= {step["step_id"] for step in sop["steps"]}:
            raise ValueError("Case selects an unknown SOP step")
        if not set(sources["initial_sop_step_ids"]) <= set(sources["sop_step_ids"]):
            raise ValueError("Initial checks must come from the same available procedure")
        public_task = read_json(root / "data/task_requests.json")["tasks"][base]
        if case["task_request"] != public_task["task_request"] or case["task_scope_entity_ids"] != public_task["task_scope_entity_ids"]:
            raise ValueError("Public task scope cannot vary with the evidence condition")
        if sources["initial_sop_step_ids"] != public_task["initial_sop_step_ids"]:
            raise ValueError("Initial checks cannot be selected from a case answer")
        valid_steps = {f"{sop['sop_id']}::{sop['step_set']}::{step['step_id']}" for step in sop["steps"]}
        for field in ("required_action_step_ids", "allowed_action_step_ids"):
            if answer[field] is not None and not set(answer[field]) <= valid_steps:
                raise ValueError("Action rubric cites an unavailable procedure step")
        if not (root / sources["map_path"]).is_file():
            raise ValueError("Missing common DT map")
        withheld += entry["withheld_future_events"]
    if splits["development"] & splits["holdout"] or {key: len(value) for key, value in splits.items()} != {"development": 8, "holdout": 16}:
        raise ValueError("Base-family split must be exactly 8 development and 16 holdout")
    if any(value != set(VARIANTS) for value in conditions.values()):
        raise ValueError("Every base must have all six evidence conditions")
    if len(family_difficulty) != 6 or set(family_difficulty.values()) != {4}:
        raise ValueError("Each family needs four simple, four medium and four complex bases")
    return {"valid": True, "base_count": 24, "case_count": 144, "development_cases": 48,
            "holdout_cases": 96, "planned_configurations": ["B1", "B2", "B3"],
            "corpus_role": "source corpus; selected paid-run schedule is defined in data/selected_cases.json",
            "withheld_future_events": withheld,
            "official_score_available": False, "review_status": "unreviewed_synthetic"}
