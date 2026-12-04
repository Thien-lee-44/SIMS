"""Fixed 72-variant paid-run selection; all 144 source variants are retained."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

from .common import as_object
from .common import read_json as read_checked_json
from .data_amendments import REFERENCE_ISSUES, semantic_digest, source_hashes

JsonObject = dict[str, Any]
SCHEMA_ID = "b123_selected_cases_v1"

# One clean case and two stresses per development base. This table also retains
# the supplied validation-regression cases and the unresolved source-contract
# case. No case is removed because it failed validation or scored poorly.
DEVELOPMENT_STRESSES = {
    "air_handler_fan_fault": ("duplicate", "conflicting"),
    "backup_power_fault": ("conflicting", "stale_irrelevant"),
    "power_and_cooling_faults": ("duplicate", "missing"),
    "smoke_in_corridor": ("delayed", "stale_irrelevant"),
    "smoke_in_room": ("missing", "stale_irrelevant"),
    "smoke_in_several_areas": ("delayed", "conflicting"),
    "smoke_near_power_panel": ("duplicate", "delayed"),
    "weak_cooling": ("missing", "stale_irrelevant"),
}

# Assigned cyclically after sorting holdout bases by family, difficulty, base ID.
# Missing and delayed are never selected together: at this fixed checkpoint
# their visible inputs are identical for all 16 holdout bases.
HOLDOUT_STRESS_PAIRS = (
    ("missing", "duplicate"),
    ("delayed", "conflicting"),
    ("missing", "stale_irrelevant"),
    ("delayed", "duplicate"),
    ("conflicting", "stale_irrelevant"),
)
PILOT_CASE_IDS = (
    "smoke_in_several_areas.clean",
    "smoke_in_several_areas.delayed",
    "smoke_near_power_panel.duplicate",
    "power_and_cooling_faults.duplicate",
    "air_handler_fan_fault.duplicate",
    "weak_cooling.clean",
)


def _read(path: Path) -> JsonObject:
    return cast(JsonObject, as_object(read_checked_json(path), path.name))


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visible_input_sha256(root: Path, case: JsonObject) -> str:
    """Hash facts, task and source contents, excluding condition/case labels.

    Retain evidence IDs, provenance and copied observations: detecting copied
    reports is a real stress condition. Do not distinguish otherwise identical
    cases merely through filenames, scenario-instance IDs or split labels.
    """
    sources = case["sources"]
    material = {
        "task_request": case["task_request"],
        "task_scope_entity_ids": case["task_scope_entity_ids"],
        "cutoff_ms": case["cutoff_ms"],
        "source_observation_window_ms": case["source_observation_window_ms"],
        "incident_families": case["scenario"]["incident_families"],
        "events": case["scenario"]["events"],
        "procedure": _read(root / sources["sop_path"]),
        "map_sha256": _file_hash(root / sources["map_path"]),
        "context_targets": sources["context_targets"],
        "available_sop_step_ids": sources["sop_step_ids"],
        "initial_sop_step_ids": sources["initial_sop_step_ids"],
    }
    return semantic_digest(material)


def generate_selection(root: Path) -> JsonObject:
    """Write the deterministic plan from public coverage and duplicate inputs."""
    manifest = _read(root / "data/manifest.json")
    by_id = {entry["case_id"]: entry for entry in manifest["cases"]}
    cases = {case_id: _read(root / entry["input_path"]) for case_id, entry in by_id.items()}
    bases = {case["base_id"]: case for case in cases.values()}
    holdout_bases = sorted((base for base in bases.values() if base["split"] == "holdout"),
                           key=lambda item: (item["family"], item["difficulty"], item["base_id"]))
    assignments = dict(DEVELOPMENT_STRESSES)
    assignments.update({case["base_id"]: HOLDOUT_STRESS_PAIRS[index % len(HOLDOUT_STRESS_PAIRS)]
                        for index, case in enumerate(holdout_bases)})
    selected_ids = sorted(f"{base_id}.{condition}" for base_id, stresses in assignments.items()
                          for condition in ("clean", *stresses))
    if len(selected_ids) != 72 or not set(selected_ids) <= set(cases):
        raise ValueError("The declared 24-base selection must contain 72 existing variants")
    visible_hashes = {case_id: visible_input_sha256(root, case) for case_id, case in cases.items()}
    groups: dict[str, list[str]] = defaultdict(list)
    for case_id, digest in visible_hashes.items():
        groups[digest].append(case_id)
    duplicate_groups = [sorted(group) for group in groups.values() if len(group) > 1]
    selected_by_digest = {visible_hashes[case_id]: case_id for case_id in selected_ids}
    if len(selected_by_digest) != len(selected_ids):
        raise ValueError("Selection contains cases with identical model-visible inputs")
    selected_entries = []
    for case_id in selected_ids:
        case, entry = cases[case_id], by_id[case_id]
        reason = ("Clean reference retained for every base" if case["condition"] == "clean" else
                  "Declared development stress coverage, including supplied validation regression cases"
                  if case["split"] == "development" else
                  "Fixed cyclic stress assignment by family/difficulty/base ID; no answer or score used")
        if case_id == "air_handler_fan_fault.conflicting":
            reason += "; retained despite unresolved source-contract limitation"
        selected_entries.append({
            "case_id": case_id, "base_id": case["base_id"], "split": case["split"],
            "condition": case["condition"], "family": case["family"], "difficulty": case["difficulty"],
            "input_sha256": entry["input_sha256"], "answer_sha256": entry["answer_sha256"],
            "visible_input_sha256": visible_hashes[case_id],
            "source_hashes": source_hashes(root, case), "selection_reason": reason,
        })
        if case_id in REFERENCE_ISSUES:
            selected_entries[-1]["reference_issue"] = REFERENCE_ISSUES[case_id]
    omitted = []
    for case_id in sorted(set(cases) - set(selected_ids)):
        matched = selected_by_digest.get(visible_hashes[case_id])
        reason = (f"Identical visible task, observations and source contents at the 180-second checkpoint to selected case {matched}"
                  if matched else "Reduced design retains clean plus two predeclared stresses per base; this condition is covered on other bases")
        omitted.append({"case_id": case_id, "base_id": cases[case_id]["base_id"],
                        "split": cases[case_id]["split"], "condition": cases[case_id]["condition"],
                        "visible_input_sha256": visible_hashes[case_id],
                        "input_sha256": by_id[case_id]["input_sha256"],
                        "reason": reason + "; retained in the full 144-variant source corpus, not deleted or omitted because of a model outcome"})
    counts = {
        "base_situations": 24, "selected_variants": 72,
        "development_bases": 8, "holdout_bases": 16,
        "development_variants": 24, "holdout_variants": 48,
        "configurations": 3, "development_repetitions": 1, "holdout_repetitions": 2,
        "planned_model_runs": 360, "pilot_runs_included_in_plan": 18,
        "full_source_variants": 144,
        "full_source_unique_visible_inputs": len(groups),
        "selected_unique_visible_inputs": len(selected_by_digest),
        "selected_conditions": dict(sorted(Counter(cases[case_id]["condition"] for case_id in selected_ids).items())),
        "selected_conditions_by_split": {
            split: dict(sorted(Counter(cases[case_id]["condition"] for case_id in selected_ids
                                       if cases[case_id]["split"] == split).items()))
            for split in ("development", "holdout")
        },
    }
    document = {
        "schema_id": SCHEMA_ID, "protocol_id": "b123_72_public_source_v1",
        "selection_reason": "24 distinct base situations; one clean and two stress variants per base; preserve all base families and difficulty levels, retain regression cases, avoid identical visible inputs; no score-based exclusion",
        "case_ids": selected_ids, "pilot_case_ids": list(PILOT_CASE_IDS),
        "cases": selected_entries, "omitted": omitted, "counts": counts,
        "visible_input_duplicate_groups_in_full_corpus": sorted(duplicate_groups),
        "manifest_sha256": _file_hash(root / "data/manifest.json"),
        "source_amendments_sha256": _file_hash(root / "data/provenance/source_amendments.json"),
        "statistical_unit": "base situation; evidence variants and repetitions are not independent incidents",
        "delayed_condition_interpretation": "At the fixed 180-second decision checkpoint, delayed and missing holdout variants have identical visible inputs. Selected delayed cases test evidence not yet received, not recovery after late arrival.",
        "score_comparability": "New source annotations/procedures have new hashes. Do not pool prior package results with this protocol.",
        "unresolved_cases_retained": ["air_handler_fan_fault.conflicting"],
        "reference_issues": REFERENCE_ISSUES,
    }
    path = root / "data/selected_cases.json"
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    return validate_selection(root)


def load_selection(root: Path) -> JsonObject:
    document = _read(root / "data/selected_cases.json")
    if document.get("schema_id") != SCHEMA_ID:
        raise ValueError("Unsupported selected-case manifest schema")
    return document


def validate_selection(root: Path) -> JsonObject:
    """Static integrity only; does not execute any model or native workflow."""
    document = load_selection(root)
    case_ids = document["case_ids"]
    if len(case_ids) != 72 or len(set(case_ids)) != 72:
        raise ValueError("The paid selection must contain exactly 72 unique case IDs")
    entries = {entry["case_id"]: entry for entry in document["cases"]}
    if set(entries) != set(case_ids):
        raise ValueError("Selection case IDs and provenance entries disagree")
    if document["manifest_sha256"] != _file_hash(root / "data/manifest.json"):
        raise ValueError("Source corpus changed after selected-case manifest was frozen")
    if document["source_amendments_sha256"] != _file_hash(root / "data/provenance/source_amendments.json"):
        raise ValueError("Source amendment record changed after selection was frozen")
    counts: Counter[str] = Counter()
    bases: dict[str, list[str]] = defaultdict(list)
    hashes: set[str] = set()
    for case_id, entry in entries.items():
        case = _read(root / "data/cases" / f"{case_id}.json")
        for field, path in (("input_sha256", f"data/cases/{case_id}.json"),
                            ("answer_sha256", f"data/answers/{case_id}.json")):
            if entry[field] != _file_hash(root / path):
                raise ValueError(f"Selection hash mismatch for {case_id}: {field}")
        if entry["source_hashes"] != source_hashes(root, case):
            raise ValueError(f"Selected source inputs changed: {case_id}")
        digest = visible_input_sha256(root, case)
        if digest != entry["visible_input_sha256"] or digest in hashes:
            raise ValueError(f"Changed or repeated visible input: {case_id}")
        hashes.add(digest)
        counts[case["split"]] += 1
        bases[case["base_id"]].append(case["condition"])
    if counts != Counter({"development": 24, "holdout": 48}):
        raise ValueError("Selection must contain 24 development and 48 holdout variants")
    if len(bases) != 24 or any(len(values) != 3 or "clean" not in values for values in bases.values()):
        raise ValueError("Each base needs exactly one clean and two stress variants")
    if not set(document["pilot_case_ids"]) <= set(case_ids):
        raise ValueError("Pilot cases must reuse the paid selection")
    if any(entries[case_id]["split"] != "development" for case_id in document["pilot_case_ids"]):
        raise ValueError("Pilot may not inspect holdout cases")
    return {"valid": True, "check_kind": "static_data_integrity_only", **document["counts"]}
