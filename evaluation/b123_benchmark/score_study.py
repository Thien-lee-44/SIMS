"""Score saved run rows using the recorded comparison rules."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

DISPUTED_CASE = "air_handler_fan_fault.conflicting"
DISPUTED_METRICS = (
    "candidate_decision_agreement", "accepted_decision_agreement",
    "conflict_precision", "conflict_recall", "matched_conflict_groups",
    "missing_information_agreement", "synthetic_complete_agreement",
)
IDENTITY_FIELDS = ("run_id", "case_id", "configuration", "comparison_inputs_hash",
                   "config_hash", "repetition_index")
from b123.analysis import check_rows, export_analysis
from b123 import SOURCE_ROOT
from b123.common import as_object, digest, file_digest, read_json
from b123.dataset import load_cases
from b123.runner import _saved_result
from study_inputs import EPISODE_COUNT, MANIFEST_HASH, check_inputs
from b123.scoring import score_run


def output_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def overlay(rows: list[dict]) -> list[dict]:
    """Return a separate view; do not alter raw rows or synthetic answer bytes."""
    result = copy.deepcopy(rows)
    for row in result:
        if row["case_id"] != DISPUTED_CASE:
            continue
        for name in DISPUTED_METRICS:
            row[name] = None
        row["content_score_overlay"] = "N/A_predeclared_disputed_reference"
        row["score_unavailable_reason"] = (
            "Predeclared reference dispute: decision, conflict, missing-information "
            "and complete-agreement content metrics are N/A. Native and technical "
            "outcomes remain recorded; the frozen raw scorer output is retained separately."
        )
    return result


def prepare(root: Path, results: Path) -> tuple[list[dict], list[dict], dict]:
    plan, settings = check_inputs(root)
    harness = root / "harness/sims-b123-benchmark"
    jobs = [as_object(row["job"]) for row in plan["rows"]]
    if (results / "settings.json").is_file() and read_json(results / "settings.json") != settings:
        raise ValueError("Saved run settings differ from the checked study")
    if ((results / "source_hashes.json").is_file()
            and read_json(results / "source_hashes.json") != read_json(root / "source-files.json")):
        raise ValueError("Saved run source hashes differ from the checked study")
    cases = {case["case_id"]: case for case in load_cases(harness)}
    rows, result_hashes, absent_results = [], {}, []
    for job in jobs:
        path = results / "runs" / str(job["run_id"]) / "result.json"
        before = file_digest(path) if path.exists() else None
        saved = _saved_result(results, job)
        if any(saved.get(key) != job[key] for key in IDENTITY_FIELDS):
            raise ValueError("saved result identity mismatch")
        if before is None:
            absent_results.append(str(path))
        else:
            result_hashes[str(path)] = before
        # Programmatic use of locked answers only. Never log their contents.
        answer = as_object(read_json(harness / str(job["answer_path"])))
        rows.append(score_run(cases[str(job["case_id"])], answer, saved))
    check_rows(rows)
    raw_digest = digest(rows)
    reviewed = overlay(rows)
    if digest(rows) != raw_digest:
        raise AssertionError("overlay modified raw scores")
    for raw, view in zip(rows, reviewed, strict=True):
        changed = {key for key in raw.keys() | view.keys() if raw.get(key) != view.get(key)}
        if raw["case_id"] != DISPUTED_CASE and changed:
            raise AssertionError("overlay affected another case")
        if raw["case_id"] == DISPUTED_CASE and not changed <= set(DISPUTED_METRICS) | {
            "score_unavailable_reason", "content_score_overlay"
        }:
            raise AssertionError("overlay affected technical metrics")
    for name, expected in result_hashes.items():
        if file_digest(Path(name)) != expected:
            raise RuntimeError("results changed during scoring; retry offline snapshot")
    if any(Path(name).exists() for name in absent_results):
        raise RuntimeError("a result appeared during scoring; retry offline snapshot")
    check_inputs(root)
    provenance = {
        "at_utc": datetime.now(timezone.utc).isoformat(), "planned_episodes": EPISODE_COUNT,
        "manifest_sha256": MANIFEST_HASH, "manifest_file_sha256": file_digest(root / "full-plan.json"),
        "study_version": plan["study_version"], "scorer_source_sha256": file_digest(harness / "b123/scoring.py"),
        "analysis_source_sha256": file_digest(harness / "b123/analysis.py"),
        "exporter_sha256": file_digest(Path(__file__)), "settings_sha256": file_digest(root / "study-settings.json"),
        "source_manifest_sha256": file_digest(root / "source-files.json"),
        "native_source_root": str(SOURCE_ROOT), "raw_rows_canonical_sha256": raw_digest,
        "overlay_rows_canonical_sha256": digest(reviewed), "result_hashes": result_hashes,
        "missing_result_paths": absent_results, "historical_pilot_excluded": 18,
        "current_validation_reused": sum(bool(r["reuse_current_validation"]) for r in plan["rows"]),
        "input_and_answer_contents_logged": False, "external_calls": 0,
        "selection": "Every locked full-plan row, using its actual job.run_id; historical IDs excluded.",
        "raw_policy": "Unmodified frozen b123.scoring.score_run output.",
        "overlay_policy": {
            "case_id": DISPUTED_CASE, "metrics": list(DISPUTED_METRICS),
            "reason": "Predeclared disputed synthetic reference, not outcome-driven tuning.",
            "other_metrics_unchanged": True,
        },
        "evaluation": settings["evaluation"],
    }
    return rows, reviewed, provenance


def score(root: Path, results: Path, target: Path) -> dict[str, object]:
    if target == results or target.is_relative_to(results):
        raise ValueError("Choose a new score folder outside the saved run folder")
    raw, reviewed, provenance = prepare(root, results)
    evaluation = provenance["evaluation"]
    options = {"bootstrap_samples": int(evaluation["bootstrap_samples"]),
               "bootstrap_seed": int(evaluation["bootstrap_seed"])}
    target.mkdir()
    raw_progress = export_analysis(raw, target / "raw", **options)
    reviewed_progress = export_analysis(reviewed, target / "disputed-content-overlay", **options)
    if raw_progress["planned_runs"] != EPISODE_COUNT or reviewed_progress["planned_runs"] != EPISODE_COUNT:
        raise ValueError("Scoring did not keep every planned row")
    output_json(target / "provenance.json", provenance)
    exported = {str(path.relative_to(target)): file_digest(path)
                for path in sorted(target.rglob("*")) if path.is_file()}
    output_json(target / "export-manifest.json", {
        "files": exported, "raw_progress": raw_progress, "overlay_progress": reviewed_progress,
        "historical_pilot_excluded": 18,
        "note": "Agreement with synthetic references is a separate measure from operator review.",
    })
    return {"output_dir": str(target), "planned_runs": raw_progress["planned_runs"],
            "completed_runs": raw_progress["completed_runs"], "failed_runs": raw_progress["failed_runs"],
            "unexecuted_runs": raw_progress["unexecuted_runs"], "external_calls": 0}
