"""Synthetic unit fixtures only; these are not benchmark measurements."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.common.content_hash import hash_bytes
from incident_platform.evaluation.building_benchmark import (
    BuildingComparison,
    EvaluationTruth,
    SharedTrialInputs,
    TrialObservations,
    check_comparison,
    score_trials,
)

DIGEST = hash_bytes(b"synthetic unit input, not a measured run")


def shared():
    required = {
        name: DIGEST for name in SharedTrialInputs.model_fields if name.endswith("_checksum")
    }
    return dict(required, building_id="synthetic_building", physical_run_id="synthetic_physics",
                step_seconds=10, duration_seconds=120, analysis_cutoff_seconds=120,
                saved_read_budget=4, new_read_budget=2, timeout_seconds=90)


def pair(kind="dt_context"):
    variants = [(False, False, "entropy"), (True, False, "entropy"), (True, True, "entropy")]
    if kind == "reading_policy":
        variants = [(True, True, "fixed"), (True, True, "entropy")]
    return {"purpose": "synthetic_unit_test", "pair_id": "synthetic_pair", "comparison": kind,
                "cells": [{"attempt_id": f"synthetic_arm_{i}", "shared": shared(),
                            "digital_twin_visible": dt, "source_result_visible": source, "reading_policy": policy}
                       for i, (dt, source, policy) in enumerate(variants)]}


def time(second):
    return {"at": "2026-11-30T15:00:00+07:00", "elapsed_seconds": float(second)}


def observed(name, alerts=(), *, source="weak_supply_fan", complete=True, duration=120):
    result = {"status": "identified" if source else "unresolved", "source": source,
                  "finished": time(110), "reason": None, "saved_reads": 2, "new_reads": 0, "plan_status": "planned"}
    return {"run_id": name, "building_id": "synthetic_building", "observation_checksum": DIGEST,
                "started_at": "2026-11-30T08:00:00Z", "observed_until": time(duration if complete else 50),
                "planned_duration_seconds": float(duration), "monitoring_complete": complete,
                "alerts": [time(value) for value in alerts], "source_result": result,
                "final_response": time(130), "content_review": "unreviewed"}


def truth(name, source="weak_supply_fan", family="hvac"):
    return {"run_id": name, "building_id": "synthetic_building", "observation_checksum": DIGEST,
                "family": family, "expected_source": source,
                "onset_elapsed_seconds": None if source == "normal_operation" else 60.0,
                "event_end_elapsed_seconds": None if source == "normal_operation" else 100.0}


def score(rows, truths):
    return score_trials(
        TrialObservations.model_validate({"purpose": "synthetic_unit_test", "trials": rows}),
        EvaluationTruth.model_validate({"purpose": "synthetic_unit_test", "trials": truths}),
    )


@pytest.mark.parametrize("kind", ["dt_context", "reading_policy"])
def test_pair_has_only_one_changed_factor_and_never_grants_run_permission(kind):
    report = check_comparison(BuildingComparison.model_validate(pair(kind)))
    assert report["status"] == "declared_aligned"
    assert report["execution_authorized"] is False and report["artifact_bytes_verified"] is False


@pytest.mark.parametrize("field,value", [
    ("physical_run_id", "different_physics"), ("saved_read_budget", 6),
    ("observation_checksum", hash_bytes(b"different readings")),
    ("provider_settings_checksum", hash_bytes(b"different model")),
])
def test_shared_mismatch_retained_as_not_comparable(field, value):
    value_pair = pair()
    value_pair["cells"][1]["shared"][field] = value
    report = check_comparison(BuildingComparison.model_validate(value_pair))
    assert report["status"] == "not_comparable" and field in report["different_factors"]


def test_missing_common_input_does_not_prove_alignment():
    value = pair()
    for cell in value["cells"]:
        cell["shared"]["reference_checksum"] = None
    assert check_comparison(BuildingComparison.model_validate(value))["status"] == "unverified"


@pytest.mark.parametrize("change", ["duplicate", "truth", "wrong_visibility", "policy", "partial"])
def test_invalid_arms_and_truth_leak_are_rejected(change):
    value = pair()
    if change == "duplicate":
        value["cells"][1]["attempt_id"] = value["cells"][0]["attempt_id"]
    elif change == "truth":
        value["cells"][0]["shared"]["expected_source"] = "weak_supply_fan"
    elif change == "wrong_visibility":
        value["cells"][0]["source_result_visible"] = True
    elif change == "policy":
        value["cells"][0]["reading_policy"] = "fixed"
    else:
        value["cells"].pop()
    with pytest.raises(ValidationError):
        BuildingComparison.model_validate(value)


def test_detection_source_and_content_are_scored_separately_with_censoring():
    rows = [observed("hit", (30, 70)), observed("miss", (), source="normal_operation"),
            observed("partial", (), complete=False), observed("healthy", (), source="normal_operation"),
            observed("false", (20,), source="reduced_cooling"), observed("open", (75,), source=None)]
    truths = [truth(r["run_id"], "normal_operation" if r["run_id"] in ("healthy", "false")
                    else "weak_supply_fan") for r in rows]
    result = score(rows, truths)
    group = result["groups"][0]
    assert result["research_result"] is False and result["ui_acceptance_included"] is False
    assert group["complete_fault_trials"] == 3 and group["detected_faults"] == 2
    assert group["missed_faults"] == 1 and group["incomplete_monitoring"] == 1
    assert group["fault_reported_normal"] == 1 and group["normal_reported_fault"] == 1
    assert group["normal_trial_false_alert_rate"] == .5
    assert group["false_alerts_per_normal_hour"] == 15
    hit = result["trials"][0]
    assert hit["detection_latency_seconds"] == 10 and hit["alerts_outside_event"] == 1
    assert hit["content_review"] == "unreviewed"
    assert result["trials"][2]["detection"] == "censored"


@pytest.mark.parametrize("status", ["not_run", "unavailable", "failed", "unresolved"])
def test_unavailable_failed_unrun_and_unresolved_are_distinct(status):
    row = observed("a")
    row["source_result"].update(status=status, source=None, reason="missing_input",
                               plan_status="unavailable" if status == "unavailable" else "not_run")
    if status == "not_run":
        row["source_result"].update(finished=None, saved_reads=None, new_reads=None)
    result = score([row], [truth("a")])
    assert result["trials"][0]["source_score"] == status
    assert result["groups"][0]["fault_source_outcomes"] == {status: 1}


def test_smoke_never_combined_with_hvac_and_empty_denominators_are_null():
    result = score([observed("smoke"), observed("normal", source="normal_operation")],
                   [truth("smoke", "smoke", "protective_smoke"), truth("normal", "normal_operation")])
    assert len(result["groups"]) == 2
    hvac = next(group for group in result["groups"] if group["family"] == "hvac")
    assert hvac["detection_rate"] is None


@pytest.mark.parametrize("change", ["duplicate", "hash", "scope", "mixed", "late_onset"])
def test_wrong_truth_binding_or_mixed_dataset_is_rejected(change):
    rows, truths = [observed("a")], [truth("a")]
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "hash":
        truths[0]["observation_checksum"] = hash_bytes(b"other")
    elif change == "scope":
        truths[0]["building_id"] = "other"
    elif change == "late_onset":
        truths[0].update(onset_elapsed_seconds=130, event_end_elapsed_seconds=140)
    if change == "mixed":
        actual = TrialObservations.model_validate({"purpose": "readiness", "trials": rows})
        expected = EvaluationTruth.model_validate({"purpose": "scored", "trials": truths})
        with pytest.raises(ValueError):
            score_trials(actual, expected)
    else:
        with pytest.raises(ValueError):
            score(rows, truths)


def test_actual_cli_reads_separate_inputs_and_refuses_overwrite(tmp_path):
    inputs, targets, output = (tmp_path / name for name in ("observed.json", "truth.json", "score.json"))
    inputs.write_text(json.dumps({"purpose": "synthetic_unit_test", "trials": [observed("a", (70,))]}))
    targets.write_text(json.dumps({"purpose": "synthetic_unit_test", "trials": [truth("a")]}))
    command = [sys.executable, "-m", "incident_platform.evaluation.building_benchmark_cli",
               "score", "--observations", str(inputs), "--truth", str(targets), "--output", str(output)]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")}
    first = subprocess.run(command, check=False, env=env, capture_output=True, text=True, timeout=30)
    assert first.returncode == 0, first.stderr
    assert json.loads(output.read_text())["research_result"] is False
    before = output.read_bytes()
    assert subprocess.run(command, check=False, env=env, capture_output=True, timeout=30).returncode != 0
    assert output.read_bytes() == before
