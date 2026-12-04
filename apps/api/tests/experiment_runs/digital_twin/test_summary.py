"""Check paired pooling, saved failures and shared-input comparison guards."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from dt_benchmark_test_setup import shared_test_workspace

from incident_platform.experiments.digital_twin.common import (
    JsonObject,
    load_json,
    sha256_file,
    write_json,
)
from incident_platform.experiments.digital_twin.dataset import data_hash, load_cases
from incident_platform.experiments.digital_twin.scoring import METHODS
from incident_platform.experiments.digital_twin.summary import summarize_runs

ROOT = shared_test_workspace()
CASES = load_cases(ROOT, "evaluation")
DATA_HASH = data_hash(ROOT)
ANSWER_HASH = sha256_file(ROOT / "data/answers/answers.jsonl")


def case_scores(case: JsonObject) -> list[JsonObject]:
    return [
        {
            "case_id": case["case_id"],
            "method": method,
            "repeat": 0,
            **{
                field: case[field]
                for field in ("building_id", "group", "layout_group", "split", "room_count")
            },
            "engine_mode": "model_api",
            "status": "completed",
            "valid_decision": True,
            "task_success": True,
            "wall_seconds": 10.0,
            "total_tokens": 100.0,
            "input_tokens": 80.0,
            "output_tokens": 20.0,
            "operational_measurements_complete": True,
            "usage_available": True,
        }
        for method in METHODS
    ]


def save_scores(folder: Path, rows: list[JsonObject], profile: JsonObject | None = None) -> None:
    write_json(folder / "analysis/per_case.json", rows)
    summary: JsonObject = {
        "run_id": folder.name,
        "data_hash": DATA_HASH,
        "answer_file_sha256": ANSWER_HASH,
        "engine_mode": "model_api",
        "methods": list(METHODS),
        "repetitions": [0],
        "planned_records": len(rows),
        "case_count": len({row["case_id"] for row in rows}),
    }
    write_json(folder / "analysis/summary.json", summary)
    if profile is not None:
        write_json(folder / "run.json", {**summary, **profile})


class SummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory(prefix="sims-summary-tests-")
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def test_pool_keeps_valid_wrong_cases_and_removes_errors_as_whole_pairs(self) -> None:
        groups = [case_scores(case) for case in CASES[:6]]
        groups[0][-1]["task_success"] = False
        groups[1][0].update(status="api_error", valid_decision=False, task_success=False)
        groups[2][-1]["operational_measurements_complete"] = False
        for row in groups[3]:
            row.update(status="not_started", valid_decision=False, task_success=False)
        for row in groups[4][1:]:
            row.update(status="not_started", valid_decision=False, task_success=False)
        groups[5][-1]["wall_seconds"] = 10000.0
        early, later = self.root / "early", self.root / "later"
        save_scores(early, [row for group in groups[:3] for row in group])
        save_scores(later, [row for group in groups[3:] for row in group])
        output = self.root / "pooled"
        result = summarize_runs(ROOT, [early, later], output)
        self.assertEqual(result["planned_unique_cases"], 6)
        self.assertEqual(result["finished_six_method_cases"], 4)
        self.assertEqual(result["quality_cases"], 3)
        self.assertEqual(result["resource_cases"], 2)
        methods = {row["method"]: row for row in load_json(output / "pooled_summary.json")}
        self.assertEqual(methods["typed_dt"]["task_success_count"], 2)
        self.assertEqual(methods["dt_off"]["task_success_count"], 3)
        self.assertEqual(methods["typed_dt"]["wall_seconds_mean"], 5005.0)
        self.assertEqual(methods["typed_dt"]["wall_seconds_max"], 10000.0)
        self.assertEqual({row["resource_cases"] for row in methods.values()}, {2})
        inclusion = {row["case_id"]: row for row in load_json(output / "case_inclusion.json")}
        self.assertTrue(inclusion[CASES[0]["case_id"]]["quality_included"])
        self.assertFalse(inclusion[CASES[1]["case_id"]]["quality_included"])
        self.assertTrue(inclusion[CASES[2]["case_id"]]["quality_included"])
        self.assertFalse(inclusion[CASES[2]["case_id"]]["resources_included"])
        self.assertEqual(
            inclusion[CASES[3]["case_id"]]["quality_reason"], "six_method_case_not_started"
        )
        self.assertEqual(
            inclusion[CASES[4]["case_id"]]["quality_reason"], "incomplete_six_method_case"
        )
        self.assertEqual(len(load_json(output / "pooled_quality_per_case.json")), 18)
        self.assertEqual(len(load_json(early / "analysis/per_case.json")), 18)
        self.assertEqual(len(load_json(later / "analysis/per_case.json")), 18)
        saved = load_json(output / "compact_report_values.json")
        self.assertFalse(saved["shared_metadata_checks"]["provider"]["all_runs_provide_value"])

    def test_one_full_run_uses_every_evaluation_case(self) -> None:
        rows = [row for case in CASES for row in case_scores(case)]
        rows[-1]["task_success"] = False
        folder = self.root / "complete"
        save_scores(folder, rows)
        result = summarize_runs(ROOT, [folder], self.root / "pooled")
        self.assertEqual(result["planned_unique_cases"], len(CASES))
        self.assertEqual(result["quality_cases"], len(CASES))
        self.assertEqual(result["resource_cases"], len(CASES))

    def test_no_valid_case_writes_empty_rates_without_division_by_zero(self) -> None:
        rows = case_scores(CASES[0])
        rows[0].update(status="invalid_decision", valid_decision=False, task_success=False)
        folder = self.root / "invalid"
        save_scores(folder, rows)
        result = summarize_runs(ROOT, [folder], self.root / "pooled")
        self.assertEqual(result["quality_cases"], 0)
        summary = load_json(self.root / "pooled/compact_report_values.json")
        self.assertTrue(
            all(row["difference_percentage_points"] is None for row in summary["paired"])
        )
        self.assertTrue(all(row["task_success_rate"] is None for row in summary["methods"]))

    def test_overlapping_cases_and_duplicate_slots_are_rejected(self) -> None:
        rows = case_scores(CASES[0])
        first, second = self.root / "first", self.root / "second"
        save_scores(first, rows)
        save_scores(second, rows)
        with self.assertRaisesRegex(ValueError, "overlap across run"):
            summarize_runs(ROOT, [first, second], self.root / "pooled")
        save_scores(first, rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "Duplicate method"):
            summarize_runs(ROOT, [first], self.root / "pooled")

    def test_missing_method_and_extra_repeat_are_rejected(self) -> None:
        folder = self.root / "partial"
        rows = case_scores(CASES[0])
        save_scores(folder, rows[:-1])
        with self.assertRaisesRegex(ValueError, "exactly six method"):
            summarize_runs(ROOT, [folder], self.root / "pooled")
        rows[0]["repeat"] = 1
        save_scores(folder, rows)
        with self.assertRaisesRegex(ValueError, "repeat zero"):
            summarize_runs(ROOT, [folder], self.root / "pooled")

    def test_input_answer_and_case_metadata_mismatches_are_rejected(self) -> None:
        folder = self.root / "changed"
        for field in ("data_hash", "answer_file_sha256"):
            with self.subTest(field=field):
                save_scores(folder, case_scores(CASES[0]))
                summary = load_json(folder / "analysis/summary.json")
                summary[field] = "changed"
                write_json(folder / "analysis/summary.json", summary)
                with self.assertRaisesRegex(ValueError, field):
                    summarize_runs(ROOT, [folder], self.root / "pooled")
        rows = case_scores(CASES[0])
        rows[0]["room_count"] += 1
        save_scores(folder, rows)
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            summarize_runs(ROOT, [folder], self.root / "pooled")

    def test_provider_generation_and_source_changes_are_rejected(self) -> None:
        first, second = self.root / "first", self.root / "second"
        profile: JsonObject = {
            "source_hash": "same-source",
            "provider": {"model": "fixed-test-model", "endpoint": "http://localhost"},
            "config": {"generation": {"max_tokens": 4096}, "context": {"max_depth": 8}},
        }
        save_scores(first, case_scores(CASES[0]), profile)
        for field in ("provider", "generation", "source_hash"):
            with self.subTest(field=field):
                changed = copy.deepcopy(profile)
                if field == "provider":
                    changed["provider"]["model"] = "different-test-model"
                elif field == "generation":
                    changed["config"]["generation"]["max_tokens"] = 2048
                else:
                    changed["source_hash"] = "different-source"
                save_scores(second, case_scores(CASES[1]), changed)
                with self.assertRaisesRegex(ValueError, field):
                    summarize_runs(ROOT, [first, second], self.root / "pooled")

    def test_selection_set_and_total_spending_stop_do_not_change_reasoning_parity(self) -> None:
        first, second = self.root / "first", self.root / "second"
        profile: JsonObject = {
            "provider": {"model": "fixed-test-model"},
            "config": {
                "selection": {"set": "primary"},
                "generation": {"max_tokens": 4096},
                "limits": {"max_model_calls": 10, "estimated_cost_limit_usd": 5},
            },
        }
        save_scores(first, case_scores(CASES[0]), profile)
        changed = copy.deepcopy(profile)
        changed["config"]["selection"]["set"] = "supplemental"
        changed["config"]["limits"]["estimated_cost_limit_usd"] = 10
        save_scores(second, case_scores(CASES[1]), changed)
        result = summarize_runs(ROOT, [first, second], self.root / "pooled")
        self.assertEqual(result["quality_cases"], 2)

    def test_unscored_runs_request_scoring_without_creating_results(self) -> None:
        output = self.root / "pooled"
        with self.assertRaisesRegex(ValueError, "run score before summarize"):
            summarize_runs(ROOT, [self.root / "not-scored"], output)
        self.assertFalse(output.exists())

    def test_summary_output_cannot_change_the_workspace_input_checksum(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside the workspace data folder"):
            summarize_runs(ROOT, [self.root / "not-scored"], ROOT / "data/summary")
        self.assertFalse((ROOT / "data/summary").exists())


if __name__ == "__main__":
    unittest.main()
