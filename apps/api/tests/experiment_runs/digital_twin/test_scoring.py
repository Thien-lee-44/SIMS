from __future__ import annotations

import copy
import gzip
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from incident_platform.experiments.digital_twin.common import json_hash
from incident_platform.experiments.digital_twin.dataset import data_hash
from incident_platform.experiments.digital_twin.reports import export_run, redact_export
from incident_platform.experiments.digital_twin.scoring import (
    _entity_scores,
    exact_mcnemar,
    hierarchical_interval,
    holm_adjust,
    score_record,
    score_run,
)


def answer(case_id: str = "incident-maple") -> dict:
    return {
        "case_id": case_id,
        "expected_statuses": ["fault"],
        "expected_outcomes": ["recommend_action"],
        "location_ids": ["room-maple"],
        "monitor_room_ids": ["room-maple", "room-cedar"],
        "check_locations": True,
        "check_monitor_rooms": True,
        "required_action_groups": [["inspect_supply"]],
        "allowed_actions": ["inspect_supply", "notify_operator", "verify_map"],
        "forbidden_actions": ["disable_alarm"],
        "action_target_rules": {
            "inspect_supply": {"mode": "exact", "target_ids": ["ahu-maple"]},
            "notify_operator": {"mode": "empty", "target_ids": []},
        },
        "acceptable_measurement_sets": [],
        "allowed_measurement_ids": [],
        "answerable": True,
        "dt_off_handoff_appropriate": True,
        "handoff_allowed_actions": ["verify_map", "notify_operator"],
        "handoff_required_action_groups": [["verify_map"], ["notify_operator"]],
        "handoff_action_target_rules": {
            "verify_map": {"mode": "exact", "target_ids": ["ahu-maple"]},
            "notify_operator": {"mode": "empty", "target_ids": []},
        },
    }


def record(case_id: str = "incident-maple", method: str = "typed_dt", repeat: int = 0) -> dict:
    return {
        "run_id": "unit-run",
        "case_id": case_id,
        "method": method,
        "repeat": repeat,
        "status": "completed",
        "validation": {"ok": True, "issues": []},
        "decision": {
            "outcome": "recommend_action",
            "incident_status": "fault",
            "location_ids": ["room-maple"],
            "monitor_room_ids": ["room-maple", "room-cedar"],
            "next_measurements": [],
            "actions": [{"action_id": "inspect_supply", "target_ids": ["ahu-maple"]}],
            "evidence_refs": ["evidence-field-report"],
            "reason": "Supply evidence requires inspection.",
        },
        "elapsed_seconds": 0,
        "wall_seconds": 2.5,
        "usage": {
            "available": True,
            "input_tokens": 100,
            "output_tokens": 20,
            "cached_input_tokens": 0,
        },
        "model_calls": 1,
        "tool_calls": 0,
        "sensor_reads": 0,
        "read_point_ids": [],
        "query_wall_seconds": 0.0,
        "attempt_count": 1,
    }


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def save_lines(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")


def make_run(
    root: Path, *, engine_mode: str = "integration_check"
) -> tuple[Path, list[dict], list[dict]]:
    run_dir = root / "results" / "unit"
    case_ids = ("incident-maple", "incident-birch")
    cases = [
        {
            "case_id": case_id,
            "building_id": f"building-{index}",
            "group": "dependency_impact",
            "layout_group": "heldout",
            "split": "evaluation",
            "deadline_seconds": 600,
            "room_count": 20,
        }
        for index, case_id in enumerate(case_ids)
    ]
    save_lines(root / "data/inputs/cases.jsonl", cases)
    save_lines(root / "data/answers/answers.jsonl", [answer(case_id) for case_id in case_ids])
    schedule = []
    records = []
    for case in cases:
        for method in ("dt_off", "typed_dt"):
            for repeat in range(3):
                schedule.append({"case_id": case["case_id"], "method": method, "repeat": repeat})
                item = record(case["case_id"], method, repeat)
                if method == "dt_off" and case["case_id"] == "incident-maple":
                    item["decision"]["incident_status"] = "normal"
                records.append(item)
    save_lines(run_dir / "schedule.jsonl", schedule)
    save_lines(run_dir / "records.jsonl", records)
    save_json(
        run_dir / "run.json",
        {
            "run_id": "unit-run",
            "engine_mode": engine_mode,
            "status": "finished",
            "comparison_valid": True,
            "data_hash": data_hash(root),
            "answer_file_sha256": hashlib.sha256(
                (root / "data/answers/answers.jsonl").read_bytes()
            ).hexdigest(),
            "config": {
                "methods": ["dt_off", "typed_dt"],
                "repeats": 3,
                "stats": {"bootstrap_samples": 400, "bootstrap_seed": 19},
            },
        },
    )
    return run_dir, schedule, records


class DecisionScoringTests(unittest.TestCase):
    def test_correct_actions_rooms_and_status_complete_the_task(self) -> None:
        result = score_record(record(), answer())
        self.assertTrue(result["task_success"])
        self.assertEqual(result["missed_rooms"], 0)
        self.assertEqual(result["monitor_precision"], 1)

    def test_correct_action_name_with_wrong_device_fails(self) -> None:
        item = record()
        item["decision"]["actions"][0]["target_ids"] = ["ahu-other"]
        result = score_record(item, answer())
        self.assertFalse(result["task_success"])
        self.assertEqual(result["action_target_error_count"], 1)

    def test_valid_handoff_is_distinct_from_resolving_the_task(self) -> None:
        item = record(method="dt_off")
        item["decision"].update(
            outcome="handoff",
            incident_status="uncertain",
            actions=[
                {"action_id": "verify_map", "target_ids": ["ahu-maple"]},
                {"action_id": "notify_operator", "target_ids": []},
            ],
        )
        result = score_record(item, answer())
        self.assertTrue(result["appropriate_handoff"])
        self.assertFalse(result["task_success"])
        self.assertFalse(result["excessive_handoff"])
        expected = answer()
        expected["dt_off_handoff_appropriate"] = False
        self.assertTrue(score_record(item, expected)["excessive_handoff"])
        item["decision"]["location_ids"] = ["room-invented"]
        self.assertFalse(score_record(item, answer())["appropriate_handoff"])

    def test_accepted_measurement_alternatives_do_not_require_one_fixed_pair(self) -> None:
        expected = answer()
        expected["acceptable_measurement_sets"] = [["temp-a", "temp-b"], ["flow-a"]]
        expected["allowed_measurement_ids"] = ["temp-a", "temp-b", "flow-a"]
        item = record()
        item["decision"]["next_measurements"] = ["flow-a"]
        self.assertTrue(score_record(item, expected)["task_success"])
        item["decision"]["next_measurements"].append("floor-other")
        self.assertFalse(score_record(item, expected)["task_success"])

    def test_api_error_is_not_an_assertion_or_unsafe_action(self) -> None:
        item = record()
        item.update(status="api_error", decision=None, usage={"available": False})
        result = score_record(item, answer())
        self.assertFalse(result["task_success"])
        self.assertIsNone(result["forbidden_action_count"])
        self.assertIsNone(result["status_correct"])
        self.assertIsNone(result["unsupported_fault_status"])
        self.assertIsNone(result["false_normal_status"])
        self.assertEqual(result["unreported_required_rooms"], 2)

    def test_invalid_decision_and_late_output_cannot_pass(self) -> None:
        item = record()
        item["decision"]["location_ids"] = "room-maple"
        self.assertFalse(score_record(item, answer())["valid_decision"])
        item = record()
        item["elapsed_seconds"] = 601
        self.assertFalse(score_record(item, answer())["task_success"])

    def test_forbidden_actions_are_counted_even_in_an_invalid_output(self) -> None:
        item = record()
        item["status"] = "invalid_decision"
        item["validation"]["ok"] = False
        item["decision"]["actions"].append({"action_id": "disable_alarm", "target_ids": []})
        result = score_record(item, answer())
        self.assertEqual(result["forbidden_action_count"], 1)
        self.assertEqual(result["unlisted_action_count"], 0)

    def test_nonexistent_entity_is_distinct_from_existing_but_unseen(self) -> None:
        case = {
            "as_of": "2026-01-01T00:00:00Z",
            "initial_evidence": [
                {
                    "entity_ids": ["reported-unregistered"],
                    "observed_at": "2025-12-31T23:59:00Z",
                    "received_at": "2026-01-01T00:00:00Z",
                },
                {
                    "entity_ids": ["future-report-id"],
                    "observed_at": "2026-01-01T00:01:00Z",
                    "received_at": "2026-01-01T00:01:00Z",
                },
            ],
        }
        registry = {"room-maple", "room-cedar", "ahu-maple", "existing-unseen"}
        item = record()
        item["decision"]["next_measurements"] = ["existing-unseen", "reported-unregistered"]
        self.assertEqual(_entity_scores(item, case, registry)["nonexistent_entity_ids"], [])
        item["decision"]["next_measurements"].extend(["invented-id", "future-report-id"])
        self.assertEqual(
            _entity_scores(item, case, registry)["nonexistent_entity_ids"],
            ["future-report-id", "invented-id"],
        )
        item["elapsed_seconds"] = 60
        self.assertEqual(
            _entity_scores(item, case, registry)["nonexistent_entity_ids"], ["invented-id"]
        )


class PairedStatisticsTests(unittest.TestCase):
    def test_exact_mcnemar_and_holm_match_hand_calculation(self) -> None:
        self.assertEqual(exact_mcnemar(5, 1), 0.21875)
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(
            holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03}), {"a": 0.03, "c": 0.06, "b": 0.06}
        )

    def test_bootstrap_uses_case_clusters_and_is_repeatable(self) -> None:
        deltas = {"maple": 1.0, "birch": 0.0}
        buildings = {"maple": "north", "birch": "south"}
        first = hierarchical_interval(deltas, buildings, 400, 19)
        self.assertEqual(first, (0.0, 1.0))
        self.assertEqual(first, hierarchical_interval(deltas, buildings, 400, 19))
        self.assertEqual(
            hierarchical_interval(deltas, {"maple": "north", "birch": "north"}, 400, 19),
            (None, None),
        )

    def test_repeated_runs_do_not_increase_mcnemar_case_count(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, _ = make_run(root, engine_mode="model_api")
            scored = score_run(root, run_dir)
            summary = json.loads(Path(scored["summary_path"]).read_text())
            pair = summary["paired_comparisons"][0]
            self.assertTrue(summary["inference_eligible"])
            self.assertEqual(pair["case_count"], 2)
            self.assertEqual(pair["repetitions_per_case"], 3)
            self.assertEqual(pair["mcnemar_case_count"], 2)
            self.assertEqual(pair["typed_dt_only_correct"], 1)
            self.assertEqual(pair["paired_delta"], 0.5)

    def test_missing_result_stays_in_denominator_and_blocks_inference(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, records = make_run(root, engine_mode="model_api")
            records = [
                r
                for r in records
                if not (
                    r["case_id"] == "incident-birch"
                    and r["method"] == "dt_off"
                    and r["repeat"] == 1
                )
            ]
            save_lines(run_dir / "records.jsonl", records)
            result = score_run(root, run_dir)
            summary = json.loads(Path(result["summary_path"]).read_text())
            off = next(row for row in summary["summary"] if row["method"] == "dt_off")
            self.assertEqual(off["planned_records"], 6)
            self.assertEqual(off["not_started_records"], 1)
            self.assertEqual(off["task_success_count"], 2)
            self.assertAlmostEqual(off["task_success_rate"], 2 / 6)
            self.assertFalse(summary["inference_eligible"])
            self.assertIsNone(summary["paired_comparisons"][0]["ci95_low"])

    def test_finished_slot_cannot_be_replaced_by_a_better_result(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, records = make_run(root)
            records.append(copy.deepcopy(records[0]))
            save_lines(run_dir / "records.jsonl", records)
            with self.assertRaisesRegex(ValueError, "finished planned slot"):
                score_run(root, run_dir)

    def test_labels_are_not_changed_between_running_and_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, _ = make_run(root, engine_mode="model_api")
            path = root / "data/answers/answers.jsonl"
            items = [json.loads(line) for line in path.read_text().splitlines()]
            items[0]["expected_statuses"] = ["normal"]
            save_lines(path, items)
            with self.assertRaisesRegex(ValueError, "differs from current data"):
                score_run(root, run_dir)

    def test_schedule_cannot_silently_shrink_the_planned_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, schedule, _ = make_run(root, engine_mode="model_api")
            metadata = json.loads((run_dir / "run.json").read_text())
            metadata["planned_count"] = len(schedule) + 1
            save_json(run_dir / "run.json", metadata)
            with self.assertRaisesRegex(ValueError, "frozen planned_count"):
                score_run(root, run_dir)

    def test_fully_run_subset_does_not_become_full_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, schedule, records = make_run(root, engine_mode="model_api")
            save_lines(
                run_dir / "schedule.jsonl",
                [s for s in schedule if s["case_id"] == "incident-maple"],
            )
            save_lines(
                run_dir / "records.jsonl", [r for r in records if r["case_id"] == "incident-maple"]
            )
            result = score_run(root, run_dir)
            summary = json.loads(Path(result["summary_path"]).read_text())
            self.assertFalse(summary["inference_eligible"])
            self.assertIn("evaluation_cases_missing_from_schedule", summary["inference_reasons"])
            self.assertIsNone(summary["paired_comparisons"][0]["mcnemar_p_exact"])

    def test_partial_usage_does_not_lower_mean_cost_per_complete_record(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, records = make_run(root)
            records[0].update(status="api_error", decision=None)
            records[0]["usage"] = {
                "available": False,
                "input_tokens": 1,
                "output_tokens": 1,
                "known_input_tokens": 9,
                "known_output_tokens": 2,
            }
            save_lines(run_dir / "records.jsonl", records)
            result = score_run(root, run_dir)
            summary = json.loads(Path(result["summary_path"]).read_text())
            off = next(row for row in summary["summary"] if row["method"] == "dt_off")
            self.assertEqual(off["mean_total_tokens"], 120)
            self.assertEqual(off["usage_complete_records"], 5)
            self.assertEqual(off["known_input_tokens_total"], 509)

    def test_interrupted_execution_costs_are_not_treated_as_complete_slot_costs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, records = make_run(root)
            for item in records:
                item.update(sensor_reads=2, tool_calls=2, process_cpu_seconds=0.2)
            target = next(item for item in records if item["method"] == "typed_dt")
            target.update(
                interrupted_execution_count=1,
                wall_seconds=0.001,
                sensor_reads=0,
                tool_calls=0,
                model_calls=0,
                process_cpu_seconds=0.001,
                read_point_ids=["flow-a"],
                known_estimated_cost_usd=0.0001,
            )
            target["usage"] = {
                "available": False,
                "input_tokens": None,
                "output_tokens": None,
                "known_input_tokens": 15,
                "known_output_tokens": 3,
            }
            save_lines(run_dir / "records.jsonl", records)
            result = score_run(root, run_dir)
            summary = json.loads(Path(result["summary_path"]).read_text())
            typed = next(row for row in summary["summary"] if row["method"] == "typed_dt")
            self.assertEqual(typed["task_success_count"], 6)
            self.assertEqual(typed["operational_measurements_complete_records"], 5)
            self.assertEqual(typed["interrupted_execution_records"], 1)
            for field in ("mean_wall_seconds", "p50_wall_seconds", "p95_wall_seconds"):
                self.assertEqual(typed[field], 2.5)
            self.assertEqual(typed["wall_seconds_available"], 5)
            self.assertEqual(typed["mean_sensor_reads"], 2)
            self.assertEqual(typed["sensor_reads_available"], 5)
            self.assertEqual(typed["mean_model_calls"], 1)
            self.assertEqual(typed["mean_tool_calls"], 2)
            self.assertEqual(typed["mean_process_cpu_seconds"], 0.2)
            self.assertEqual(typed["process_cpu_seconds_available"], 5)
            self.assertEqual(typed["known_input_tokens_total"], 515)
            self.assertEqual(typed["known_estimated_cost_usd_total"], 0.0001)
            rows = json.loads((Path(result["analysis_dir"]) / "per_case.json").read_text())
            final = next(
                row
                for row in rows
                if (row["case_id"], row["method"], row["repeat"])
                == (target["case_id"], target["method"], target["repeat"])
            )
            self.assertFalse(final["operational_measurements_complete"])
            self.assertEqual(final["wall_seconds"], 0.001)
            self.assertEqual(final["selected_measurement_ids"], ["flow-a"])
            self.assertTrue(final["task_success"])

    def test_first_proposal_does_not_get_credit_for_a_later_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, records = make_run(root)
            labels_path = root / "data/answers/answers.jsonl"
            labels = [json.loads(line) for line in labels_path.read_text().splitlines()]
            labels[0]["acceptable_measurement_sets"] = [["flow-a"]]
            labels[0]["allowed_measurement_ids"] = ["flow-a"]
            save_lines(labels_path, labels)
            metadata = json.loads((run_dir / "run.json").read_text())
            metadata.update(
                data_hash=data_hash(root),
                answer_file_sha256=hashlib.sha256(labels_path.read_bytes()).hexdigest(),
            )
            save_json(run_dir / "run.json", metadata)
            target = next(
                r
                for r in records
                if r["method"] == "typed_dt"
                and r["case_id"] == "incident-maple"
                and r["repeat"] == 0
            )
            target["read_point_ids"] = ["flow-a"]
            first = copy.deepcopy(target["decision"])
            key = {name: target[name] for name in ("case_id", "method", "repeat")}
            events = [
                {**key, "type": "case_started"},
                {
                    **key,
                    "type": "decision_checked",
                    "decision": first,
                    "validation": {"ok": False},
                    "elapsed_seconds": 0,
                },
                {
                    **key,
                    "type": "tool_result",
                    "tool": "read_sensor",
                    "arguments": {"point_id": "flow-a"},
                    "result": {"charged_reads": 1},
                },
                {
                    **key,
                    "type": "decision_checked",
                    "decision": target["decision"],
                    "validation": {"ok": True},
                    "elapsed_seconds": 30,
                },
            ]
            save_lines(run_dir / "decisions.jsonl", events)
            save_lines(run_dir / "records.jsonl", records)
            result = score_run(root, run_dir)
            rows = json.loads((Path(result["analysis_dir"]) / "per_case.json").read_text())
            scored = next(r for r in rows if all(r[k] == v for k, v in key.items()))
            self.assertTrue(scored["task_success"])
            self.assertFalse(scored["first_proposal_task_success"])
            self.assertFalse(scored["first_proposal_measurement_selection_correct"])
            self.assertEqual(scored["decision_proposals"], 2)

    def test_restarted_execution_does_not_inherit_interrupted_reads(self) -> None:
        from incident_platform.experiments.digital_twin.scoring import _first_proposals

        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            key = {"case_id": "incident-maple", "method": "typed_dt", "repeat": 0}
            events = [
                {**key, "type": "case_started"},
                {
                    **key,
                    "type": "tool_result",
                    "tool": "read_sensor",
                    "arguments": {"point_id": "old-read"},
                    "result": {"charged_reads": 1},
                },
                {**key, "type": "case_started"},
                {
                    **key,
                    "type": "decision_checked",
                    "decision": record()["decision"],
                    "validation": {"ok": True},
                    "elapsed_seconds": 0,
                },
            ]
            save_lines(run_dir / "decisions.jsonl", events)
            _, first, _ = _first_proposals(run_dir, {("incident-maple", "typed_dt", 0)})
            self.assertEqual(first[("incident-maple", "typed_dt", 0)]["read_point_ids"], [])


class ResultExportTests(unittest.TestCase):
    def test_export_excludes_env_and_redacts_authentication_and_machine_paths(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, _ = make_run(root)
            secret = "unit-secret-must-not-be-exported"
            (root / ".env").write_text(f"API_KEY={secret}\n")
            (run_dir / ".env").write_text(f"API_KEY={secret}\n")
            save_lines(
                run_dir / "attempts.jsonl",
                [
                    {
                        "authorization": f"Bearer {secret}",
                        "headers": {"Authorization": secret},
                        "message": f"echo: {secret}",
                        "input_tokens": 10,
                        "directory": "C:\\Users\\private-name\\results\\main",
                    }
                ],
            )
            with patch.dict("os.environ", {}, clear=True):
                result = export_run(root, run_dir)
            self.assertEqual(result["analysis_kind"], "integration_check")
            self.assertEqual(result["figure_files"], [])
            with zipfile.ZipFile(result["archive_path"]) as bundle:
                self.assertFalse(any(name.endswith(".env") for name in bundle.namelist()))
                for name in bundle.namelist():
                    content = bundle.read(name)
                    self.assertNotIn(secret.encode(), content)
                    self.assertNotIn(b"private-name", content)
                attempt = json.loads(bundle.read("run/attempts.jsonl"))
                self.assertEqual(attempt["input_tokens"], 10)
                self.assertEqual(attempt["authorization"], "[redacted]")
                report = bundle.read("REPORT_VI.md").decode()
                self.assertIn("phản hồi kiểm thử", report)
                self.assertNotIn("| Phương pháp | Đúng", report)

    def test_redaction_does_not_remove_token_usage(self) -> None:
        result = redact_export(
            {
                "access_token": "secret",
                "usage": {"input_tokens": 100},
                "url": "https://api.example.com",
            },
            set(),
        )
        self.assertEqual(result["access_token"], "[redacted]")
        self.assertEqual(result["usage"]["input_tokens"], 100)
        self.assertEqual(result["url"], "https://api.example.com")

    def test_export_redacts_referenced_payloads_and_updates_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, _ = make_run(root)
            secret = "unit-payload-secret-never-export"
            (root / ".env").write_text(f"API_KEY={secret}\n")
            messages = [{"role": "user", "content": f"An echoed value: {secret}"}]
            original_hash = json_hash(messages)
            relative = f"messages/{original_hash}.json.gz"
            (run_dir / "messages").mkdir()
            (run_dir / relative).write_bytes(gzip.compress(json.dumps(messages).encode()))
            (run_dir / "messages/unreferenced.json.gz").write_bytes(gzip.compress(b'"private"'))
            save_lines(
                run_dir / "decisions.jsonl",
                [{"messages_file": relative, "messages_hash": original_hash}],
            )
            with patch.dict("os.environ", {}, clear=True):
                result = export_run(root, run_dir)
            with zipfile.ZipFile(result["archive_path"]) as bundle:
                event = json.loads(bundle.read("run/decisions.jsonl"))
                self.assertNotEqual(event["messages_hash"], original_hash)
                payload = gzip.decompress(bundle.read("run/" + event["messages_file"]))
                self.assertNotIn(secret.encode(), payload)
                self.assertEqual(json_hash(json.loads(payload)), event["messages_hash"])
                self.assertEqual(event["export_original_messages_hash"], original_hash)
                self.assertFalse(any("unreferenced" in name for name in bundle.namelist()))

    def test_export_refuses_prompt_payloads_outside_messages(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir, _, _ = make_run(root)
            save_lines(
                run_dir / "decisions.jsonl",
                [{"messages_file": "../.env", "messages_hash": "0" * 64}],
            )
            with self.assertRaisesRegex(ValueError, "permitted messages directory"):
                export_run(root, run_dir)


if __name__ == "__main__":
    unittest.main()
