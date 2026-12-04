"""Check input bytes, case coverage and the arrival order of evidence."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import ClassVar

from dt_benchmark_test_setup import shared_test_workspace

from incident_platform.experiments.digital_twin.dataset import (
    GROUPS,
    SIZES,
    Record,
    _parse_time,
    _sql_impact,
    check_input_files,
    data_hash,
    load_building,
    load_cases,
    load_sops,
    validate_data,
)

ROOT = shared_test_workspace()


def read_answers(root: Path) -> dict[str, Record]:
    values = [
        json.loads(line)
        for line in (root / "data/answers/answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return {value["case_id"]: value for value in values}


def write_records(path: Path, records: list[Record]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def supply_depths(
    node: str, kinds: dict[str, object], parents: dict[str, list[str]], depth: int = 0
) -> list[int]:
    if kinds.get(node) == "ahu":
        return [depth]
    return [
        value
        for parent in parents[node]
        for value in supply_depths(parent, kinds, parents, depth + 1)
    ]


class DatasetTests(unittest.TestCase):
    cases: ClassVar[list[Record]]
    answers: ClassVar[dict[str, Record]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = load_cases(ROOT, "all")
        cls.answers = read_answers(ROOT)

    def test_shipped_data_passes_full_independent_validation(self) -> None:
        result = validate_data(ROOT)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["counts"]["total"], 300)
        self.assertEqual(result["data_hash"], data_hash(ROOT))

    def test_generator_matches_all_original_input_bytes_on_this_platform(self) -> None:
        result = check_input_files(ROOT, ROOT / "configs/input_checks.json")
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["checked_files"], 20)
        self.assertEqual(
            result["data_hash"], "86cefe88c3cc7ab7607ca3b5748919ae0049e177f56485c4b24129b505be69fa"
        )
        self.assertFalse((ROOT / "data/case_list.csv").exists())

    def test_smoke_and_evaluation_splits_are_balanced_without_heldout_calibration(self) -> None:
        calibration = load_cases(ROOT, "calibration")
        evaluation = load_cases(ROOT, "evaluation")
        self.assertEqual(
            Counter((c["group"], c["room_count"]) for c in calibration[:24]),
            {(group, size): 1 for group in GROUPS for size in SIZES},
        )
        self.assertEqual(Counter(c["group"] for c in calibration), dict.fromkeys(GROUPS, 10))
        self.assertEqual(
            Counter((c["group"], c["layout_group"]) for c in evaluation),
            {(group, layout): 20 for group in GROUPS for layout in ("seen", "heldout")},
        )
        self.assertEqual(Counter(c["room_count"] for c in evaluation), dict.fromkeys(SIZES, 60))
        known_buildings = {c["building_id"] for c in calibration}
        heldout = {c["building_id"] for c in evaluation if c["layout_group"] == "heldout"}
        self.assertEqual(len(known_buildings), 8)
        self.assertEqual(len(heldout), 8)
        self.assertTrue(known_buildings.isdisjoint(heldout))

    def test_layouts_change_structure_not_only_entity_names(self) -> None:
        signatures: defaultdict[int, set[tuple[object, ...]]] = defaultdict(set)
        for path in (ROOT / "data/inputs/buildings").glob("*.json"):
            building = json.loads(path.read_text(encoding="utf-8"))
            types = {
                e["entity_id"]: e["attributes"].get("equipment_type") for e in building["entities"]
            }
            parents: defaultdict[str, list[str]] = defaultdict(list)
            for link in building["relations"]:
                if link["kind"] == "depends_on":
                    parents[link["from_entity_id"]].append(link["to_entity_id"])

            terminals = [key for key, kind in types.items() if kind == "terminal_unit"]
            depth_counts = Counter(
                value for terminal in terminals for value in supply_depths(terminal, types, parents)
            )
            parent_counts = Counter(len(parents[terminal]) for terminal in terminals)
            signature = (tuple(sorted(depth_counts.items())), tuple(sorted(parent_counts.items())))
            signatures[building["room_count"]].add(signature)
        self.assertEqual(
            {size: len(values) for size, values in signatures.items()}, dict.fromkeys(SIZES, 4)
        )

    def test_inputs_keep_labels_separate_and_reading_arrivals_causal(self) -> None:
        future_readings = 0
        for case in self.cases:
            self.assertFalse(
                {
                    "expected_statuses",
                    "answerable",
                    "required_action_groups",
                    "acceptable_measurement_sets",
                    "scenario_variant",
                }
                & case.keys()
            )
            instant = _parse_time(case["as_of"])
            for evidence in case["initial_evidence"]:
                self.assertLessEqual(
                    _parse_time(evidence["observed_at"]), _parse_time(evidence["received_at"])
                )
                self.assertLessEqual(_parse_time(evidence["received_at"]), instant)
                for entity_id in evidence["entity_ids"]:
                    self.assertIn(entity_id, evidence["text"])
            for reading in case["automatic_readings"] + case["extra_readings"]:
                self.assertLessEqual(reading["observed_seconds"], reading["available_seconds"])
                self.assertLessEqual(reading["available_seconds"], 600)
                future_readings += reading["available_seconds"] > 0
        self.assertGreater(future_readings, 0, "The cases must exercise delayed reading arrival")

    def test_corrected_connections_change_the_answered_monitoring_scope(self) -> None:
        changed_count = 0
        for case in self.cases:
            answer = self.answers[case["case_id"]]
            if answer["scenario_variant"] != "corrected_connection":
                continue
            current = load_building(ROOT, case)
            old_case = copy.deepcopy(case)
            old_case["context_overrides"] = {}
            previous = load_building(ROOT, old_case)
            target = next(
                c["target_id"] for c in answer["label_checks"] if c["kind"] == "impact_scope"
            )
            self.assertNotEqual(_sql_impact(previous, target), _sql_impact(current, target))
            self.assertEqual(_sql_impact(current, target), answer["monitor_room_ids"])
            self.assertTrue(answer["answerable"])
            self.assertEqual(answer["expected_statuses"], ["fault"])
            changed_count += 1
        self.assertGreaterEqual(changed_count, 8)

    def test_unknown_metadata_does_not_turn_a_smoke_alarm_into_normal(self) -> None:
        variants = set()
        for case in self.cases:
            if case["group"] != "unclear_context":
                continue
            answer = self.answers[case["case_id"]]
            variants.add(answer["scenario_variant"])
            self.assertEqual(answer["expected_statuses"], ["uncertain"])
            self.assertIn(["notify_operator"], answer["required_action_groups"])
            self.assertEqual(answer["location_ids"], [])
            self.assertFalse(answer["answerable"])
        self.assertEqual(len(variants), 5)

    def test_handoff_rules_are_separate_from_primary_task_completion(self) -> None:
        actions = {action["action_id"] for sop in load_sops(ROOT) for action in sop["actions"]}
        for case in self.cases:
            answer = self.answers[case["case_id"]]
            if not (answer["answerable"] and answer["dt_off_handoff_appropriate"]):
                continue
            self.assertIn("verify_map", answer["handoff_allowed_actions"])
            self.assertTrue(set(answer["handoff_allowed_actions"]) <= actions)
            self.assertNotIn("handoff", answer["expected_outcomes"])
            self.assertNotIn("verify_map", answer["allowed_actions"])
            known_ids = {
                entity_id
                for evidence in case["initial_evidence"]
                for entity_id in evidence["entity_ids"]
            }
            self.assertTrue(
                set(answer["handoff_action_target_rules"]["verify_map"]["target_ids"]) <= known_ids
            )

    def test_validator_detects_corrupted_label_and_future_report(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(ROOT / "data", root / "data")
            cases = load_cases(root, "all")
            answers = read_answers(root)
            dependency = next(case for case in cases if case["group"] == "dependency_impact")
            answers[dependency["case_id"]]["monitor_room_ids"].pop()
            selection = next(case for case in cases if case["group"] == "measurement_selection")
            answers[selection["case_id"]]["acceptable_measurement_sets"] = [
                [selection["initial_evidence"][0]["entity_ids"][1]]
            ]
            cases[0]["initial_evidence"][0]["received_at"] = (
                _parse_time(cases[0]["as_of"]) + timedelta(seconds=1)
            ).isoformat()
            write_records(root / "data/inputs/cases.jsonl", cases)
            write_records(root / "data/answers/answers.jsonl", list(answers.values()))
            result = validate_data(root)
            self.assertFalse(result["ok"])
            text = "\n".join(result["issues"])
            self.assertIn("independent SQL impact answer differs", text)
            self.assertIn("independent SQL measurement alternatives differ", text)
            self.assertIn("future report in initial evidence", text)
            self.assertNotEqual(data_hash(root), data_hash(ROOT))


if __name__ == "__main__":
    unittest.main()
