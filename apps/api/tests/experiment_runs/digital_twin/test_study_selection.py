"""Check complete case coverage and the supplied two-part execution order."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

from dt_benchmark_test_setup import create_test_workspace, shared_test_workspace

from incident_platform.experiments.digital_twin.common import JsonObject
from incident_platform.experiments.digital_twin.dataset import load_cases
from incident_platform.experiments.digital_twin.settings import load_config
from incident_platform.experiments.digital_twin.study_selection import (
    build_study_schedule,
    selected_cases,
)

ROOT = shared_test_workspace()


def schedule_hash(rows: list[JsonObject]) -> str:
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class StudySelectionTests(unittest.TestCase):
    config: ClassVar[JsonObject]
    cases: ClassVar[list[JsonObject]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(ROOT / "configs/protocol.json")
        cls.cases = load_cases(ROOT, "evaluation")

    def test_all_cases_use_the_original_two_schedules(self) -> None:
        cases, manifest = selected_cases(ROOT, self.config, self.cases)
        schedule = build_study_schedule(cases, self.config, manifest)
        self.assertEqual(self.config["selection"]["set"], "all")
        self.assertEqual(len(cases), 240)
        self.assertEqual(len(schedule), 1440)
        self.assertEqual(len({row["slot_id"] for row in schedule}), 1440)
        self.assertEqual(
            schedule_hash(schedule[:288]),
            "d2e5d872f11795dc05bc05e7ce0666b0ff8def0e7d2a44f59bef5cfcb061cd00",
        )
        self.assertEqual(
            schedule_hash(schedule[288:]),
            "c2989dd15d5fee1e6ee0786cd651f5733ab11803522b9cf0e76490c34fe41252",
        )
        for start in range(0, len(schedule), 6):
            block = schedule[start : start + 6]
            self.assertEqual(len({row["case_id"] for row in block}), 1)
            self.assertEqual({row["method"] for row in block}, set(self.config["methods"]))
        self.assertTrue(
            {row["case_id"] for row in schedule[:288]}.isdisjoint(
                {row["case_id"] for row in schedule[288:]}
            )
        )

    def test_each_part_can_be_opened_with_the_same_complete_case_input(self) -> None:
        for set_name, count in (("primary", 48), ("supplemental", 192)):
            with self.subTest(set_name=set_name):
                config = copy.deepcopy(self.config)
                config["selection"]["set"] = set_name
                cases, manifest = selected_cases(ROOT, config, self.cases)
                schedule = build_study_schedule(cases, config, manifest)
                self.assertEqual(len(cases), count)
                self.assertEqual(len(schedule), count * 6)

    def test_changed_selection_checksum_is_rejected(self) -> None:
        config = copy.deepcopy(self.config)
        config["selection"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Selection file changed"):
            selected_cases(ROOT, config, self.cases)

    def test_changed_metadata_is_rejected_without_reading_any_model_outcome(self) -> None:
        cases = copy.deepcopy(self.cases)
        cases[0]["room_count"] += 1
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            selected_cases(ROOT, self.config, cases)

    def test_changed_seed_or_method_order_is_rejected(self) -> None:
        for change in ("seed", "method_order"):
            with self.subTest(change=change):
                config = copy.deepcopy(self.config)
                if change == "seed":
                    config["order_seed"] += 1
                else:
                    config["methods"].reverse()
                with self.assertRaisesRegex(ValueError, "execution seed changed"):
                    selected_cases(ROOT, config, self.cases)

    def test_missing_generation_record_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            create_test_workspace(root)
            (root / "data/generation.json").unlink()
            with self.assertRaisesRegex(ValueError, "Input files differ"):
                selected_cases(root, self.config, self.cases)

    def test_duplicate_or_missing_case_cannot_change_the_comparison_population(self) -> None:
        for cases in (self.cases[:-1], self.cases + self.cases[:1]):
            with (
                self.subTest(case_count=len(cases)),
                self.assertRaisesRegex(ValueError, "complete evaluation input"),
            ):
                selected_cases(ROOT, self.config, cases)

    def test_selection_cannot_reference_an_outside_file(self) -> None:
        config = copy.deepcopy(self.config)
        config["selection"]["path"] = "../selection.json"
        with self.assertRaisesRegex(ValueError, "outside the workspace"):
            selected_cases(ROOT, config, self.cases)


if __name__ == "__main__":
    unittest.main()
