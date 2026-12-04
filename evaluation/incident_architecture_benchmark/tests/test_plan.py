"""Check matched cases, approved source bytes and cutoff isolation before provider access."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from architecture_study import runner
from architecture_study.budget import (
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    PICO_USD,
    STUDY_COST_LIMIT,
)
from architecture_study.inputs import STAGE_COUNT, Data
from architecture_study.json_io import encoded, object_map
from architecture_study.plan import (
    DEVELOPMENT_CASES,
    HOLDOUT_CASES,
    WORKER_COUNT,
    Split,
    verify_plan,
)
from architecture_study.provider import MODEL, STANDARD_SERVICE_TIER
from architecture_study.workflow import (
    REASONING_EFFORT,
    Arm,
    build_request,
    initial_memory,
)

PACKAGE = Path(runner.__file__).resolve().parent
EXAMPLE = PACKAGE.parent / "test_data/equipment_status.json"


class CheckedPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "study"
        self.root.mkdir()
        self.files: dict[str, str] = {}
        self.rows: list[Data] = []
        self.example: Data = object_map(json.loads(EXAMPLE.read_bytes()))
        for path in PACKAGE.glob("*.py"):
            self.save_source(f"architecture_study/{path.name}", path.read_bytes())
        for index in range(DEVELOPMENT_CASES + HOLDOUT_CASES):
            split = Split.DEVELOPMENT if index < DEVELOPMENT_CASES else Split.HOLDOUT
            case = f"pump-status-{index}"
            name = f"sources/{case}.json"
            self.save_source(name, encoded({**self.example, "input_id": case}))
            for repetition in (1,) if split == Split.DEVELOPMENT else (1, 2):
                for arm in Arm:
                    self.rows.append(
                        {
                            "episode_id": f"{case}-{repetition}-{arm}",
                            "arm": arm,
                            "base_id": "pump",
                            "case_id": case,
                            "case_key": f"{case}:{repetition}",
                            "repetition_index": repetition,
                            "split": split,
                            "input_id": case,
                            "input_file": name,
                        }
                    )
        self.plan: Data = {
            "calls_per_episode": STAGE_COUNT,
            "model": MODEL,
            "service_tier": STANDARD_SERVICE_TIER,
            "reasoning_effort": REASONING_EFFORT,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "hard_cap_usd": STUDY_COST_LIMIT // PICO_USD,
            "concurrent_workers": WORKER_COUNT,
            "prior_exposure_pico_usd": 0,
            "file_hashes": self.files,
            "episodes": self.rows,
        }

    def save_source(self, name: str, data: bytes) -> None:
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        self.files[name] = hashlib.sha256(data).hexdigest()

    def write_plan(self) -> str:
        data = encoded(self.plan)
        (self.root / "plan.json").write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def assert_rejected_before_provider(self, message: str) -> None:
        with (
            patch.object(runner, "Provider") as provider,
            patch.object(runner, "credentials") as credentials,
        ):
            with self.assertRaisesRegex(ValueError, message):
                runner.run(self.root, 1, None, self.write_plan())
            credentials.assert_not_called()
            provider.assert_not_called()

    def test_unlisted_source_is_rejected_before_provider(self) -> None:
        del self.files[str(self.rows[0]["input_file"])]
        self.assert_rejected_before_provider("approved checksum")

    def test_symlink_leaving_study_is_rejected_before_provider(self) -> None:
        selected = self.root / str(self.rows[0]["input_file"])
        outside = self.root.parent / "unapproved.json"
        selected.rename(outside)
        selected.symlink_to(outside)
        self.assert_rejected_before_provider("outside the study folder")

    def test_workflow_duplicate_cannot_replace_its_partner(self) -> None:
        self.rows[1]["arm"] = self.rows[0]["arm"]
        self.assert_rejected_before_provider("one episode per workflow")

    def test_partners_cannot_receive_different_approved_sources(self) -> None:
        self.rows[1]["input_file"] = self.rows[3]["input_file"]
        self.assert_rejected_before_provider("differ in case")

    def test_distinct_cases_cannot_reuse_one_source_input_id(self) -> None:
        for partner in self.rows[3:6]:
            partner["input_id"] = self.rows[0]["input_id"]
            partner["input_file"] = self.rows[0]["input_file"]
        self.assert_rejected_before_provider(
            "Distinct cases must have distinct source input IDs"
        )

    def test_split_repetition_cannot_be_dropped_or_duplicated(self) -> None:
        for row in self.rows[-3:]:
            row["repetition_index"] = 1
        self.assert_rejected_before_provider("more than one matched key")

    def test_source_identity_and_wire_fields_are_checked_before_provider(self) -> None:
        name = str(self.rows[0]["input_file"])
        self.save_source(name, encoded(self.example))
        self.assert_rejected_before_provider("Source input ID differs")
        for field in ("expected_answer", "review_notes"):
            with self.subTest(field=field):
                self.save_source(
                    name,
                    encoded(
                        {
                            **self.example,
                            "input_id": self.rows[0]["input_id"],
                            field: "hidden",
                        }
                    ),
                )
                self.assert_rejected_before_provider("permitted provider input")

    def test_declared_model_must_match_dispatched_settings(self) -> None:
        self.plan["max_output_tokens"] = MAX_OUTPUT_TOKENS - 1
        self.assert_rejected_before_provider("Plan settings differ")

    def test_nonzero_prior_requires_checked_file_matching_the_exposure(self) -> None:
        self.plan["prior_exposure_pico_usd"] = 1
        self.assert_rejected_before_provider("checksummed prior record")
        self.plan["prior_record_file"] = "prior.json"
        self.assert_rejected_before_provider("approved checksum")
        self.save_source("prior.json", encoded({"total_exposure_pico_usd": 2}))
        self.assert_rejected_before_provider("Prior exposure differs")
        self.save_source("prior.json", encoded({"total_exposure_pico_usd": 1}))
        checked = verify_plan(self.root, self.write_plan())
        self.assertEqual(checked.prior_record, {"total_exposure_pico_usd": 1})

    def test_zero_prior_start_dispatches_checked_source_even_after_file_change(
        self,
    ) -> None:
        selected = self.root / str(self.rows[0]["input_file"])
        source = object_map(json.loads(selected.read_bytes()))
        expected = build_request(source, Arm.B1, 1, initial_memory(Arm.B1))
        plan_hash = self.write_plan()
        checked = verify_plan(self.root, plan_hash)
        self.assertIsNone(checked.prior_record)

        class CheckedDispatch(Exception):
            pass

        def change_source(path: Path | None) -> str:
            selected.write_bytes(
                encoded({**source, "task": "Changed after plan check"})
            )
            return "offline-test"

        with (
            patch.object(runner, "credentials", side_effect=change_source),
            patch.object(runner, "Provider") as provider,
        ):
            provider.return_value.generate.side_effect = CheckedDispatch
            with self.assertRaises(CheckedDispatch):
                runner.run(self.root, 1, None, plan_hash)
            provider.return_value.generate.assert_called_once_with(
                f"{self.rows[0]['episode_id']}-stage-1", expected
            )
        self.assert_rejected_before_provider("Plan file changed")
