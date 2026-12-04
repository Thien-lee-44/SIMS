"""Check the paid-run gate and the offline plan entry point."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SIMS_B123_NATIVE_SOURCE_ROOT", str(ROOT / "source/native"))
sys.path[:0] = [str(ROOT), str(ROOT / "harness/sims-b123-benchmark")]

from b123.common import digest, write_json
from b123.provider import SpendBook, SpendingStopped
from run_study import check_paid_calls, check_run_folder
from study_inputs import check_inputs


class StudyTests(unittest.TestCase):
    def test_preflight_reads_all_cells_without_credentials(self) -> None:
        environment = {key: value for key, value in os.environ.items() if key != "API_TOKEN"}
        stdout = subprocess.check_output([sys.executable, str(ROOT / "benchmark.py"), "preflight"],
                                         env=environment, text=True)
        report = json.loads(stdout)
        self.assertEqual(report["external_calls"], 0)
        self.assertEqual(report["episodes"], 360)
        self.assertEqual(set(report["episodes_by_split"].values()), {24, 96})
        self.assertEqual(report["native_source_files"], 548)

    def test_run_refuses_a_saved_study_folder(self) -> None:
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "settings.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Choose a new run folder"):
                check_run_folder(directory, 10)

    def test_ledger_rejects_unsettled_and_duplicate_calls(self) -> None:
        _, settings = check_inputs(ROOT)
        request = {"max_output_tokens": 100}
        request_hash = digest(request)
        call_id = "run-equipment:call_001"
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            book = SpendBook(directory / "spending.json", settings, 1)
            book.reserve(call_id, request_hash, 100, 100)
            with self.assertRaises(SpendingStopped):
                book.reserve(call_id, request_hash, 100, 100)
            with self.assertRaisesRegex(ValueError, "Saved requests and charges differ"):
                check_paid_calls(directory, book)
            path = directory / "runs/run-equipment/http/call_001.json"
            response = {"id": "response-equipment", "status": "completed",
                        "usage": {"input_tokens": 100, "output_tokens": 50}}
            document = {"http_status": 200, "finished_at": "2026-12-03T00:00:00Z",
                        "request": request, "payload_hash": request_hash, "response": response}
            write_json(path, document)
            with self.assertRaisesRegex(ValueError, "lacks a matching completed receipt"):
                check_paid_calls(directory, book)
            book.received(call_id, response)
            check_paid_calls(directory, book)
            document["request"]["max_output_tokens"] = 101
            write_json(path, document)
            with self.assertRaisesRegex(ValueError, "lacks a matching completed receipt"):
                check_paid_calls(directory, book)

    def test_budget_rejects_a_charge_before_saving_it(self) -> None:
        _, settings = check_inputs(ROOT)
        with TemporaryDirectory() as temporary:
            book = SpendBook(Path(temporary) / "spending.json", settings, 0.000001)
            with self.assertRaisesRegex(SpendingStopped, "exceed"):
                book.reserve("run-equipment:call_001", digest({}), 100, 100)
            self.assertEqual(book.calls, {})
            self.assertFalse(book.path.exists())


if __name__ == "__main__":
    unittest.main()
