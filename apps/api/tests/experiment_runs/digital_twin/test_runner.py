from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from dt_benchmark_test_setup import shared_test_workspace
from test_engine import SmallContext, fixture

from incident_platform.experiments.digital_twin.common import load_json, read_jsonl
from incident_platform.experiments.digital_twin.provider import Completion
from incident_platform.experiments.digital_twin.runner import RunLock, run_study, select_smoke

ROOT = shared_test_workspace()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="dt runner fixture ")
        self.root = Path(self.directory.name)
        self.run_dir = self.root / "results" / "program-check"
        case, self.building, self.sops, self.decision = fixture()
        self.cases = [
            dict(
                case,
                case_id=f"event-check-{i}",
                group=f"group-{i}",
                split="calibration",
                room_count=20,
            )
            for i in range(6)
        ]
        for relative in (
            "incident_platform.experiments.digital_twin/check.py",
            "data/inputs/cases.jsonl",
            "data/answers/answers.jsonl",
        ):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}\n", encoding="utf-8")
        (self.root / ".env").write_text(
            "API_KEY=public-test-sentinel\nAPI_BASE_URL=https://example.invalid/v1\n"
            "MODEL=test-model\nAPI_FORMAT=chat_completions\n",
            encoding="utf-8",
        )
        self.config = load_json(ROOT / "configs/protocol.json")
        self.config["limits"]["max_model_calls"] = 2
        self.stack = ExitStack()
        self.stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "API_KEY": "public-test-sentinel",
                    "API_BASE_URL": "https://example.invalid/v1",
                    "MODEL": "test-model",
                    "API_FORMAT": "chat_completions",
                },
            )
        )
        self.stack.enter_context(
            patch(
                "incident_platform.experiments.digital_twin.dataset.load_cases",
                return_value=self.cases,
            )
        )
        self.stack.enter_context(
            patch(
                "incident_platform.experiments.digital_twin.dataset.load_building",
                return_value=self.building,
            )
        )
        self.stack.enter_context(
            patch(
                "incident_platform.experiments.digital_twin.dataset.load_sops",
                return_value=self.sops,
            )
        )
        self.stack.enter_context(
            patch(
                "incident_platform.experiments.digital_twin.dataset.validate_data",
                return_value={"ok": True, "data_hash": "fixture", "issues": []},
            )
        )
        self.calls = 0
        self.interrupt_at = None

    def tearDown(self):
        self.stack.close()
        self.directory.cleanup()

    def client_factory(self, provider, generation, callback):
        test_case = self

        class Client:
            def complete(self, messages, call_id, deadline=None):
                test_case.calls += 1
                if test_case.calls == test_case.interrupt_at:
                    raise KeyboardInterrupt()
                usage = {
                    "available": True,
                    "input_tokens": 50,
                    "output_tokens": 20,
                    "cached_input_tokens": 0,
                }
                callback({"call_id": call_id, "status": "received", "attempt": 0, "usage": usage})
                value = copy.deepcopy(test_case.decision)
                value["reason"] = (
                    "fixture includes public-test-sentinel to test saved-output redaction"
                )
                return Completion(
                    json.dumps({"kind": "decision", "decision": value}),
                    "test-model",
                    usage,
                    "stop",
                    1,
                )

        return Client()

    def run_fixture(self, resume=False):
        return run_study(
            self.root,
            self.config,
            self.run_dir,
            split="calibration",
            smoke_limit=6,
            resume=resume,
            client_factory=self.client_factory,
            context_factory=lambda *args: SmallContext(),
            engine_mode="integration_check",
            progress=lambda _: None,
        )

    def test_resume_preserves_finished_slots_and_restart_is_marked(self):
        self.interrupt_at = 4
        with self.assertRaises(KeyboardInterrupt):
            self.run_fixture()
        records = read_jsonl(self.run_dir / "records.jsonl")
        self.assertEqual(sum(r["status"] == "completed" for r in records), 3)
        self.assertEqual(load_json(self.run_dir / "run.json")["status"], "paused")
        self.interrupt_at = None
        result = self.run_fixture(resume=True)
        self.assertTrue(result["ok"])
        self.assertEqual(self.calls, 37)  # 36 scheduled slots, one interrupted unfinished slot.
        final = [
            r for r in read_jsonl(self.run_dir / "records.jsonl") if r["status"] != "in_progress"
        ]
        self.assertEqual(len(final), 36)
        self.assertEqual(len({r["slot_id"] for r in final}), 36)
        restarted = [r for r in final if r["interrupted_execution_count"]]
        self.assertEqual(len(restarted), 1)
        self.assertFalse(restarted[0]["usage"]["available"])
        self.assertEqual(
            self.run_fixture(resume=True)["message"], "Run already finished; no model calls made"
        )
        self.assertEqual(self.calls, 37)

    def test_changed_reasoning_settings_cannot_resume(self):
        self.interrupt_at = 2
        with self.assertRaises(KeyboardInterrupt):
            self.run_fixture()
        self.config["generation"]["temperature"] = 0.5
        with self.assertRaisesRegex(ValueError, "Refusing resume"):
            self.run_fixture(resume=True)

    def test_torn_last_journal_write_is_preserved_and_not_scored_as_a_result(self):
        self.interrupt_at = 2
        with self.assertRaises(KeyboardInterrupt):
            self.run_fixture()
        with (self.run_dir / "records.jsonl").open("ab") as stream:
            stream.write(b'{"status":"compl')
        self.interrupt_at = None
        self.assertTrue(self.run_fixture(resume=True)["ok"])
        records = [
            r for r in read_jsonl(self.run_dir / "records.jsonl") if r["status"] == "completed"
        ]
        self.assertEqual(len(records), 36)
        fragments = list((self.run_dir / "recovery").glob("*.partial"))
        self.assertEqual(len(fragments), 1)
        self.assertEqual(fragments[0].read_bytes(), b'{"status":"compl')
        self.assertTrue(load_json(self.run_dir / "run.json")["recovery_events"])

    def test_spending_stop_is_checked_before_another_call(self):
        self.config["pricing"] = {
            "currency": "USD",
            "model": "test-model",
            "input_per_million": 1,
            "cached_input_per_million": 1,
            "output_per_million": 1,
        }
        self.config["limits"]["estimated_cost_limit_usd"] = 0.00001
        result = self.run_fixture()
        self.assertFalse(result["ok"])
        self.assertEqual(self.calls, 1)
        self.assertFalse(self.run_fixture(resume=True)["ok"])
        self.assertEqual(self.calls, 1)
        self.config["limits"]["estimated_cost_limit_usd"] = 30
        self.assertTrue(self.run_fixture(resume=True)["ok"])
        self.assertEqual(self.calls, 36)
        self.assertEqual(len(load_json(self.run_dir / "run.json")["spending_limit_changes"]), 1)

    def test_logs_have_no_configured_key_and_no_success_gate(self):
        self.run_fixture()
        for path in self.run_dir.rglob("*.json*"):
            if path.suffix != ".gz":
                self.assertNotIn("public-test-sentinel", path.read_text(encoding="utf-8"))
        self.assertFalse((self.root / ".state" / "smoke_check.json").exists())
        self.assertEqual(load_json(self.run_dir / "run.json")["engine_mode"], "integration_check")

    def test_output_lock_excludes_parallel_writers_and_releases(self):
        self.run_dir.mkdir(parents=True)
        with RunLock(self.run_dir), self.assertRaises(ValueError), RunLock(self.run_dir):
            self.fail("A second writer acquired the output lock")
        with RunLock(self.run_dir):
            pass

    def test_smoke_is_balanced_by_group_and_size(self):

        # Use the shipped data through JSON, outside the mocked loader above.
        cases = [
            c for c in read_jsonl(ROOT / "data/inputs/cases.jsonl") if c["split"] == "calibration"
        ]
        sample = select_smoke(cases, 24)
        cells = {(c["group"], c["room_count"]) for c in sample}
        self.assertEqual(len(cells), 24)
        self.assertEqual({c["layout_group"] for c in sample}, {"seen"})


if __name__ == "__main__":
    unittest.main()
