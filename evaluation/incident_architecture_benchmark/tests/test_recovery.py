"""Check settled recovery and stop conditions without network access."""

from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from architecture_study import runner
from architecture_study.budget import BudgetError, Ledger
from architecture_study.inputs import Data
from architecture_study.json_io import (
    digest,
    integer_value,
    object_list,
    object_map,
    read,
    write_new,
)
from architecture_study.plan import CheckedPlan, Episode, Split
from architecture_study.provider import MODEL, Provider, ProviderError
from architecture_study.workflow import Arm, build_request, initial_memory

ROOT = Path(__file__).resolve().parents[1]
EPISODE_ID = "episode-recovery-test"
CASE: Data = {
    "input_id": "input-recovery-test",
    "cutoff_ms": 180000,
    "task": "Review the running state reported for the selected equipment.",
    "scope": ["entity-001"],
    "context": {"entities": [], "relations": []},
    "procedure": ["Record the original reported equipment state."],
    "events": [],
}
EPISODE = Episode(
    episode_id=EPISODE_ID,
    input_file="test-input.json",
    input_id="input-recovery-test",
    arm=Arm.B1,
    split=Split.DEVELOPMENT,
    case_id="equipment-status",
    base_id="equipment",
    case_key="equipment-status:1",
    repetition_index=1,
)


class RecordedProvider:
    """Count HTTP attempts and serve only fixed local test responses."""

    def __init__(
        self,
        *,
        model: str = MODEL,
        status: str = "completed",
        error: Data | None = None,
    ) -> None:
        self.requests: Counter[str] = Counter()
        self.model = model
        self.status = status
        self.error = error

    def respond(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/input_tokens"):
            self.requests["count"] += 1
            return httpx.Response(200, json={"input_tokens": 20})
        self.requests["generation"] += 1
        wire = json.loads(request.content)
        name = wire.get("text", {}).get("format", {}).get("name")
        text = (
            "{}"
            if name == "incident_report"
            else '{"note":"The supplied log reports that the equipment is running."}'
        )
        return httpx.Response(
            200,
            json={
                "id": f"response-recovery-{self.requests['generation']}",
                "model": self.model,
                "service_tier": "default",
                "status": self.status,
                "error": self.error,
                "usage": {"input_tokens": 20, "output_tokens": 8},
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": text}],
                    }
                ],
            },
        )

    def provider(self, key: str, ledger: Ledger, records: Path) -> Provider:
        return Provider(
            key, ledger, records, transport=httpx.MockTransport(self.respond)
        )


class RecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.records = self.work / "records"
        self.records.mkdir()
        self.http = self.records / "http"
        write_new(self.work / "test-input.json", CASE)
        previous = self.work / "previous.sqlite"
        previous_book = Ledger(previous)
        previous_book.connection.close()
        self.prior = {
            "total_exposure_pico_usd": 0,
            "worker_pid": 999999999,
            "worker_start_ticks": "0",
            "ledger": str(previous),
            "ledger_sha256": hashlib.sha256(previous.read_bytes()).hexdigest(),
        }
        write_new(self.work / "audit/prior-exposure.json", self.prior)
        source_hashes = {
            f"architecture_study/{path.name}": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in (ROOT / "architecture_study").glob("*.py")
        }
        digest_plan = write_new(
            self.work / "plan.json", {"episodes": [EPISODE.model_dump(mode="json")]}
        )
        self.plan = CheckedPlan(
            episodes=(EPISODE,),
            file_hashes=source_hashes,
            source_bytes={
                EPISODE.input_file: (self.work / EPISODE.input_file).read_bytes()
            },
            prior_exposure_pico_usd=0,
            prior_record=self.prior,
            sha256=digest_plan,
        )
        self.call_id = f"{EPISODE_ID}-stage-1"
        self.stage_one = build_request(CASE, Arm.B1, 1, initial_memory(Arm.B1))
        self.response_file = self.http / f"{self.call_id}.response.json"

    def ledger(self) -> Ledger:
        ledger = Ledger(self.records / "spending.sqlite", prior_record=self.prior)
        self.addCleanup(ledger.connection.close)
        return ledger

    def run_episode(self, remote: RecordedProvider) -> None:
        with (
            patch.object(runner, "verify_plan", return_value=self.plan),
            patch.object(runner, "credentials", return_value="offline-only"),
            patch.object(runner, "Provider", side_effect=remote.provider),
        ):
            runner.run(
                self.work,
                stop_after=1,
                credential_path=None,
                expected_plan_sha256=hashlib.sha256(
                    (self.work / "plan.json").read_bytes()
                ).hexdigest(),
            )

    def test_receipt_matches_settled_request_usage_and_bytes(self) -> None:
        remote = RecordedProvider()
        ledger = self.ledger()
        provider = remote.provider("offline-only", ledger, self.http)
        saved = provider.generate(self.call_id, self.stage_one)
        self.assertEqual(
            ledger.verify_receipt(
                self.call_id, digest(self.stage_one), self.response_file
            ),
            saved,
        )
        self.assertEqual(remote.requests, {"count": 1, "generation": 1})
        self.assertEqual(ledger.unsettled(), [])

    def test_corrupted_receipt_is_rejected_before_next_generation(self) -> None:
        remote = RecordedProvider()
        ledger = self.ledger()
        provider = remote.provider("offline-only", ledger, self.http)
        saved = provider.generate(self.call_id, self.stage_one)
        saved["elapsed_seconds"] = 99
        self.response_file.write_text(json.dumps(saved))
        with self.assertRaisesRegex(BudgetError, "hash differs"):
            self.run_episode(remote)
        self.assertEqual(remote.requests, {"count": 1, "generation": 1})

    def test_orphan_receipt_is_rejected_without_generation(self) -> None:
        source = RecordedProvider()
        ledger = self.ledger()
        source.provider("offline-only", ledger, self.work / "donor").generate(
            self.call_id, self.stage_one
        )
        attached_ledger = ledger.connection
        with attached_ledger:
            attached_ledger.execute("DELETE FROM calls WHERE id=?", (self.call_id,))
        donor = self.work / "donor" / self.response_file.name
        self.http.mkdir()
        self.response_file.write_bytes(donor.read_bytes())
        receiver = RecordedProvider()
        with self.assertRaisesRegex(BudgetError, "no matching settled request"):
            self.run_episode(receiver)
        self.assertEqual(receiver.requests, {})

    def test_saved_stage_tamper_stops_before_any_new_http_request(self) -> None:
        remote = RecordedProvider()
        self.run_episode(remote)
        stage = self.records / "stages" / f"{self.call_id}.json"
        content = object_map(read(stage))
        content["parsed"] = {
            **object_map(content["parsed"]),
            "note": "Tampered working memory",
        }
        stage.write_text(json.dumps(content))
        with self.assertRaisesRegex(ValueError, "Saved stage differs"):
            self.run_episode(remote)
        self.assertEqual(remote.requests, {"count": 3, "generation": 3})

    def test_settled_stage_is_rebuilt_without_a_second_generation_for_that_stage(
        self,
    ) -> None:
        remote = RecordedProvider()
        ledger = self.ledger()
        remote.provider("offline-only", ledger, self.http).generate(
            self.call_id, self.stage_one
        )
        stage = self.records / "stages" / f"{self.call_id}.json"
        self.assertFalse(stage.exists())
        self.run_episode(remote)
        self.assertTrue(stage.exists())
        settled_count = sum(
            integer_value(object_map(item)["calls"])
            for item in object_list(ledger.summary()["groups"])
        )
        self.assertEqual(settled_count, 3)
        self.assertEqual(remote.requests, {"count": 3, "generation": 3})
        result = object_map(read(self.records / "episodes" / f"{EPISODE_ID}.json"))
        self.assertEqual(result["final_status"], "malformed_output")
        self.run_episode(remote)
        self.assertEqual(remote.requests, {"count": 3, "generation": 3})
        self.assertEqual(ledger.unsettled(), [])

    def test_wrong_served_model_retains_full_reserve_and_blocks_recovery(self) -> None:
        from architecture_study.budget import CALL_RESERVE

        remote = RecordedProvider(model="another-model")
        ledger = self.ledger()
        with self.assertRaisesRegex(ProviderError, "Unexpected served tier or model"):
            remote.provider("offline-only", ledger, self.http).generate(
                self.call_id, self.stage_one
            )
        self.assertEqual(ledger.unsettled(), [self.call_id])
        self.assertEqual(ledger.exposure(), CALL_RESERVE)
        self.assertTrue(self.response_file.is_file())
        with self.assertRaisesRegex(RuntimeError, "Unsettled call exists"):
            self.run_episode(remote)
        self.assertEqual(remote.requests, {"count": 1, "generation": 1})

    def test_http_200_failed_execution_is_settled_and_never_advances(self) -> None:
        remote = RecordedProvider(status="failed", error={"code": "server_error"})
        ledger = self.ledger()
        with self.assertRaisesRegex(ProviderError, "Provider execution failed"):
            remote.provider("offline-only", ledger, self.http).generate(
                self.call_id, self.stage_one
            )
        self.assertEqual(ledger.unsettled(), [])
        self.assertGreater(ledger.exposure(), 0)
        with self.assertRaisesRegex(
            ProviderError, "violates pinned settings or failed execution"
        ):
            self.run_episode(remote)
        self.assertEqual(remote.requests, {"count": 1, "generation": 1})
        self.assertFalse((self.records / "episodes" / f"{EPISODE_ID}.json").exists())


if __name__ == "__main__":
    unittest.main()
