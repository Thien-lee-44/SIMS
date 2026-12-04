"""Check real context adapters through loopback HTTP with fixed replies."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from dt_benchmark_test_setup import shared_test_workspace

from incident_platform.experiments.digital_twin.common import load_json, read_jsonl
from incident_platform.experiments.digital_twin.provider import ChatProvider
from incident_platform.experiments.digital_twin.runner import run_study

ROOT = shared_test_workspace()


class ContextIntegrationTests(unittest.TestCase):
    def test_real_adapters_share_http_loop_and_isolate_answer_files(self):
        from incident_platform.experiments.digital_twin.dense_model import get_encoder

        try:
            get_encoder(ROOT / "cache", download=False)
        except (ValueError, FileNotFoundError, RuntimeError):
            self.skipTest(
                "Run prepare then self-test to check all six adapters with the encoder; no model API key is needed"
            )
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = body["messages"]
                received.append(messages)
                initial = json.loads(messages[1]["content"])
                help_text = initial["lookup_tool"]
                guide = help_text.get("arguments", {})
                if (
                    not any(m["role"] == "assistant" for m in messages)
                    and help_text.get("available") is not False
                ):
                    target = initial["evidence"][0]["entity_ids"][0]
                    if "operation" in guide:
                        arguments = {"operation": "parents", "target_id": target, "max_depth": 0}
                    elif "prefixes" in help_text:
                        arguments = {
                            "query": "SELECT ?entity ?kind WHERE { ?entity s:kind ?kind } LIMIT 1"
                        }
                    elif "parameters" in guide:
                        arguments = {
                            "query": "SELECT entity_id,kind,source_ref FROM entities LIMIT 1"
                        }
                    else:
                        arguments = {"query": target, "top_k": 1}
                    command = {"kind": "tool", "tool": "lookup", "arguments": arguments}
                else:
                    command = {
                        "kind": "decision",
                        "decision": {
                            "outcome": "handoff",
                            "incident_status": "uncertain",
                            "location_ids": [],
                            "monitor_room_ids": [],
                            "next_measurements": [],
                            "actions": [{"action_id": "notify_operator", "target_ids": []}],
                            "evidence_refs": ["sop:context-assessment"],
                            "reason": "Fixed transport fixture; not a model answer or quality result.",
                        },
                    }
                reply = {
                    "model": "test-model",
                    "choices": [
                        {"message": {"content": json.dumps(command)}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                }
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="dt full transport check ") as directory:
                folder = Path(directory)
                environment = {
                    "API_BASE_URL": f"http://127.0.0.1:{server.server_address[1]}",
                    "MODEL": "test-model",
                    "API_FORMAT": "chat_completions",
                    "API_KEY": "local-public-fixture",
                }
                with patch.dict(os.environ, environment):
                    result = run_study(
                        ROOT,
                        load_json(ROOT / "configs/protocol.json"),
                        folder,
                        split="calibration",
                        smoke_limit=6,
                        engine_mode="integration_check",
                        progress=lambda _: None,
                        client_factory=lambda settings, generation, callback: ChatProvider(
                            settings, generation, callback
                        ),
                    )
                self.assertTrue(result["ok"], result["run"].get("stopped_reason"))
                self.assertEqual(result["run"]["planned_count"], 36)
                records = [
                    r for r in read_jsonl(folder / "records.jsonl") if r["status"] != "in_progress"
                ]
                self.assertEqual(len(records), 36)
                self.assertTrue(all(r["status"] == "completed" for r in records))
                events = read_jsonl(folder / "decisions.jsonl")
                lookups = [
                    e
                    for e in events
                    if e.get("type") == "tool_result" and e.get("tool") == "lookup"
                ]
                self.assertEqual(len(lookups), 24)
                self.assertEqual(
                    {e["method"] for e in lookups}, {"text_rag", "sql", "sparql", "typed_dt"}
                )
                self.assertTrue(all(e["result"].get("source_refs") for e in lookups))
                self.assertFalse(any(e.get("type") == "interaction_error" for e in events))
                self.assertEqual(len(received), 60)
                for messages in received:
                    prompt = json.dumps(messages)
                    for forbidden in (
                        '"expected_statuses"',
                        '"label_checks"',
                        '"scenario_variant"',
                        '"split"',
                        '"layout_group"',
                    ):
                        self.assertNotIn(forbidden, prompt)
                from incident_platform.experiments.digital_twin.scoring import score_run

                scored = score_run(ROOT, folder)
                summary = load_json(Path(scored["summary_path"]))
                self.assertFalse(summary["inference_eligible"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
