"""Check uncharged resume points and selected credentials without network access."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from architecture_study.budget import Ledger
from architecture_study.inputs import read_source
from architecture_study.json_io import write_new
from architecture_study.provider import (
    MODEL,
    STANDARD_SERVICE_TIER,
    Provider,
    ProviderError,
    credentials,
)
from architecture_study.workflow import Arm, build_request, initial_memory

ROOT = Path(__file__).resolve().parents[1]


class PreparationTests(unittest.TestCase):
    def test_selected_empty_file_does_not_use_ambient_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "credential.private"
            path.write_text("UNRELATED=value\n")
            path.chmod(0o600)
            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "test-ambient"}),
                self.assertRaises(ProviderError),
            ):
                credentials(path)

    def test_count_and_request_interruptions_send_one_generation(self) -> None:
        for save_request in (False, True):
            with (
                self.subTest(save_request=save_request),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                ledger = Ledger(root / "spending.sqlite")
                calls: list[str] = []

                def respond(
                    request: httpx.Request, calls: list[str] = calls
                ) -> httpx.Response:
                    calls.append(request.url.path)
                    if request.url.path.endswith("input_tokens"):
                        return httpx.Response(200, json={"input_tokens": 20})
                    return httpx.Response(
                        200,
                        json={
                            "model": MODEL,
                            "service_tier": STANDARD_SERVICE_TIER,
                            "status": "completed",
                            "usage": {"input_tokens": 20, "output_tokens": 30},
                            "output": [],
                        },
                    )

                provider = Provider(
                    "test-only", ledger, root / "http", httpx.MockTransport(respond)
                )
                source = read_source(
                    (ROOT / "test_data/equipment_status.json").read_bytes()
                )
                request = build_request(source, Arm.B1, 1, initial_memory(Arm.B1))
                provider.count(request, "preparation")
                if save_request:
                    write_new(root / "http/preparation.request.json", request)
                provider.generate("preparation", request)
                self.assertEqual(calls.count("/v1/responses/input_tokens"), 1)
                self.assertEqual(calls.count("/v1/responses"), 1)
                with self.assertRaises(ProviderError):
                    provider.generate("preparation", request)
                self.assertEqual(len(calls), 2)
                ledger.connection.close()

    def test_changed_request_after_count_stops_before_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = Ledger(root / "spending.sqlite")
            calls: list[str] = []

            def respond(
                request: httpx.Request, calls: list[str] = calls
            ) -> httpx.Response:
                calls.append(request.url.path)
                return httpx.Response(200, json={"input_tokens": 20})

            provider = Provider(
                "test-only", ledger, root / "http", httpx.MockTransport(respond)
            )
            source = read_source(
                (ROOT / "test_data/equipment_status.json").read_bytes()
            )
            request = build_request(source, Arm.B1, 1, initial_memory(Arm.B1))
            provider.count(request, "preparation")
            with self.assertRaises(ProviderError):
                provider.generate("preparation", {**request, "input": "changed"})
            self.assertEqual(calls, ["/v1/responses/input_tokens"])
            self.assertEqual(ledger.exposure(), 0)
            ledger.connection.close()
