import tempfile
import unittest
from pathlib import Path

import httpx

from architecture_study.budget import CALL_RESERVE, MAX_OUTPUT_TOKENS, Ledger
from architecture_study.provider import Provider, ProviderError


class ProviderTests(unittest.TestCase):
    def test_response_saved_before_settlement_and_no_duplicate(self) -> None:
        calls: list[str] = []

        def transport(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            if request.url.path.endswith("input_tokens"):
                return httpx.Response(200, json={"input_tokens": 20})
            return httpx.Response(
                200,
                json={
                    "model": "gpt-6-luna",
                    "service_tier": "default",
                    "status": "completed",
                    "usage": {"input_tokens": 20, "output_tokens": 30},
                    "output": [],
                },
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = Ledger(root / "book.sqlite")
            provider = Provider(
                "test-key", ledger, root / "http", httpx.MockTransport(transport)
            )
            request = {
                "model": "gpt-6-luna",
                "service_tier": "default",
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "input": "test",
            }
            provider.generate("a", request)
            self.assertTrue((root / "http/a.response.json").exists())
            self.assertEqual(ledger.unsettled(), [])
            with self.assertRaises(ProviderError):
                provider.generate("a", request)
            self.assertEqual(calls.count("/v1/responses"), 1)

    def test_ambiguous_generation_is_not_retried(self) -> None:
        calls: list[str] = []

        def transport(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            if request.url.path.endswith("input_tokens"):
                return httpx.Response(200, json={"input_tokens": 20})
            raise httpx.ReadTimeout("test timeout", request=request)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = Ledger(root / "book.sqlite")
            provider = Provider(
                "test-key", ledger, root / "http", httpx.MockTransport(transport)
            )
            request = {
                "model": "gpt-6-luna",
                "service_tier": "default",
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "input": "test",
            }
            with self.assertRaises(ProviderError):
                provider.generate("a", request)
            self.assertEqual(ledger.exposure(), CALL_RESERVE)
            self.assertEqual(calls.count("/v1/responses"), 1)
            self.assertEqual(ledger.unsettled(), ["a"])

    def test_unexpected_billing_settings_keep_full_reserve(self) -> None:
        for field, value in (
            ("model", "unexpected-model"),
            ("service_tier", "priority"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                calls: list[str] = []

                def transport(
                    request: httpx.Request,
                    calls: list[str] = calls,
                    field: str = field,
                    value: str = value,
                ) -> httpx.Response:
                    calls.append(request.url.path)
                    if request.url.path.endswith("input_tokens"):
                        return httpx.Response(200, json={"input_tokens": 20})
                    body = {
                        "model": "gpt-6-luna",
                        "service_tier": "default",
                        "status": "completed",
                        "usage": {"input_tokens": 20, "output_tokens": 30},
                        "output": [],
                    }
                    body[field] = value
                    return httpx.Response(200, json=body)

                root = Path(directory)
                ledger = Ledger(root / "book.sqlite")
                provider = Provider(
                    "test-key", ledger, root / "http", httpx.MockTransport(transport)
                )
                request = {
                    "model": "gpt-6-luna",
                    "service_tier": "default",
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "input": "test",
                }
                with self.assertRaises(ProviderError):
                    provider.generate("a", request)
                self.assertTrue((root / "http/a.response.json").exists())
                self.assertEqual(ledger.exposure(), CALL_RESERVE)
                self.assertEqual(ledger.unsettled(), ["a"])
                self.assertEqual(calls.count("/v1/responses"), 1)


if __name__ == "__main__":
    unittest.main()
