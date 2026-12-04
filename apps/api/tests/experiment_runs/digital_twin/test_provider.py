from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Self
from unittest.mock import patch

from incident_platform.experiments.digital_twin.common import JsonObject, Redactor
from incident_platform.experiments.digital_twin.provider import ChatProvider, ModelError, read_usage
from incident_platform.experiments.digital_twin.settings import (
    ProviderSettings,
    load_provider,
    read_env,
)


class HttpTestServer:
    def __init__(self, replies: list[tuple[int, JsonObject | str, dict[str, str]]]) -> None:
        self.replies = list(replies)
        self.received: list[JsonObject] = []
        server_state = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                server_state.received.append({"path": self.path, "body": json.loads(body)})
                status, payload, headers = server_state.replies.pop(0)
                encoded = (
                    payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    @property
    def url(self) -> str:
        return "http://127.0.0.1:" + str(self.server.server_address[1])

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def payload(usage: bool = True) -> JsonObject:
    data: JsonObject = {
        "model": "test-model",
        "id": "test-response",
        "choices": [{"message": {"content": '{"status":"ok"}'}, "finish_reason": "stop"}],
    }
    if usage:
        data["usage"] = {
            "prompt_tokens": 12,
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 3},
        }
    return data


class ProviderTests(unittest.TestCase):
    def test_http_retry_records_both_attempts_without_credentials(self) -> None:
        with HttpTestServer([(429, {}, {"Retry-After": "0"}), (200, payload(), {})]) as server:
            saved: list[JsonObject] = []
            settings = ProviderSettings("public-test-key", server.url, "test-model", 2, 2)
            client = ChatProvider(
                settings, {"temperature": 0}, saved.append, sleeper=lambda _: None
            )
            reply = client.complete([{"role": "user", "content": "test request"}], "retry-request")
            self.assertEqual(reply.attempts, 2)
            self.assertEqual([attempt["status"] for attempt in saved], ["http_error", "received"])
            self.assertEqual(reply.usage["cached_input_tokens"], 3)
            self.assertEqual(len(server.received), 2)
            self.assertNotIn("public-test-key", json.dumps(saved))
            self.assertNotIn("Authorization", json.dumps(saved))

    def test_authentication_failure_is_not_retried(self) -> None:
        with HttpTestServer([(401, {"error": "test rejection"}, {})]) as server:
            saved: list[JsonObject] = []
            client = ChatProvider(
                ProviderSettings("public-test-key", server.url, "test-model", 2, 2),
                {},
                saved.append,
            )
            with self.assertRaises(ModelError) as result:
                client.complete([], "authentication-request")
            self.assertEqual(result.exception.kind, "authentication")
            self.assertEqual(len(server.received), 1)
            self.assertEqual(len(saved), 1)

    def test_redirect_does_not_forward_authorization(self) -> None:
        with HttpTestServer([(302, {}, {"Location": "http://127.0.0.1:1/other"})]) as server:
            client = ChatProvider(
                ProviderSettings("public-test-key", server.url, "test-model", 2, 0),
                {},
            )
            with self.assertRaises(ModelError) as result:
                client.complete([], "redirect-request")
            self.assertEqual(result.exception.status_code, 302)
            self.assertEqual(len(server.received), 1)

    def test_missing_usage_stays_unknown(self) -> None:
        with HttpTestServer([(200, payload(False), {})]) as server:
            client = ChatProvider(
                ProviderSettings("public-test-key", server.url, "test-model", 2, 0),
                {},
            )
            result = client.complete([], "usage-request")
            self.assertFalse(result.usage["available"])
            self.assertIsNone(result.usage["input_tokens"])
        self.assertFalse(read_usage({"prompt_tokens": -1, "completion_tokens": 2})["available"])

    def test_duplicate_json_response_is_rejected(self) -> None:
        with HttpTestServer([(200, '{"choices":[],"choices":[]}', {})]) as server:
            client = ChatProvider(
                ProviderSettings("public-test-key", server.url, "test-model", 2, 0),
                {},
            )
            with self.assertRaises(ModelError) as result:
                client.complete([], "duplicate-request")
            self.assertEqual(result.exception.kind, "invalid_response")

    def test_secret_redaction_handles_nested_text_and_fields(self) -> None:
        result = Redactor(("test-key-value",)).value(
            {
                "authorization": "any",
                "list": [
                    "echo test-key-value",
                    {"text": "Bearer test-token", "API_KEY": "also-hidden"},
                ],
            }
        )
        encoded = json.dumps(result)
        for secret in ("test-key-value", "test-token", "also-hidden"):
            self.assertNotIn(secret, encoded)


class ProviderSettingsTests(unittest.TestCase):
    def test_no_provider_is_selected_when_environment_is_missing(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(ValueError, "API_BASE_URL, MODEL and API_FORMAT"),
        ):
            load_provider(Path(directory))

    def test_explicit_workspace_environment_needs_no_host_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            (root / ".env").write_text(
                "API_BASE_URL=https://api.openai.com/v1/responses\n"
                "MODEL=gpt-6-luna\nAPI_FORMAT=responses\nAPI_KEY=public-test-key\n",
                encoding="utf-8",
            )
            settings = load_provider(root, require_key=True)
            self.assertEqual(settings.model, "gpt-6-luna")
            self.assertEqual(settings.endpoint, "https://api.openai.com/v1/responses")
            self.assertEqual((settings.timeout_seconds, settings.retries), (90, 2))
            self.assertNotIn("public-test-key", repr(settings))
            self.assertNotIn("api_key", settings.public())

    def test_process_values_override_file_without_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(
                "API_BASE_URL=https://example.com/responses\nMODEL=file-model\n"
                "API_FORMAT=responses\nAPI_KEY='${DO_NOT_EXPAND}'\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"MODEL": "process-model"}, clear=True):
                settings = load_provider(root, require_key=True)
            self.assertEqual(settings.model, "process-model")
            self.assertEqual(settings.api_key, "${DO_NOT_EXPAND}")

    def test_empty_process_model_does_not_fall_back_to_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(
                "API_BASE_URL=https://example.com/responses\nMODEL=file-model\nAPI_FORMAT=responses\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"MODEL": ""}, clear=True), self.assertRaises(ValueError):
                load_provider(root)

    def test_duplicate_environment_name_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("MODEL=first\nMODEL=second\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_env(path)

    def test_model_key_is_optional_only_for_offline_setup(self) -> None:
        environment = {
            "API_BASE_URL": "https://api.openai.com/v1/responses",
            "MODEL": "gpt-6-luna",
            "API_FORMAT": "responses",
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, environment, clear=True),
        ):
            root = Path(directory)
            self.assertEqual(load_provider(root).api_key, "")
            with self.assertRaisesRegex(ValueError, "API_KEY"):
                load_provider(root, require_key=True)


if __name__ == "__main__":
    unittest.main()
