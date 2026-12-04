"""Responses transport using the same comparison messages and decision loop."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from collections.abc import Callable

from .common import JsonObject, parse_json
from .provider import ChatProvider, ModelError, RequestOpener
from .settings import ProviderSettings
from .spending import BudgetBlocked, SpendBook


class ResponsesProvider(ChatProvider):
    def __init__(
        self,
        settings: ProviderSettings,
        generation: JsonObject,
        attempt_callback: Callable[[JsonObject], None] | None,
        budget: SpendBook,
        block: str,
        *,
        opener: RequestOpener | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if settings.api_format != "responses":
            raise ValueError("Select the responses API format for this provider")
        if (
            budget.provider.public() != settings.public()
            or budget.provider.api_key != settings.api_key
        ):
            raise ValueError("The request provider must match the selected spending profile")
        if generation != {"max_tokens": 4096}:
            raise ValueError("Use the study sampling defaults and the 4096 output limit")
        super().__init__(settings, generation, attempt_callback, opener=opener, sleeper=sleeper)
        self.budget = budget
        self.block = block
        self.current_payload: JsonObject | None = None

    def request_payload(self, messages: list[JsonObject]) -> JsonObject:
        payload: JsonObject = {
            "model": self.settings.model,
            "input": messages,
            "store": False,
            "stream": False,
            "background": False,
            "service_tier": "default",
            "text": {"format": {"type": "json_object"}},
            "max_output_tokens": self.generation["max_tokens"],
        }
        self.current_payload = payload
        return payload

    def normalize_response(self, parsed: JsonObject) -> JsonObject:
        reported_model = parsed.get("model")
        model_pattern = re.escape(self.settings.model) + r"(?:-\d{4}-\d{2}-\d{2})?"
        if (
            not isinstance(reported_model, str)
            or re.fullmatch(model_pattern, reported_model) is None
        ):
            raise ModelError("model_changed", "Responses API reported a different model")
        if parsed.get("status") != "completed" or parsed.get("service_tier") not in {
            None,
            "default",
        }:
            raise ModelError(
                "invalid_response", "Responses request is incomplete or uses another tier"
            )
        output = parsed.get("output")
        if not isinstance(output, list):
            raise ModelError("invalid_response", "Responses API returned no output list")
        texts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                raise ModelError("invalid_response", "Invalid Responses output item")
            if item.get("type") == "reasoning":
                continue
            if item.get("type") != "message" or item.get("role") != "assistant":
                raise ModelError("invalid_response", "Unexpected Responses output type")
            content = item.get("content", [])
            if not isinstance(content, list):
                raise ModelError("invalid_response", "Responses message content is invalid")
            for part in content:
                if (
                    not isinstance(part, dict)
                    or part.get("type") != "output_text"
                    or not isinstance(part.get("text"), str)
                ):
                    raise ModelError("invalid_response", "Responses text is missing or refused")
                texts.append(part["text"])
        if not texts:
            raise ModelError("invalid_response", "Responses API returned no text")
        raw_usage = parsed.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        raw_details = usage.get("input_tokens_details")
        details = raw_details if isinstance(raw_details, dict) else {}
        return {
            "model": reported_model,
            "id": parsed.get("id"),
            "choices": [{"message": {"content": "".join(texts)}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": usage.get("input_tokens"),
                "completion_tokens": usage.get("output_tokens"),
                "prompt_tokens_details": {"cached_tokens": details.get("cached_tokens")},
            },
        }

    def before_attempt(self, call_id: str, attempt: int) -> None:
        if not self.budget.dynamic:
            self.budget.before(self.block, f"{call_id}:{attempt}")
            return
        payload = self.current_payload
        if payload is None:
            raise BudgetBlocked("Build the request before counting its input")
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode(),
        ).hexdigest()
        count_payload = {key: payload[key] for key in ("model", "input", "text")}
        self.budget.before(self.block, f"{call_id}:{attempt}:count", 0, digest, counting=True)
        request = urllib.request.Request(
            self.settings.endpoint + "/input_tokens",
            data=json.dumps(count_payload, ensure_ascii=False).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.settings.api_key,
            },
        )
        try:
            with self.opener.open(request, timeout=self.settings.timeout_seconds) as response:
                counted = parse_json(response.read(65536).decode("utf-8"))
        except (OSError, UnicodeError, ValueError, TypeError):
            raise BudgetBlocked("Exact input counting failed; no generation was sent") from None
        if (
            not isinstance(counted, dict)
            or counted.get("object") != "response.input_tokens"
            or type(counted.get("input_tokens")) is not int
        ):
            raise BudgetBlocked("The exact input count is invalid; no generation was sent")
        self.budget.before(self.block, f"{call_id}:{attempt}", counted["input_tokens"], digest)

    def received_attempt(self, call_id: str, attempt: int, usage: JsonObject) -> None:
        self.budget.received(self.block, f"{call_id}:{attempt}", usage)
