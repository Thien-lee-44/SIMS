"""One-shot Standard Responses transport with free counting and durable reservations."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from .budget import MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS, Ledger
from .json_io import (
    digest,
    loads,
    object_list,
    object_map,
    read,
    text_value,
    write_new,
    write_or_check,
)

ENDPOINT = "https://api.openai.com/v1/responses"
MODEL = "gpt-6-luna"
STANDARD_SERVICE_TIER = "default"
HTTP_TIMEOUT_SECONDS = 180.0
MAX_RESPONSE_BYTES = 4_000_000
COUNT_FIELDS = ("model", "input", "instructions", "text", "reasoning", "tools")


class ProviderError(RuntimeError):
    pass


def credentials(path: Path | None) -> str:
    value = os.environ.get("OPENAI_API_KEY", "") if path is None else ""
    if path is not None:
        if not path.is_file() or path.stat().st_uid != os.getuid():
            raise ProviderError(
                "Credential file must exist and belong to the current user"
            )
        if path.stat().st_mode & 0o077:
            raise ProviderError("Credential file permissions expose credentials")
        for line in path.read_text().splitlines():
            if line.strip().startswith("OPENAI_API_KEY="):
                value = line.split("=", 1)[1].strip().strip("\"'")
                break
    if not value or "\n" in value:
        raise ProviderError("Authorized API credential unavailable")
    return value


class Provider:
    def __init__(
        self,
        key: str,
        ledger: Ledger | None,
        records: Path,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.ledger = ledger
        self.records = records
        self.client = httpx.Client(
            timeout=HTTP_TIMEOUT_SECONDS,
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )

    def count(self, request: dict[str, object], record_id: str) -> int:
        payload = {key: request[key] for key in COUNT_FIELDS if key in request}
        path = self.records / (record_id + ".count.json")
        if path.exists():
            record = object_map(read(path))
            if (
                record.get("request") != payload
                or record.get("request_hash") != digest(payload)
                or record.get("generation_request_hash") != digest(request)
            ):
                raise ProviderError(
                    "Saved input count differs from the selected request"
                )
            body = record.get("response")
            status = record.get("http_status")
        else:
            started = time.monotonic()
            response = self.client.post(ENDPOINT + "/input_tokens", json=payload)
            body = loads(response.text)
            status = response.status_code
            write_new(
                path,
                {
                    "request": payload,
                    "request_hash": digest(payload),
                    "generation_request_hash": digest(request),
                    "http_status": status,
                    "response": body,
                    "elapsed_seconds": time.monotonic() - started,
                    "at": datetime.now(UTC).isoformat(),
                },
            )
        if status != 200 or not isinstance(body, dict):
            raise ProviderError("Free input count rejected; inspect saved count record")
        count = body.get("input_tokens")
        if type(count) is not int or not 0 <= count <= MAX_INPUT_TOKENS:
            raise ProviderError(
                "Count invalid or exceeds fixed input cap; no generation sent"
            )
        return count

    def generate(self, call_id: str, request: dict[str, object]) -> dict[str, object]:
        if self.ledger is None:
            raise ProviderError("Generation needs a ledger")
        if (
            request.get("model") != MODEL
            or request.get("max_output_tokens") != MAX_OUTPUT_TOKENS
            or request.get("service_tier") != STANDARD_SERVICE_TIER
            or request.get("tools")
        ):
            raise ProviderError("Unexpected model, tier, output budget, or tools")
        if self.ledger.has_call(call_id):
            raise ProviderError(
                "Call already reserved or settled; no generation may be repeated"
            )
        self.ledger.assert_prior_unchanged()
        request_hash = digest(request)
        count = self.count(request, call_id)
        write_or_check(self.records / (call_id + ".request.json"), request)
        self.ledger.reserve(call_id, request_hash, count)
        started_at = datetime.now(UTC).isoformat()
        started = time.monotonic()
        try:
            response = self.client.post(ENDPOINT, json=request)
        except httpx.HTTPError as error:
            write_new(
                self.records / (call_id + ".transport.json"),
                {
                    "kind": type(error).__name__,
                    "started_at": started_at,
                    "elapsed_seconds": time.monotonic() - started,
                    "request_hash": request_hash,
                    "usage": "unknown_full_reservation_retained",
                    "retry": "forbidden",
                },
            )
            raise ProviderError(
                "Transport outcome ambiguous; full reservation retained, no retry"
            ) from error
        elapsed = time.monotonic() - started
        if len(response.content) > MAX_RESPONSE_BYTES:
            raise ProviderError("Response exceeds storage limit; reservation retained")
        try:
            body = loads(response.text)
        except (ValueError, UnicodeError) as error:
            write_new(
                self.records / (call_id + ".invalid-response.json"),
                {
                    "http_status": response.status_code,
                    "raw_text": response.text,
                    "request_hash": request_hash,
                    "started_at": started_at,
                    "elapsed_seconds": elapsed,
                },
            )
            raise ProviderError(
                "Malformed provider body; reservation retained"
            ) from error
        receipt: dict[str, object] = {
            "http_status": response.status_code,
            "request_hash": request_hash,
            "started_at": started_at,
            "finished_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": elapsed,
            "response": body,
        }
        response_hash = write_new(self.records / (call_id + ".response.json"), receipt)
        if response.status_code != 200 or not isinstance(body, dict):
            raise ProviderError(
                "Provider failed; full reservation retained until independent usage check"
            )
        usage = body.get("usage")
        if not isinstance(usage, dict):
            raise ProviderError("Missing usage; full reservation retained")
        if (
            body.get("service_tier") != STANDARD_SERVICE_TIER
            or body.get("model") != MODEL
        ):
            raise ProviderError(
                "Unexpected served tier or model; response saved, full reservation retained until rate check"
            )
        self.ledger.settle(call_id, request_hash, response_hash, object_map(usage))
        if body.get("error") or body.get("status") not in {"completed", "incomplete"}:
            raise ProviderError(
                "Provider execution failed; saved and settled, not a model decision"
            )
        if (
            body.get("status") == "incomplete"
            and object_map(body.get("incomplete_details") or {}).get("reason")
            != "max_output_tokens"
        ):
            raise ProviderError("Unknown provider incompleteness; saved and settled")
        return receipt


def output_text(receipt: dict[str, object]) -> str:
    response = object_map(receipt["response"])
    texts: list[str] = []
    for raw_item in object_list(response.get("output", [])):
        item = object_map(raw_item)
        if item.get("type") == "message":
            for raw_content in object_list(item.get("content", [])):
                content = object_map(raw_content)
                if content.get("type") == "output_text":
                    texts.append(text_value(content["text"]))
    return "".join(texts)
