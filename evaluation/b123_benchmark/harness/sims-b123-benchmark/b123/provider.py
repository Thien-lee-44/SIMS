"""Record each HTTP call and reserve estimated spending before generation."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx

from .common import (
    as_object,
    digest,
    integer,
    number,
    parse_json,
    read_json,
    redact,
    utc_now,
    write_json,
)


class SpendingStopped(RuntimeError):
    """No further paid request is allowed in this run."""


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


class SpendBook:
    def __init__(self, path: Path, settings: dict[str, object], allowance: float) -> None:
        self.path = path
        self.allowance = allowance
        self.rates = as_object(settings["accounting"])
        self.settings_hash = digest(settings)
        if path.exists():
            self.data = as_object(read_json(path))
            if self.data.get("settings_hash") != self.settings_hash:
                raise ValueError("Spending settings changed; start a separate study folder")
        else:
            self.data = {
                "settings_hash": self.settings_hash,
                "rates": self.rates,
                "currency": "USD",
                "provider_invoice_available": False,
                "calls": {},
                "reported_model": None,
            }

    @property
    def calls(self) -> dict[str, object]:
        return as_object(self.data["calls"])

    @property
    def used(self) -> float:
        return sum(number(as_object(item)["accounted_upper_usd"]) for item in self.calls.values())

    def save(self) -> None:
        self.data["allowance_usd"] = self.allowance
        self.data["accounted_upper_usd"] = self.used
        self.data["updated_at"] = utc_now()
        write_json(self.path, self.data)

    def reserve(self, call_id: str, payload_hash: str, incoming: int, outgoing: int) -> None:
        if call_id in self.calls:
            raise SpendingStopped("A previous dispatched call has no reusable response")
        upper = (
            incoming * number(self.rates["cache_write_per_million"])
            + outgoing * number(self.rates["output_per_million"])
        ) / 1_000_000 * number(self.rates["margin"])
        if self.used + upper > self.allowance:
            raise SpendingStopped("The next call would exceed BUDGET_USD")
        self.calls[call_id] = {
            "payload_hash": payload_hash,
            "reserved_input_tokens": incoming,
            "reserved_output_tokens": outgoing,
            "reserved_upper_usd": upper,
            "accounted_upper_usd": upper,
            "estimated_cost_usd": None,
            "usage": None,
            "status": "dispatched_usage_unknown",
            "reserved_at": utc_now(),
        }
        self.save()

    def received(self, call_id: str, document: dict[str, object]) -> None:
        entry = as_object(self.calls[call_id])
        usage = document.get("usage")
        if not isinstance(usage, dict):
            entry["status"] = "response_usage_unknown"
            self.save()
            return
        incoming, outgoing = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
        if incoming is None or outgoing is None:
            entry["status"] = "response_usage_unknown"
            self.save()
            return
        details = usage.get("input_tokens_details")
        cached = _count(details.get("cached_tokens")) if isinstance(details, dict) else None
        if cached is not None and cached > incoming:
            entry["status"] = "response_usage_invalid"
            self.save()
            return
        cached_for_estimate = cached if cached is not None else 0
        estimate = (
            (incoming - cached_for_estimate) * number(self.rates["input_per_million"])
            + cached_for_estimate * number(self.rates["cached_input_per_million"])
            + outgoing * number(self.rates["output_per_million"])
        ) / 1_000_000
        upper = (
            incoming * number(self.rates["cache_write_per_million"])
            + outgoing * number(self.rates["output_per_million"])
        ) / 1_000_000 * number(self.rates["margin"])
        entry.update(
            status="usage_reported",
            estimated_cost_usd=estimate,
            accounted_upper_usd=upper,
            usage={"input_tokens": incoming, "output_tokens": outgoing,
                   "cached_input_tokens": cached},
            cache_write_charge_in_point_estimate="not_separately_reported",
            cached_tokens_available=cached is not None,
            received_at=utc_now(),
        )
        self.save()

    def check_model(self, reported: object, requested: str) -> None:
        if not isinstance(reported, str) or not (
            reported == requested or reported.startswith(requested + "-")
        ):
            raise SpendingStopped("The provider reported a different model")
        previous = self.data.get("reported_model")
        if previous is not None and previous != reported:
            raise SpendingStopped("The reported model changed within this study")
        self.data["reported_model"] = reported
        self.save()


class RecordedTransport(httpx.AsyncBaseTransport):
    """Keep native request handling, with durable per-run HTTP accounting."""

    def __init__(
        self,
        *,
        directory: Path,
        run_id: str,
        settings: dict[str, object],
        spending: SpendBook,
        token: str,
        network: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.directory, self.run_id = directory, run_id
        self.settings, self.spending, self.token = settings, spending, token
        self.network = network
        self.index = 0
        self.replayed_calls = 0
        self.stop_reason: str | None = None
        self.last_http_status: int | None = None
        self.generation_requests = 0
        self.count_requests = 0
        self.failure_details: list[dict[str, object]] = []
        self.directory.mkdir(parents=True, exist_ok=True)

    def _record_failure(
        self, call_id: str, stage: str, status: int | None,
        response: dict[str, object] | None = None, *, error_type: str | None = None,
    ) -> None:
        error = response.get("error") if response is not None else None
        fields = error if isinstance(error, dict) else {}
        detail: dict[str, object] = {
            "call_id": call_id, "stage": stage, "http_status": status,
            "exception_type": error_type,
        }
        for key in ("code", "type", "param", "message"):
            value = fields.get(key)
            detail[key] = value[:2000] if isinstance(value, str) else None
        detail = as_object(redact(detail, self.token))
        self.failure_details.append(detail)
        write_json(self.directory / "provider_errors.json", self.failure_details)

    async def _send(
        self, url: str, payload: dict[str, object], headers: dict[str, str], max_bytes: int
    ) -> tuple[int, bytes]:
        limits = as_object(self.settings["limits"])
        async with (
            httpx.AsyncClient(
                transport=self.network, trust_env=False, follow_redirects=False,
                timeout=number(limits["call_timeout_seconds"]),
            ) as client,
            client.stream("POST", url, json=payload, headers=headers) as response,
        ):
            body = bytearray()
            async for part in response.aiter_bytes():
                body.extend(part)
                if len(body) > max_bytes:
                    raise SpendingStopped("The provider response exceeds the byte limit")
            return response.status_code, bytes(body)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.stop_reason is not None:
            raise SpendingStopped("This run has already stopped sending requests")
        self.index += 1
        call_name = f"call_{self.index:03d}"
        call_id = f"{self.run_id}:{call_name}"
        path = self.directory / f"{call_name}.json"
        limits = as_object(self.settings["limits"])
        if self.index > integer(limits["max_model_calls_per_run"]):
            self.stop_reason = "model_call_limit"
            raise SpendingStopped("The run reached its model-call limit")
        if str(request.url) != self.settings["endpoint"] or request.method != "POST":
            self.stop_reason = "unexpected_endpoint"
            raise SpendingStopped("Only the selected Responses endpoint is allowed")
        payload = as_object(parse_json(await request.aread()), "model request")
        if payload.get("model") != self.settings["model"]:
            self.stop_reason = "unexpected_requested_model"
            raise SpendingStopped("The request does not use the configured model")
        payload["service_tier"] = "default"
        payload_hash = digest(payload)
        if path.exists():
            saved = as_object(read_json(path))
            if saved.get("payload_hash") != payload_hash:
                self.stop_reason = "request_changed_on_resume"
                raise SpendingStopped("The request differs from its saved attempt")
            response = saved.get("response")
            if saved.get("http_status") == 200 and isinstance(response, dict):
                self.spending.check_model(response.get("model"), str(self.settings["model"]))
                self.replayed_calls += 1
                return httpx.Response(200, json=response, request=request)
            self.stop_reason = "unknown_previous_call"
            raise SpendingStopped("A previous HTTP attempt cannot be repeated automatically")
        if call_id in self.spending.calls:
            self.stop_reason = "unknown_previous_call"
            raise SpendingStopped("A dispatched request has no saved response")
        headers = {
            "Authorization": "Bearer " + self.token,
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }
        count_payload = {key: value for key, value in payload.items() if key in {
            "model", "input", "instructions", "tools", "tool_choice", "text",
            "parallel_tool_calls", "reasoning", "truncation",
        }}
        count_started = time.monotonic()
        self.count_requests += 1
        count_status: int | None = None
        try:
            status, raw_count = await self._send(
                str(self.settings["endpoint"]) + "/input_tokens", count_payload, headers, 65536
            )
            count_status = status
            counted = as_object(parse_json(raw_count))
            incoming = _count(counted.get("input_tokens"))
            if status != 200 or counted.get("object") != "response.input_tokens" or incoming is None:
                self.stop_reason = f"input_count_http_{status}"
                self._record_failure(call_id, "input_token_count", status, counted)
                raise SpendingStopped("Input-token counting failed; no generation was sent")
        except (httpx.HTTPError, ValueError) as error:
            self.stop_reason = "input_count_failed"
            self._record_failure(call_id, "input_token_count", count_status,
                                 error_type=type(error).__name__)
            raise SpendingStopped("Input-token counting failed; no generation was sent") from None
        count_ms = (time.monotonic() - count_started) * 1000
        if incoming > integer(limits["max_input_tokens"]):
            self.stop_reason = "input_token_limit"
            raise SpendingStopped("The model request exceeds the study input limit")
        maximum = _count(payload.get("max_output_tokens"))
        if maximum is None or maximum <= 0:
            self.stop_reason = "missing_output_limit"
            raise SpendingStopped("Every model call must have an output-token limit")
        try:
            self.spending.reserve(call_id, payload_hash, incoming, maximum)
        except SpendingStopped:
            self.stop_reason = "budget_limit"
            raise
        record: dict[str, object] = {
            "call_id": call_id,
            "payload_hash": payload_hash,
            "request": redact(payload, self.token),
            "started_at": utc_now(),
            "input_token_count": incoming,
            "input_count_duration_ms": count_ms,
            "http_status": None,
            "response": None,
        }
        write_json(path, record)
        started = time.monotonic()
        self.generation_requests += 1
        try:
            status, body = await self._send(
                str(self.settings["endpoint"]), payload, headers, integer(limits["max_response_bytes"])
            )
            self.last_http_status = status
            record["http_status"] = status
            try:
                document = as_object(parse_json(body))
            except ValueError:
                record["failure"] = "response_not_json_object"
                raise SpendingStopped("The API response is not a JSON object") from None
            record["response"] = redact(document, self.token)
            self.spending.received(call_id, document)
            if status != 200:
                self._record_failure(call_id, "model_response", status, document)
            if status == 200:
                try:
                    self.spending.check_model(document.get("model"), str(self.settings["model"]))
                except SpendingStopped:
                    self.stop_reason = "model_identity_changed"
                    raise
                if document.get("service_tier") not in (None, "default"):
                    self.stop_reason = "unexpected_service_tier"
                    raise SpendingStopped("The provider used a different service tier")
            elif status in (401, 403):
                self.stop_reason = "authentication_or_access"
            elif status == 429:
                self.stop_reason = "rate_or_account_limit"
            return httpx.Response(status, content=body, request=request)
        except (httpx.HTTPError, asyncio.CancelledError, SpendingStopped) as error:
            record["failure"] = type(error).__name__
            self.stop_reason = self.stop_reason or "dispatched_call_incomplete"
            if not any(item["call_id"] == call_id and item["stage"] == "model_response"
                       for item in self.failure_details):
                self._record_failure(call_id, "model_response", self.last_http_status,
                                     error_type=type(error).__name__)
            raise
        finally:
            record["finished_at"] = utc_now()
            record["duration_ms"] = (time.monotonic() - started) * 1000
            write_json(path, record)

    async def aclose(self) -> None:
        # Native adapters open one client per call. The run keeps this recorder.
        return None

    def usage(self) -> dict[str, object]:
        entries = [as_object(value) for key, value in self.spending.calls.items()
                   if key.startswith(self.run_id + ":")]
        reported = [as_object(entry["usage"]) for entry in entries if isinstance(entry.get("usage"), dict)]
        complete = len(reported) == len(entries)
        return {
            "llm_calls": len(entries),
            "input_tokens": sum(integer(row["input_tokens"]) for row in reported) if complete else None,
            "output_tokens": sum(integer(row["output_tokens"]) for row in reported) if complete else None,
            "cached_input_tokens": (
                sum(integer(row["cached_input_tokens"]) for row in reported)
                if complete and all(row["cached_input_tokens"] is not None for row in reported) else None
            ),
            "usage_available": complete,
            "calls_with_unavailable_usage": len(entries) - len(reported),
            "estimated_cost_usd": (
                sum(number(row["estimated_cost_usd"]) for row in entries) if complete else None
            ),
            "accounted_upper_usd": sum(number(row["accounted_upper_usd"]) for row in entries),
            "provider_reported_cost_usd": None,
            "cost_reason": "rate_card_estimate_not_provider_invoice",
            "new_generation_requests_this_process": self.generation_requests,
            "replayed_model_responses_this_process": self.replayed_calls,
            "input_count_requests_this_process": self.count_requests,
        }
