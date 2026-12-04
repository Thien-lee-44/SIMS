"""Chat Completions transport with recorded attempts and finite retries."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol, cast

from .common import JsonObject, Redactor, parse_json, utc_now
from .settings import ProviderSettings


class ModelError(RuntimeError):
    def __init__(self, kind: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code


@dataclass(frozen=True)
class Completion:
    text: str
    model: str | None
    usage: JsonObject
    finish_reason: str | None
    attempts: int


class ResponseReader(Protocol):
    def read(self, size: int = -1) -> bytes: ...


class RequestOpener(Protocol):
    def open(
        self,
        request: urllib.request.Request,
        timeout: float,
    ) -> AbstractContextManager[ResponseReader]: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: object, fp: object, code: int, msg: str, headers: object, newurl: str
    ) -> None:
        return None


def retry_delay(value: str | None, attempt: int) -> float:
    if value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                seconds = (date - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                seconds = 2**attempt
        return float(min(max(seconds, 0), 30))
    return float(min(2**attempt, 10))


def read_usage(raw: object) -> JsonObject:
    if not isinstance(raw, dict):
        return {
            "available": False,
            "input_tokens": None,
            "output_tokens": None,
            "cached_input_tokens": None,
        }
    incoming, outgoing = raw.get("prompt_tokens"), raw.get("completion_tokens")
    details = raw.get("prompt_tokens_details")
    cached = raw.get("prompt_cache_hit_tokens")
    if cached is None and isinstance(details, dict):
        cached = details.get("cached_tokens")
    valid = all(type(v) is int and v >= 0 for v in (incoming, outgoing))
    return {
        "available": valid,
        "input_tokens": incoming if type(incoming) is int else None,
        "output_tokens": outgoing if type(outgoing) is int else None,
        "cached_input_tokens": cached if type(cached) is int else None,
    }


class ChatProvider:
    def __init__(
        self,
        settings: ProviderSettings,
        generation: JsonObject,
        attempt_callback: Callable[[JsonObject], None] | None = None,
        opener: RequestOpener | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings, self.generation = settings, generation
        self.attempt_callback = attempt_callback
        self.opener = opener or cast(RequestOpener, urllib.request.build_opener(_NoRedirect()))
        self.sleeper = sleeper
        self.redactor = Redactor((settings.api_key,))

    def request_payload(self, messages: list[JsonObject]) -> JsonObject:
        payload: JsonObject = {
            "model": self.settings.model,
            "messages": messages,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        payload.update(self.generation)
        if payload["model"] != self.settings.model or payload["messages"] != messages:
            raise ValueError("Generation settings cannot replace the selected model or input")
        return payload

    def normalize_response(self, parsed: JsonObject) -> JsonObject:
        return parsed

    def before_attempt(self, call_id: str, attempt: int) -> None:
        """The Responses adapter reserves its spending limit before transmission."""

    def received_attempt(self, call_id: str, attempt: int, usage: JsonObject) -> None:
        """The Responses adapter updates the charge only from reported usage."""

    def complete(
        self, messages: list[JsonObject], call_id: str, deadline: float | None = None
    ) -> Completion:
        payload = self.request_payload(messages)
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            self.settings.endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.settings.api_key,
            },
        )
        for attempt in range(self.settings.retries + 1):
            started = time.monotonic()
            remaining = (
                deadline - started if deadline is not None else self.settings.timeout_seconds
            )
            if remaining <= 0:
                raise ModelError(
                    "time_limit", "The case time limit was reached before sending a request"
                )
            record: JsonObject = {
                "call_id": call_id,
                "attempt": attempt,
                "started_at": utc_now(),
                "requested_model": self.settings.model,
                "usage": read_usage(None),
            }
            transient = False
            delay = 0.0
            failure: ModelError | None = None
            result: Completion | None = None
            self.before_attempt(call_id, attempt)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ModelError(
                        "time_limit", "The episode deadline elapsed during pre-dispatch accounting"
                    )
            try:
                with self.opener.open(
                    request, timeout=min(self.settings.timeout_seconds, remaining)
                ) as response:
                    data = response.read(4 * 1024 * 1024 + 1)
                    if len(data) > 4 * 1024 * 1024:
                        raise ModelError(
                            "response_too_large", "Model reply exceeds the response byte limit"
                        )
                    parsed = parse_json(data.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ModelError("invalid_response", "Model API returned a non-object reply")
                record["raw_response"] = parsed
                parsed = self.normalize_response(cast(JsonObject, parsed))
                choices = parsed.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise ModelError("invalid_response", "Model API returned no completion choice")
                choice = choices[0]
                message = choice.get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, str):
                    raise ModelError("invalid_response", "Model API returned no text content")
                model = parsed.get("model")
                if model is not None and not isinstance(model, str):
                    raise ModelError("invalid_response", "Model identity has an invalid type")
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None and not isinstance(finish_reason, str):
                    raise ModelError("invalid_response", "Completion status has an invalid type")
                usage = read_usage(parsed.get("usage"))
                record.update(
                    status="received",
                    http_status=200,
                    reported_model=model,
                    usage=usage,
                    finish_reason=choice.get("finish_reason"),
                    response_id=parsed.get("id"),
                )
                result = Completion(content, model, usage, finish_reason, attempt + 1)
            except urllib.error.HTTPError as exc:
                status = exc.code
                transient = status in {408, 429, 500, 502, 503, 504}
                delay = retry_delay(
                    exc.headers.get("Retry-After") if exc.headers else None, attempt
                )
                kind = "authentication" if status in {401, 403} else "http_error"
                failure = ModelError(kind, f"Model API returned HTTP {status}", status)
                record.update(status="http_error", http_status=status, error_kind=kind)
                exc.close()
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                transient = True
                delay = retry_delay(None, attempt)
                failure = ModelError(
                    "connection_error",
                    "The model request failed or timed out; billed usage may be unavailable",
                )
                record.update(status="connection_error", error_kind=type(exc).__name__)
            except (UnicodeError, ValueError, TypeError, KeyError, ModelError) as exc:
                failure = (
                    exc
                    if isinstance(exc, ModelError)
                    else ModelError("invalid_response", "Model API response could not be read")
                )
                record.update(status="invalid_response", error_kind=failure.kind)
            record.update(finished_at=utc_now(), wall_seconds=time.monotonic() - started)
            if self.attempt_callback:
                self.attempt_callback(self.redactor.value(record))
            if result is not None:
                self.received_attempt(call_id, attempt, result.usage)
                return result
            if failure is None:
                raise ModelError("invalid_response", "Model call did not produce a response record")
            if not transient or attempt >= self.settings.retries:
                raise failure
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise ModelError("time_limit", "Retry would exceed the case time limit")
            self.sleeper(delay)
        raise ModelError("retry_limit", "The request retry limit was reached")
