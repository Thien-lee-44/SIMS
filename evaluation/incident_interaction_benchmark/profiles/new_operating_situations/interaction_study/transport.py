"""Official SDK adapter. Network construction is disabled without new authorization."""
from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Protocol, cast

from .contracts import INPUT_TOKEN_LIMIT, MODEL, OUTPUT_TOKEN_LIMIT, MODEL_TURN_LIMIT, REASONING_EFFORT, SERVICE_TIER, object_list, object_map, read_json, text_value, write_json

API_BASE_URL = "https://api.openai.com/v1"
TIMEOUT_SECONDS = 90
COUNT_FIELDS = ("model", "input", "instructions", "reasoning", "text", "truncation")


class ModelTerminalError(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class Gateway(Protocol):
    def count(self, payload: dict[str, object]) -> dict[str, object]: ...
    def create(self, payload: dict[str, object]) -> dict[str, object]: ...


class RequestLedger(Protocol):
    def halt(self, reason: str) -> None: ...
    def prepare(self, episode: str, turn: int, request_hash: str, count_hash: str) -> None: ...
    def counted(self, episode: str, turn: int, count: int) -> None: ...
    def dispatch(self, episode: str, turn: int) -> None: ...
    def capture(self, episode: str, turn: int, receipt: dict[str, object]) -> None: ...
    def settle(
        self, episode: str, turn: int, request_hash: str, response_id: str,
        input_tokens: int, output_tokens: int, receipt: dict[str, object],
    ) -> None: ...


def strict_schema(frame: dict[str, object]) -> dict[str, object]:
    schema = deepcopy(object_map(frame["reply_contract"]))
    properties = object_map(schema["properties"])
    catalogue = object_map(object_map(frame["public_environment"])["tools"])
    alternatives: list[dict[str, object]] = []
    for tool, raw_arguments in catalogue.items():
        arguments = object_map(raw_arguments)
        fields: dict[str, object] = {}
        for name, description in arguments.items():
            if name == "evidence_ids":
                fields[name] = {"type": "array", "items": {"type": "string"}}
            elif isinstance(description, list):
                fields[name] = {"type": "integer" if name == "seconds" else "string", "enum": description}
            else:
                raise ValueError("Unknown tool argument schema")
        alternatives.append({"type": "object", "properties": {
            "tool": {"type": "string", "enum": [tool]},
            "arguments": {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}},
            "required": ["tool", "arguments"], "additionalProperties": False})
    actions = object_map(properties["actions"])
    actions["items"] = {"anyOf": alternatives}
    properties["actions"] = actions
    schema["properties"] = properties
    return schema


def build_payload(frame: dict[str, object]) -> dict[str, object]:
    settings = object_map(frame["settings"])
    if settings != {"model": MODEL, "service_tier": SERVICE_TIER, "reasoning_effort": REASONING_EFFORT, "max_output_tokens": OUTPUT_TOKEN_LIMIT}:
        raise ValueError("Model settings differ from frozen contract")
    content = {key: value for key, value in frame.items() if key not in {"settings", "instructions", "reply_contract"}}
    return {"model": MODEL, "instructions": text_value(frame["instructions"]),
            "input": write_json(content).decode(), "reasoning": {"effort": REASONING_EFFORT},
            "text": {"format": {"type": "json_schema", "name": "interaction_reply", "strict": True, "schema": strict_schema(frame)}},
            "max_output_tokens": OUTPUT_TOKEN_LIMIT, "service_tier": SERVICE_TIER,
            "store": False, "stream": False, "truncation": "disabled"}


def count_payload(payload: dict[str, object]) -> dict[str, object]:
    return {name: deepcopy(payload[name]) for name in COUNT_FIELDS}


def digest(value: object) -> str:
    return hashlib.sha256(write_json(value)).hexdigest()


def nonnegative_integer(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Invalid usage/count integer")
    return value


@dataclass(frozen=True)
class NetworkAuthorization:
    manifest_sha256: str
    cap_pico_usd: int
    destination: str
    confirmed_payload: bool


class SdkGateway:
    def __init__(self, client: object) -> None:
        # The client is an official OpenAI SDK object; tests inject its MockTransport.
        self.client = client

    def close(self) -> None:
        from openai import OpenAI
        cast(OpenAI, self.client).close()

    def count(self, payload: dict[str, object]) -> dict[str, object]:
        from openai import OpenAI
        from openai.types.responses.input_token_count_params import InputTokenCountParams
        result = cast(OpenAI, self.client).responses.input_tokens.count(**cast(InputTokenCountParams, payload))
        return object_map(result.to_dict())

    def create(self, payload: dict[str, object]) -> dict[str, object]:
        from openai import OpenAI
        from openai.types.responses.response_create_params import ResponseCreateParamsNonStreaming
        result = cast(OpenAI, self.client).responses.create(**cast(ResponseCreateParamsNonStreaming, payload))
        return object_map(result.to_dict())


def open_network_gateway(manifest_sha256: str, cap: int, key_file: Path | None = None, authorization: NetworkAuthorization | None = None) -> SdkGateway:
    if authorization is None or not authorization.confirmed_payload or authorization.manifest_sha256 != manifest_sha256 or authorization.cap_pico_usd != cap or authorization.destination != API_BASE_URL:
        raise PermissionError("No new payload/destination/manifest/cap authorization; count and generation stay offline")
    if key_file is None:
        raise ValueError("Explicit authorized credential path required")
    from openai import OpenAI
    import httpx2
    credential_text = key_file.read_text().strip()
    if "OPENAI_API_KEY=" in credential_text:
        matches = [line.split("=", 1)[1].strip().strip("\"'") for line in credential_text.splitlines() if line.startswith("OPENAI_API_KEY=")]
        if len(matches) != 1 or not matches[0]: raise ValueError("Credential field missing or ambiguous")
        credential_text = matches[0]
    client = OpenAI(api_key=credential_text, base_url=API_BASE_URL,
                    max_retries=0, timeout=TIMEOUT_SECONDS,
                    http_client=httpx2.Client(trust_env=False, follow_redirects=False,
                                              transport=httpx2.HTTPTransport(retries=0)))
    return SdkGateway(client)


class BudgetedClient:
    def __init__(self, gateway: Gateway, ledger: RequestLedger, episode: str) -> None:
        self.gateway, self.ledger, self.episode = gateway, ledger, episode

    def generate(self, request: bytes) -> bytes:
        try:
            return self._generate(request)
        except ModelTerminalError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            self.ledger.halt("Invalid preflight, result or usage; retain unresolved call costs")
            raise RuntimeError("Invalid request or provider result") from error
        except BaseException:
            self.ledger.halt("Provider, preflight, accounting or persistence uncertainty; no new dispatch")
            raise

    def _send(
        self, operation: str, send: Callable[[dict[str, object]], dict[str, object]],
        payload: dict[str, object],
    ) -> dict[str, object]:
        try:
            return send(deepcopy(payload))
        except Exception as error:  # noqa: BLE001
            # Stop all workers on a provider exception, leaving the saved request reservation intact.
            self.ledger.halt(operation + " provider error (" + type(error).__name__ + ")")
            raise RuntimeError(operation + " request failed") from error

    def _generate(self, request: bytes) -> bytes:
        frame = read_json(request)
        turn = nonnegative_integer(frame["turn"])
        if not 1 <= turn <= MODEL_TURN_LIMIT:
            raise ValueError("Turn is outside the frozen call budget")
        payload = build_payload(frame)
        count_request = count_payload(payload)
        request_hash = digest(payload)
        self.ledger.prepare(self.episode, turn, request_hash, digest(count_request))
        count = nonnegative_integer(self._send("Token count", self.gateway.count, count_request)["input_tokens"])
        if count > INPUT_TOKEN_LIMIT:
            raise RuntimeError("Exact request exceeds input cap; no truncation or generation")
        self.ledger.counted(self.episode, turn, count)
        # Full reserve remains if create/usage parsing/storage raises or the process dies.
        self.ledger.dispatch(self.episode, turn)
        response = self._send("Generation", self.gateway.create, payload)
        receipt = {"request": payload, "count_request": count_request, "count_response": {"input_tokens": count}, "response": response}
        self.ledger.capture(self.episode, turn, receipt)
        status = response.get("status")
        provider_error = None
        if response.get("error") is not None:
            provider_error = "Provider reported a generation error"
        elif status not in ("completed", "incomplete"):
            provider_error = "Unexpected provider response status"
        if provider_error:
            self.ledger.halt(provider_error + "; shared dispatch stopped")
        usage = object_map(response["usage"])
        incoming = nonnegative_integer(usage["input_tokens"])
        outgoing = nonnegative_integer(usage["output_tokens"])
        if nonnegative_integer(usage["total_tokens"]) != incoming + outgoing:
            raise RuntimeError("Usage total differs; keep reserve")
        response_id = text_value(response["id"])
        if not response_id or not re.fullmatch(re.escape(MODEL) + r"(?:-\d{4}-\d{2}-\d{2})?", text_value(response["model"])) or response.get("service_tier") != SERVICE_TIER:
            raise RuntimeError("Response identity/model/tier differs; keep reserve")
        self.ledger.settle(self.episode, turn, request_hash, response_id, incoming, outgoing,
                           receipt)
        if incoming != count or incoming > INPUT_TOKEN_LIMIT or outgoing > OUTPUT_TOKEN_LIMIT:
            raise RuntimeError("Actual usage differs from preflight/caps; stop after recording cost")
        if provider_error:
            raise RuntimeError(provider_error)
        if status == "incomplete":
            reason = object_map(response.get("incomplete_details")).get("reason")
            if reason in {"max_output_tokens", "content_filter"}:
                raise ModelTerminalError("model_incomplete")
        if status != "completed":
            self.ledger.halt("Unexpected provider response status; shared dispatch stopped")
            raise RuntimeError("Unexpected provider response status")
        texts: list[str] = []
        for raw in object_list(response["output"]):
            item = object_map(raw)
            if item.get("type") == "reasoning":
                continue
            if item.get("type") == "message" and item.get("role") == "assistant" and item.get("status") == "completed" and item.get("phase") == "commentary":
                continue
            if item.get("type") != "message" or item.get("role") != "assistant" or item.get("phase") not in (None, "final_answer") or item.get("status") != "completed":
                raise ModelTerminalError("unexpected_output_item")
            for raw_part in object_list(item["content"]):
                part = object_map(raw_part)
                if part.get("type") == "refusal":
                    raise ModelTerminalError("model_refusal")
                if part.get("type") != "output_text":
                    raise ModelTerminalError("unexpected_message_part")
                texts.append(text_value(part["text"]))
        if len(texts) != 1 or not texts[0].strip():
            raise ModelTerminalError("missing_or_multiple_final_json")
        return texts[0].encode()
