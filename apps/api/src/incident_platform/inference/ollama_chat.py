"""Opt-in, loopback-only Ollama chat adapter for the candidate Qwen3.5 profile.

Protocol: https://docs.ollama.com/api/chat
Model identity: https://docs.ollama.com/api/tags
Runtime identity: https://docs.ollama.com/api/version

Construction performs no I/O. Every invocation uses fresh stateless messages,
verifies the installed runtime/model profile, and performs no hidden retries.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Literal, NoReturn

import httpx
import rfc8785
from pydantic import BaseModel, ConfigDict, JsonValue, RootModel, ValidationError, model_validator

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.inference.model import (
    SETTING_NAMES,
    AdapterResponse,
    EffectiveSetting,
    GenerationSettings,
    InferenceRequest,
    Measurement,
    ModelIdentity,
    PositiveInt,
    ToolDeclaration,
    ToolRequest,
    Usage,
)
from incident_platform.inference.port import (
    AdapterResponseRejected,
    InferenceRequestError,
    ProviderError,
)
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tracing.model import ToolContract

PROVIDER = "ollama"
MODEL_NAME = "qwen3.5:9b-q4_K_M"
MODEL_DIGEST = "sha256:56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
OLLAMA_VERSION = "0.40.11"
ENDPOINT = "http://127.0.0.1:11434"
CODEC_VERSION = "ollama-qwen35-stateless-native-r1"


class OllamaControls(BaseModel):
    """Frozen local installation and per-call transport ceilings."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    num_ctx: PositiveInt
    max_input_chars: PositiveInt
    max_input_tokens: PositiveInt
    max_output_tokens: PositiveInt
    max_timeout_ms: PositiveInt
    max_request_bytes: PositiveInt
    max_response_bytes: PositiveInt

    @model_validator(mode="after")
    def _context_budget_fits(self) -> "OllamaControls":
        if self.max_input_tokens + self.max_output_tokens > self.num_ctx:
            raise ValueError("the input and output token ceilings must fit num_ctx")
        return self


CANDIDATE_CONTROLS = OllamaControls(
    num_ctx=32_768,
    max_input_chars=100_000,
    max_input_tokens=24_576,
    max_output_tokens=1_536,
    max_timeout_ms=120_000,
    max_request_bytes=262_144,
    max_response_bytes=131_072,
)

MODEL = ModelIdentity(
    provider=PROVIDER,
    model_id=MODEL_NAME,
    revision=MODEL_DIGEST,
    revision_status="pinned",
)


@dataclass(frozen=True)
class _Payload:
    checked: InferenceRequest
    raw: bytes
    aliases: Mapping[str, ToolDeclaration]
    definitions: Mapping[str, type[BaseModel]]


def _invalid(*location: str | int) -> NoReturn:
    raise InferenceRequestError(
        (
            ContractViolation(
                "INVALID_REQUEST",
                location,
                "request cannot be represented by the installed Ollama profile",
            ),
        )
    ) from None


def _reject(
    metadata: AdapterResponse | None = None,
    code: Literal[
        "INVALID_ADAPTER_RESPONSE", "OUTPUT_TOO_LARGE", "UNREGISTERED_TOOL_REQUEST"
    ] = "INVALID_ADAPTER_RESPONSE",
) -> NoReturn:
    raise AdapterResponseRejected(code, metadata) from None


def _scan_schema_references(value: object, root: Mapping[str, object]) -> None:
    """Find identity/reference keywords even below dialect-specific containers."""
    if isinstance(value, list):
        for child in value:
            _scan_schema_references(child, root)
        return
    if not isinstance(value, dict):
        return
    if any(key in value for key in ("$id", "$anchor", "$dynamicRef", "$recursiveRef")):
        _invalid("allowed_tools")
    if "$ref" in value:
        reference = value["$ref"]
        if not isinstance(reference, str) or not reference.startswith("#/"):
            _invalid("allowed_tools")
        selected: object = root
        for component in reference[2:].split("/"):
            if "~" in component.replace("~0", "").replace("~1", ""):
                _invalid("allowed_tools")
            name = component.replace("~1", "/").replace("~0", "~")
            if not isinstance(selected, dict) or name not in selected:
                _invalid("allowed_tools")
            selected = selected[name]
        if not isinstance(selected, (dict, bool)):
            _invalid("allowed_tools")
    for child in value.values():
        _scan_schema_references(child, root)


def _local_schema(value: object, root: Mapping[str, object] | None = None) -> None:
    """Reject any tool schema that could delegate resolution outside its own document."""
    if isinstance(value, bool):
        return
    if not isinstance(value, dict):
        _invalid("allowed_tools")
    if root is None:
        root = value
        _scan_schema_references(value, root)
    for key in ("properties", "$defs", "definitions", "patternProperties", "dependentSchemas"):
        if key in value:
            children = value[key]
            if not isinstance(children, dict):
                _invalid("allowed_tools")
            for child in children.values():
                _local_schema(child, root)
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if key in value:
            children = value[key]
            if not isinstance(children, list):
                _invalid("allowed_tools")
            for child in children:
                _local_schema(child, root)
    for key in (
        "items",
        "additionalProperties",
        "not",
        "if",
        "then",
        "else",
        "contains",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    ):
        if key in value:
            _local_schema(value[key], root)


class OllamaChatAdapter:
    """Pinned Qwen3.5/Ollama profile; install explicitly behind ``InferencePort``."""

    provider = PROVIDER

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        controls: OllamaControls = CANDIDATE_CONTROLS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        checked = OllamaControls.model_validate(source_snapshot(controls))
        if checked != CANDIDATE_CONTROLS:
            raise ValueError("controls do not match the candidate Ollama profile")
        self._registry = registry
        self._controls = checked
        self._transport = transport

    def _tools(
        self, declarations: tuple[ToolDeclaration, ...]
    ) -> tuple[
        list[dict[str, object]],
        dict[str, ToolDeclaration],
        dict[str, type[BaseModel]],
        list[dict[str, object]],
    ]:
        tools: list[dict[str, object]] = []
        aliases: dict[str, ToolDeclaration] = {}
        definitions: dict[str, type[BaseModel]] = {}
        identities: list[dict[str, object]] = []
        for index, declaration in enumerate(
            sorted(declarations, key=lambda item: (item.name, item.version))
        ):
            definition = self._registry.resolve(declaration)
            if definition is None:
                _invalid("allowed_tools", index)
            try:
                resolved = ToolDeclaration.model_validate(source_snapshot(definition.declaration))
                inputs = ToolContract.model_validate(source_snapshot(definition.input_contract))
                outputs = ToolContract.model_validate(source_snapshot(definition.output_contract))
                schema = definition.input_type.model_json_schema(mode="validation")
                if (
                    resolved != declaration
                    or definition.effects != "read-only"
                    or not isinstance(schema, dict)
                    or schema.get("type") != "object"
                ):
                    _invalid("allowed_tools", index)
                _local_schema(schema)
                alias = f"tool_{index}"
                aliases[alias] = resolved
                definitions[alias] = definition.input_type
                function = {
                    "name": alias,
                    "description": f"{resolved.name} version {resolved.version}",
                    "parameters": schema,
                }
                tools.append({"type": "function", "function": function})
                identities.append(
                    {
                        "declaration": resolved.model_dump(mode="json"),
                        "input": inputs.model_dump(mode="json"),
                        "output": outputs.model_dump(mode="json"),
                        "schema": schema,
                    }
                )
            except (ValidationError, ValueError, TypeError, AttributeError, RecursionError):
                _invalid("allowed_tools", index)
        return tools, aliases, definitions, identities

    def settings_version(
        self, settings: GenerationSettings, allowed_tools: tuple[ToolDeclaration, ...] = ()
    ) -> str:
        checked = GenerationSettings.model_validate(source_snapshot(settings))
        _, _, _, identities = self._tools(allowed_tools)
        return self._settings_version(checked, identities)

    def _settings_version(
        self, settings: GenerationSettings, identities: list[dict[str, object]]
    ) -> str:
        identity = RootModel[JsonValue].model_validate(
            {
                "codec": CODEC_VERSION,
                "endpoint": ENDPOINT,
                "ollama_version": OLLAMA_VERSION,
                "model": MODEL.model_dump(mode="json"),
                "format": None,
                "logprobs": False,
                "stream": False,
                "think": False,
                "keep_alive": 0,
                "controls": self._controls.model_dump(mode="json"),
                "tools": identities,
                "settings": settings.model_dump(mode="json", exclude={"settings_version"}),
            }
        )
        return "ollama-qwen35-r1-sha256-" + sha256(rfc8785.dumps(identity.root)).hexdigest()

    def _payload(self, request: InferenceRequest) -> _Payload:
        try:
            checked = InferenceRequest.model_validate(source_snapshot(request))
        except (ValidationError, ValueError, TypeError, AttributeError):
            _invalid()
        settings = checked.settings
        if (
            checked.model != MODEL
            or checked.timeout_ms > self._controls.max_timeout_ms
            or checked.input_size() > self._controls.max_input_chars
            or settings.temperature is None
            or settings.temperature > 2
            or settings.top_p is None
            or settings.seed is None
            or settings.max_output_tokens is None
            or settings.max_output_tokens > self._controls.max_output_tokens
        ):
            _invalid()
        tools, aliases, definitions, identities = self._tools(checked.allowed_tools)
        if settings.settings_version != self._settings_version(settings, identities):
            _invalid("settings", "settings_version")
        payload: dict[str, object] = {
            "model": MODEL_NAME,
            "messages": [
                {"role": message.role, "content": message.content} for message in checked.messages
            ],
            "stream": False,
            "think": False,
            "logprobs": False,
            "keep_alive": 0,
            "options": {
                "num_ctx": self._controls.num_ctx,
                "num_predict": settings.max_output_tokens,
                "temperature": settings.temperature,
                "top_p": settings.top_p,
                "seed": settings.seed,
            },
        }
        if tools:
            payload["tools"] = tools
        raw = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        if (
            len(raw) > self._controls.max_request_bytes
            or len(raw.decode("utf-8")) > self._controls.max_input_chars
        ):
            _invalid()
        return _Payload(checked, raw, aliases, definitions)

    def input_size(self, request: InferenceRequest) -> int:
        payload = self._payload(request)
        return max(payload.checked.input_size(), len(payload.raw.decode()))

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        payload = self._payload(request)
        async with httpx.AsyncClient(
            transport=self._transport,
            trust_env=False,
            follow_redirects=False,
            timeout=None,
        ) as client:
            version = await self._json(client, "GET", "/api/version")
            tags = await self._json(client, "GET", "/api/tags")
            show = await self._json(
                client,
                "POST",
                "/api/show",
                json.dumps(
                    {"model": MODEL_NAME, "verbose": False}, separators=(",", ":")
                ).encode(),
            )
            _verify_profile(version, tags, show)
            document = await self._json(client, "POST", "/api/chat", payload.raw)
            # A preflight alone permits a mutable tag to drift while the chat is
            # running. Recheck before releasing any untrusted completion. This is
            # detection, not proof of which manifest served the request; ADR 0051
            # keeps atomic model admission as a separate live-execution gate.
            version = await self._json(client, "GET", "/api/version")
            tags = await self._json(client, "GET", "/api/tags")
            show = await self._json(
                client,
                "POST",
                "/api/show",
                json.dumps(
                    {"model": MODEL_NAME, "verbose": False}, separators=(",", ":")
                ).encode(),
            )
            _verify_profile(version, tags, show)
        return _response(document, payload, self._controls)

    async def _json(
        self, client: httpx.AsyncClient, method: str, path: str, raw: bytes | None = None
    ) -> object:
        client.cookies.clear()
        headers = {"Accept-Encoding": "identity", "Accept": "application/json"}
        if raw is not None:
            if len(raw) > self._controls.max_request_bytes:
                _invalid()
            headers["Content-Type"] = "application/json"
        try:
            async with client.stream(
                method, ENDPOINT + path, content=raw, headers=headers
            ) as response:
                if response.headers.get("content-encoding", "identity").lower() not in (
                    "identity",
                    "",
                ):
                    raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > self._controls.max_response_bytes:
                        raise AdapterResponseRejected("OUTPUT_TOO_LARGE")
                    body.extend(chunk)
                if not 200 <= response.status_code < 300:
                    raise ProviderError(
                        provider_code="ollama-http-error",
                        retryable=response.status_code in (408, 429) or response.status_code >= 500,
                    )
        except httpx.HTTPError:
            raise ProviderError(provider_code="ollama-transport-error", retryable=True) from None
        try:
            return strict_json_loads(bytes(body))
        except InvalidJsonError:
            raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE") from None


def _verify_profile(version: object, tags: object, show: object) -> None:
    try:
        if not isinstance(version, dict) or version.get("version") != OLLAMA_VERSION:
            raise ValueError("runtime drift")
        if not isinstance(tags, dict) or not isinstance(tags.get("models"), list):
            raise TypeError("invalid tags")
        selected = [
            item
            for item in tags["models"]
            if isinstance(item, dict) and item.get("name") == MODEL_NAME
        ]
        if len(selected) != 1:
            raise ValueError("model alias drift")
        tagged = selected[0]
        details = tagged.get("details")
        if (
            tagged.get("digest") != MODEL_DIGEST.removeprefix("sha256:")
            or not isinstance(details, dict)
            or details.get("format") != "gguf"
            or details.get("family") != "qwen35"
            or details.get("parameter_size") != "9.0B"
            or details.get("quantization_level") != "Q4_K_M"
        ):
            raise ValueError("model identity drift")
        if not isinstance(show, dict):
            raise TypeError("invalid show response")
        capabilities = show.get("capabilities")
        thinking = show.get("thinking")
        shown_details = show.get("details")
        if (
            not isinstance(capabilities, list)
            or len(capabilities) != 4
            or set(capabilities) != {"completion", "vision", "tools", "thinking"}
            or not isinstance(thinking, dict)
            or thinking.get("default") is not True
            or thinking.get("values") != [False, True]
            or not isinstance(shown_details, dict)
            or shown_details.get("format") != "gguf"
            or shown_details.get("family") != "qwen35"
            or shown_details.get("parameter_size") != "9.0B"
            or shown_details.get("quantization_level") != "Q4_K_M"
        ):
            raise ValueError("model capability drift")
    except (TypeError, ValueError, AttributeError):
        raise ProviderError(provider_code="ollama-profile-drift", retryable=False) from None


def _measurement(document: Mapping[str, object], name: str) -> Measurement:
    if name not in document:
        return Measurement.unavailable("not-reported-by-provider")
    value = document[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("invalid provider measurement")
    return Measurement.reported(value)


def _response(document: object, payload: _Payload, controls: OllamaControls) -> AdapterResponse:
    metadata: AdapterResponse | None = None
    try:
        if not isinstance(document, dict):
            _reject()
        inputs = _measurement(document, "prompt_eval_count")
        cached_inputs = _measurement(document, "prompt_eval_cached_count")
        outputs = _measurement(document, "eval_count")
        duration = _measurement(document, "total_duration")
        for duration_name in ("load_duration", "prompt_eval_duration", "eval_duration"):
            _measurement(document, duration_name)
        requested_max = payload.checked.settings.max_output_tokens
        if requested_max is None:
            _reject()
        if cached_inputs.value is not None and inputs.value is None:
            _reject()
        if (
            (inputs.value is not None and inputs.value > controls.max_input_tokens)
            or (
                cached_inputs.value is not None
                and inputs.value is not None
                and cached_inputs.value > inputs.value
            )
            or (outputs.value is not None and outputs.value > requested_max)
            or (
                inputs.value is not None
                and outputs.value is not None
                and inputs.value + outputs.value > controls.num_ctx
            )
        ):
            _reject(code="OUTPUT_TOO_LARGE")
        latency = (
            Measurement.unavailable("not-reported-by-provider")
            if duration.value is None
            else Measurement.reported((duration.value + 500_000) // 1_000_000)
        )
        metadata = AdapterResponse(
            resolved_model=MODEL,
            effective_settings=tuple(
                EffectiveSetting(
                    name=name,
                    requested=payload.checked.settings.requested(name),
                    effective=None,
                    status="provider_managed",
                    reason="not-reported-by-ollama",
                )
                for name in SETTING_NAMES
            ),
            completion_text=None,
            tool_requests=(),
            finish_reason=None,
            usage=Usage(
                input_tokens=inputs,
                output_tokens=outputs,
                provider_latency_ms=latency,
            ),
        )
        allowed = {
            "model",
            "created_at",
            "message",
            "done",
            "done_reason",
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_cached_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration",
        }
        created_at = document.get("created_at")
        if not isinstance(created_at, str) or not created_at:
            _reject(metadata)
        parsed_at = datetime.fromisoformat(created_at)
        if parsed_at.tzinfo is None or parsed_at.utcoffset() is None:
            _reject(metadata)
        if (
            set(document) - allowed
            or document.get("model") != MODEL_NAME
            or document.get("done") is not True
            or document.get("done_reason") not in ("stop", "length")
        ):
            _reject(metadata)
        message = document.get("message")
        if not isinstance(message, dict) or set(message) - {
            "role",
            "content",
            "thinking",
            "images",
            "tool_calls",
        }:
            _reject(metadata)
        content = message.get("content")
        if (
            message.get("role") != "assistant"
            or not isinstance(content, str)
            or message.get("thinking", "") != ""
            or message.get("images", []) != []
        ):
            _reject(metadata)
        calls = message.get("tool_calls", [])
        if not isinstance(calls, list):
            _reject(metadata)
        tools: list[ToolRequest] = []
        for call in calls:
            if not isinstance(call, dict) or set(call) != {"function"}:
                _reject(metadata)
            function = call["function"]
            if (
                not isinstance(function, dict)
                or set(function) != {"name", "arguments"}
                or not isinstance(function.get("name"), str)
            ):
                _reject(metadata)
            alias = function["name"]
            if alias not in payload.aliases:
                raise AdapterResponseRejected("UNREGISTERED_TOOL_REQUEST", metadata)
            arguments = function["arguments"]
            if not isinstance(arguments, dict):
                _reject(metadata)
            payload.definitions[alias].model_validate(arguments)
            declaration = payload.aliases[alias]
            tools.append(
                ToolRequest(
                    name=declaration.name,
                    version=declaration.version,
                    arguments_json=json.dumps(
                        arguments,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                )
            )
        if not content and not tools:
            _reject(metadata)
        return metadata.model_copy(
            update={
                "completion_text": content if content else None,
                "tool_requests": tuple(tools),
                "finish_reason": document["done_reason"],
            }
        )
    except AdapterResponseRejected:
        raise
    except (ValidationError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        _reject(metadata)
