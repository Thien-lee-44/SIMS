"""Opt-in stateless Modal Chat Completions transport (ADR 0004).

No endpoint/model discovery, credential lookup or runtime registration occurs here.
Wire references: https://modal.com/docs/guide/endpoints and the OpenAI Chat API.
Installation and any new experimental factors remain application-owned choices.
"""

import asyncio
import ipaddress
import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, NoReturn, cast

import httpx
import rfc8785
from pydantic import BaseModel, ConfigDict, JsonValue, SecretStr, TypeAdapter, ValidationError

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import (
    InvalidJsonError,
    find_json_value_problem,
    strict_json_loads,
)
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
from incident_platform.inference.openai_responses import _schema_refs
from incident_platform.inference.port import (
    AdapterResponseRejected,
    InferenceRequestError,
    ProviderError,
)
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tracing.model import ToolContract

CODEC_VERSION = "modal-chat-stateless-r2"
OutputTokenField = Literal["max_tokens", "max_completion_tokens"]
EndpointKind = Literal["service_root", "api_base"]
TransportSecurity = Literal["https", "loopback_http"]
ReasoningEffort = Literal["high"]


class ModalChatLimits(BaseModel):
    """Explicit transport bounds; no research defaults or provider capabilities."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    max_request_bytes: PositiveInt
    max_response_bytes: PositiveInt
    max_output_tokens: PositiveInt
    max_timeout_ms: PositiveInt


@dataclass(frozen=True)
class _Payload:
    request: InferenceRequest
    raw: bytes
    aliases: Mapping[str, ToolDeclaration]
    allowed_resolved_models: tuple[str, ...]


def _is_local_host(host: str) -> bool:
    """Accept the reserved localhost name or a literal loopback IP, never other DNS names."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _invalid(*location: str | int) -> NoReturn:
    raise InferenceRequestError((ContractViolation(
        "INVALID_REQUEST", location, "request cannot be represented by the Modal Chat adapter",
    ),)) from None


class ModalChatAdapter:
    """One explicitly installed endpoint/model; never selected by model content.

    Requests retain their original system/user envelopes, including any explicit
    within-run tool transcript. This does not reuse local native tokenizer rendering
    or fabricate provider conversation/call IDs. Central owners execute tool proposals.
    """

    provider = "modal"

    def __init__(
        self, *, endpoint_url: str, allowed_endpoint_urls: tuple[str, ...],
        api_key: SecretStr, model: ModelIdentity, output_token_field: OutputTokenField,
        allowed_resolved_model_ids: tuple[str, ...],
        registry: ToolRegistry, catalog: tuple[ToolDeclaration, ...], limits: ModalChatLimits,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        endpoint_kind: EndpointKind = "service_root",
        transport_security: TransportSecurity = "https",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if type(cast(object, endpoint_kind)) is not str or endpoint_kind not in ("service_root", "api_base"):
            raise ValueError("an explicit supported endpoint kind is required")
        if (
            type(cast(object, transport_security)) is not str
            or transport_security not in ("https", "loopback_http")
        ):
            raise ValueError("an explicit supported transport security mode is required")
        try:
            url = httpx.URL(endpoint_url)
            secure_transport = url.scheme == "https" and transport_security == "https"
            loopback_transport = (
                url.scheme == "http"
                and transport_security == "loopback_http"
                and _is_local_host(url.host)
            )
            if (
                endpoint_url not in allowed_endpoint_urls
                or str(url) != endpoint_url or not (secure_transport or loopback_transport)
                or not url.host
                or url.userinfo or url.query or url.fragment
                or endpoint_url.endswith("/")
                or (endpoint_kind == "api_base" and not endpoint_url.endswith("/v1"))
            ):
                raise ValueError("invalid endpoint")
        except (httpx.InvalidURL, ValueError):
            raise ValueError(
                "an exact allowlisted HTTPS or explicitly enabled loopback HTTP endpoint URL "
                "is required"
            ) from None
        if not isinstance(api_key, SecretStr):
            raise TypeError("an explicit secret credential is required")
        key = api_key.get_secret_value()
        if not key or any(ord(c) < 33 or ord(c) > 126 for c in key):
            raise ValueError("credential format is invalid")
        selected = ModelIdentity.model_validate(source_snapshot(model))
        if selected.provider != self.provider or selected.revision is not None:
            raise ValueError("Modal Chat requires an explicitly selected unpinned model identity")
        if not allowed_resolved_model_ids or len(set(allowed_resolved_model_ids)) != len(allowed_resolved_model_ids):
            raise ValueError("distinct explicitly allowed resolved model identities are required")
        for model_id in allowed_resolved_model_ids:
            ModelIdentity.model_validate(selected.model_dump() | {"model_id": model_id})
        if output_token_field not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("an explicit supported Chat output-token field is required")
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise TypeError("thinking control must be an explicit bool or omitted")
        if reasoning_effort is not None and (type(cast(object, reasoning_effort)) is not str or reasoning_effort != "high"):
            raise ValueError("reasoning effort must be explicitly high or omitted")
        self._endpoint = endpoint_url + (
            "/chat/completions" if endpoint_kind == "api_base" else "/v1/chat/completions"
        )
        self._key, self._model, self._output_field = api_key, selected, output_token_field
        # None submits no mode choice; an explicit bool is requested, not attested.
        self._enable_thinking = enable_thinking
        self._reasoning_effort = reasoning_effort
        self._transport_security = transport_security
        self._resolved_models = tuple(allowed_resolved_model_ids)
        self._registry, self._transport = registry, transport
        self._limits = ModalChatLimits.model_validate(source_snapshot(limits))
        self._catalog = tuple(ToolDeclaration.model_validate(source_snapshot(t)) for t in catalog)
        if len({t.name for t in self._catalog}) != len(self._catalog):
            raise ValueError("distinct installed tool declarations are required")
        self._tools(self._catalog)

    def _tools(
        self, declarations: tuple[ToolDeclaration, ...],
    ) -> tuple[list[dict[str, object]], dict[str, ToolDeclaration]]:
        tools: list[dict[str, object]] = []
        aliases: dict[str, ToolDeclaration] = {}
        for index, declaration in enumerate(sorted(declarations, key=lambda d: (d.name, d.version))):
            definition = self._registry.resolve(declaration)
            if definition is None:
                _invalid("allowed_tools", index)
            try:
                resolved = ToolDeclaration.model_validate(source_snapshot(definition.declaration))
                ToolContract.model_validate(source_snapshot(definition.input_contract))
                ToolContract.model_validate(source_snapshot(definition.output_contract))
                schema = definition.input_type.model_json_schema(mode="validation")
                if (resolved != declaration or definition.effects != "read-only"
                    or not isinstance(schema, dict) or schema.get("type") != "object"
                    or find_json_value_problem(schema) is not None):
                    _invalid("allowed_tools", index)
                # Shared stateless function-schema validation only; no Responses
                # request, HTTP client, credentials or protocol mapping is reused.
                _schema_refs(schema, schema)
            except (InferenceRequestError, ValidationError, ValueError, TypeError, AttributeError, RecursionError):
                _invalid("allowed_tools", index)
            alias = f"tool_{index}"
            aliases[alias] = resolved
            tools.append({"type": "function", "function": {
                "name": alias, "description": f"{resolved.name} version {resolved.version}",
                "parameters": schema, "strict": False,
            }})
        return tools, aliases

    def transport_identity(
        self, settings: GenerationSettings, allowed_tools: tuple[ToolDeclaration, ...] = (),
    ) -> dict[str, JsonValue]:
        """Identity for a future explicit freeze; neither edits nor selects a plan."""
        settings = GenerationSettings.model_validate(source_snapshot(settings))
        if any(tool not in self._catalog for tool in allowed_tools):
            _invalid("allowed_tools")
        tools, aliases = self._tools(self._catalog)
        return TypeAdapter(dict[str, JsonValue]).validate_python({
            "codec": CODEC_VERSION, "endpoint": self._endpoint,
            "model": self._model.model_dump(mode="json"),
            "allowed_resolved_model_ids": sorted(self._resolved_models),
            "output_token_field": self._output_field,
            "transport_security": self._transport_security,
            "reasoning_effort": self._reasoning_effort,
            "chat_template_kwargs": None if self._enable_thinking is None else {
                "enable_thinking": self._enable_thinking,
            },
            "limits": self._limits.model_dump(mode="json"),
            "settings": settings.model_dump(mode="json", exclude={"settings_version"}),
            "tools": tools,
            "aliases": {alias: value.model_dump(mode="json") for alias, value in aliases.items()},
            "stream": False, "store": False, "n": 1,
            "implementation_sha256": {
                "adapter": sha256(Path(__file__).read_bytes()).hexdigest(),
                "schema_validator": sha256(Path(__file__).with_name("openai_responses.py").read_bytes()).hexdigest(),
            },
        })

    def settings_version(
        self, settings: GenerationSettings, allowed_tools: tuple[ToolDeclaration, ...] = (),
    ) -> str:
        return "modal-chat-r1-sha256-" + sha256(rfc8785.dumps(
            self.transport_identity(settings, allowed_tools),
        )).hexdigest()

    def _payload(self, request: InferenceRequest) -> _Payload:
        try:
            checked = InferenceRequest.model_validate(source_snapshot(request))
        except (ValidationError, ValueError, TypeError, AttributeError):
            _invalid()
        settings = checked.settings
        if (
            checked.model != self._model or checked.timeout_ms > self._limits.max_timeout_ms
            or settings.max_output_tokens is None
            or settings.max_output_tokens > self._limits.max_output_tokens
            or (settings.temperature is not None and settings.temperature > 2)
            or settings.settings_version != self.settings_version(settings, checked.allowed_tools)
        ):
            _invalid()
        tools, full_aliases = self._tools(self._catalog)
        aliases = {alias: tool for alias, tool in full_aliases.items() if tool in checked.allowed_tools}
        tools = [tool for tool, alias in zip(tools, full_aliases, strict=True) if alias in aliases]
        document: dict[str, object] = {
            "model": checked.model.model_id,
            "messages": [message.model_dump(mode="json") for message in checked.messages],
            "stream": False, "store": False, "n": 1,
            self._output_field: settings.max_output_tokens,
        }
        for name in ("temperature", "top_p", "seed"):
            value = settings.requested(name)
            if value is not None:
                document[name] = value
        if tools:
            document["tools"] = tools
        if self._enable_thinking is not None:
            document["chat_template_kwargs"] = {"enable_thinking": self._enable_thinking}
        if self._reasoning_effort is not None:
            document["reasoning_effort"] = self._reasoning_effort
        raw = json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        if len(raw) > self._limits.max_request_bytes:
            _invalid()
        return _Payload(checked, raw, aliases, self._resolved_models)

    def input_size(self, request: InferenceRequest) -> int:
        payload = self._payload(request)
        return max(payload.request.input_size(), len(payload.raw.decode()))

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        payload = self._payload(request)
        try:
            # InferencePort owns its earlier deadline and cancellation recording.
            # This second deadline also bounds direct use of the adapter.
            async with asyncio.timeout(payload.request.timeout_ms / 1000):
                document = await self._send(payload.raw)
        except TimeoutError:
            raise ProviderError(provider_code="modal-transport-timeout", retryable=True) from None
        return _response(document, payload)

    async def _send(self, raw: bytes) -> object:
        try:
            # Per-call client prevents hidden cookies/conversation state across runs.
            async with httpx.AsyncClient(
                transport=self._transport, trust_env=False, follow_redirects=False, timeout=None,
            ) as client, client.stream(
                "POST", self._endpoint, content=raw,
                headers={"Authorization": f"Bearer {self._key.get_secret_value()}",
                         "Content-Type": "application/json", "Accept-Encoding": "identity"},
            ) as response:
                if not 200 <= response.status_code < 300:
                    raise ProviderError(
                        provider_code="modal-http-error",
                        retryable=response.status_code in (408, 429) or response.status_code >= 500,
                    )
                if response.headers.get("content-encoding", "identity").lower() not in ("identity", ""):
                    raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > self._limits.max_response_bytes:
                        raise AdapterResponseRejected("OUTPUT_TOO_LARGE")
                    body.extend(chunk)
        except httpx.HTTPError:
            raise ProviderError(provider_code="modal-transport-error", retryable=True) from None
        try:
            return strict_json_loads(bytes(body))
        except InvalidJsonError:
            raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE") from None


def _metadata(document: dict[str, object], request: InferenceRequest) -> AdapterResponse:
    model = ModelIdentity.model_validate({
        "provider": "modal", "model_id": document.get("model"),
        "revision": None, "revision_status": "unavailable",
    })
    usage = document.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise TypeError("invalid usage")

    def measurement(name: str) -> Measurement:
        value = usage.get(name) if isinstance(usage, dict) else None
        return Measurement.model_validate({"value": value, "availability": "reported", "reason": None}) if value is not None else Measurement.unavailable("not-reported-by-provider")

    # Chat does not define an effective-settings echo. An extension or submitted
    # parameter is not evidence that the server applied it.
    return AdapterResponse(
        resolved_model=model,
        effective_settings=tuple(EffectiveSetting(
            name=name, requested=request.settings.requested(name), effective=None,
            status="not_requested" if request.settings.requested(name) is None else "provider_managed",
            reason=None if request.settings.requested(name) is None else "not-reported-by-provider",
        ) for name in SETTING_NAMES),
        completion_text=None, tool_requests=(), finish_reason=None,
        usage=Usage(input_tokens=measurement("prompt_tokens"), output_tokens=measurement("completion_tokens"),
                    provider_latency_ms=Measurement.unavailable("not-reported-by-provider")),
    )


def _response(document: object, payload: _Payload) -> AdapterResponse:
    metadata: AdapterResponse | None = None
    try:
        if not isinstance(document, dict):
            raise TypeError("invalid response")
        metadata = _metadata(document, payload.request)
        maximum = payload.request.settings.max_output_tokens
        if metadata.usage.output_tokens.value is not None and maximum is not None and metadata.usage.output_tokens.value > maximum:
            raise AdapterResponseRejected("OUTPUT_TOO_LARGE", metadata)
        choices = document.get("choices")
        if (document.get("object") != "chat.completion" or document.get("error") is not None
            or metadata.resolved_model.model_id not in payload.allowed_resolved_models
            or not isinstance(choices, list) or len(choices) != 1):
            raise ValueError("invalid completion")
        choice = choices[0]
        if not isinstance(choice, dict) or type(choice.get("index")) is not int or choice["index"] != 0:
            raise ValueError("invalid choice")
        message, finish = choice.get("message"), choice.get("finish_reason")
        if (not isinstance(message, dict) or message.get("role") != "assistant"
            or not isinstance(finish, str) or finish not in ("stop", "tool_calls") or message.get("refusal") is not None
            or message.get("audio") is not None or message.get("function_call") is not None):
            raise ValueError("unsupported completion")
        content, calls = message.get("content"), message.get("tool_calls", [])
        if content is not None and not isinstance(content, str):
            raise TypeError("invalid assistant text")
        if not isinstance(calls, list):
            raise TypeError("invalid tool calls")
        tools: list[ToolRequest] = []
        call_ids: set[str] = set()
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise ValueError("invalid tool call")
            call_id, function = call.get("id"), call.get("function")
            if not isinstance(call_id, str) or not call_id.strip() or call_id in call_ids or not isinstance(function, dict):
                raise ValueError("invalid tool identity")
            call_ids.add(call_id)
            alias = function.get("name")
            if not isinstance(alias, str) or alias not in payload.aliases:
                raise AdapterResponseRejected("UNREGISTERED_TOOL_REQUEST", metadata)
            declaration = payload.aliases[alias]
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                raise TypeError("invalid tool arguments")
            # Raw argument text is deliberately validated by the central executor.
            tools.append(ToolRequest(name=declaration.name, version=declaration.version,
                                     arguments_json=arguments))
        if (bool(tools) != (finish == "tool_calls")) or (not tools and (content is None or not content.strip())):
            raise ValueError("incomplete output")
        return AdapterResponse(
            resolved_model=metadata.resolved_model, effective_settings=metadata.effective_settings,
            completion_text=content, tool_requests=tuple(tools), finish_reason=finish, usage=metadata.usage,
        )
    except AdapterResponseRejected:
        raise
    except (ValidationError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", metadata) from None
