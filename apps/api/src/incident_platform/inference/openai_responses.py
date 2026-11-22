"""Opt-in stateless Responses HTTP protocol, not approval of a research model/run.

Wire mapping: https://developers.openai.com/api/reference/python/resources/responses/methods/create
Functions: https://developers.openai.com/api/docs/guides/function-calling
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import NoReturn

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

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
    InferenceRequest,
    Measurement,
    ModelIdentity,
    PositiveInt,
    ToolDeclaration,
    ToolRequest,
    Usage,
)
from incident_platform.inference.transport_diagnostics import (
    transport_extensions,
    transport_headers,
    transport_http_exception,
    transport_stage,
)
from incident_platform.inference.port import (
    AdapterResponseRejected,
    InferenceRequestError,
    OpenAIResponseRejectionSubtypeV1,
    ProviderError,
)
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tracing.model import ToolContract

_ENDPOINT = "https://api.openai.com/v1/responses"


class ResponsesHTTPLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    max_request_bytes: PositiveInt
    max_response_bytes: PositiveInt


@dataclass(frozen=True)
class _Payload:
    text: str
    aliases: Mapping[str, ToolDeclaration]
    required_tools: frozenset[str]


def _invalid_request(*location: str | int) -> NoReturn:
    raise InferenceRequestError(
        (
            ContractViolation(
                "INVALID_REQUEST",
                location,
                "request cannot be represented by this Responses adapter",
            ),
        )
    ) from None


def _schema_refs(value: object, root: Mapping[str, object]) -> None:
    """Check schema locations, without interpreting property names or enum data as schemas."""
    if isinstance(value, bool):
        return
    if not isinstance(value, dict):
        _invalid_request("allowed_tools")
    # Only local JSON-pointer references have a context-independent meaning here.
    if any(key in value for key in ("$id", "$anchor", "$dynamicRef", "$recursiveRef")):
        _invalid_request("allowed_tools")
    if "$ref" in value:
        reference = value["$ref"]
        if not isinstance(reference, str) or not reference.startswith("#/"):
            _invalid_request("allowed_tools")
        selected: object = root
        for part in reference[2:].split("/"):
            if "~" in part.replace("~0", "").replace("~1", ""):
                _invalid_request("allowed_tools")
            name = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(selected, dict) or name not in selected:
                _invalid_request("allowed_tools")
            selected = selected[name]
        if not isinstance(selected, (dict, bool)):
            _invalid_request("allowed_tools")
    # Map, array and single-schema keywords emitted by Pydantic. Values of
    # description/default/examples/enum/const are data, never reference authority.
    for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
        if key in value:
            children = value[key]
            if not isinstance(children, dict):
                _invalid_request("allowed_tools")
            for child in children.values():
                _schema_refs(child, root)
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if key in value:
            children = value[key]
            if not isinstance(children, list):
                _invalid_request("allowed_tools")
            for child in children:
                _schema_refs(child, root)
    for key in (
        "items",
        "additionalProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    ):
        if key in value:
            _schema_refs(value[key], root)


class OpenAIResponsesAdapter:
    """Own a credential-isolated HTTP client; no requests occur during construction."""

    provider = "openai"

    def __init__(
        self,
        *,
        api_key: SecretStr,
        registry: ToolRegistry,
        http_limits: ResponsesHTTPLimits,
        transport: httpx.AsyncBaseTransport | None = None,
        http_progress: Callable[[int | None], None] | None = None,
        parallel_tool_calls: bool | None = None,
        hidden_tool_names: frozenset[str] = frozenset(),
        source_tools_exhausted: Callable[[InferenceRequest], bool] | None = None,
        required_source_tools: Callable[[InferenceRequest], frozenset[str]] | None = None,
        terminal_json_object: bool = False,
        no_tools_json_object: Callable[[InferenceRequest], bool] | None = None,
    ) -> None:
        if not isinstance(api_key, SecretStr):
            raise TypeError("an explicit secret API key is required")
        key = api_key.get_secret_value()
        if not key or any(ord(c) < 33 or ord(c) > 126 for c in key):
            raise ValueError("API key format is invalid")
        self._key, self._registry = api_key, registry
        self._limits = ResponsesHTTPLimits.model_validate(source_snapshot(http_limits))
        # A new client per call prevents response cookies/auth/history affecting
        # another call, including concurrent runs. The supplied transport is a
        # test/application dependency, never selected from request content.
        self._transport = transport
        self._http_progress = http_progress
        self._parallel_tool_calls = parallel_tool_calls
        self._hidden_tool_names = hidden_tool_names
        self._source_tools_exhausted = source_tools_exhausted
        self._required_source_tools = required_source_tools
        self._terminal_json_object = terminal_json_object
        self._no_tools_json_object = no_tools_json_object

    def _payload(self, request: InferenceRequest) -> _Payload:
        try:
            checked = InferenceRequest.model_validate(source_snapshot(request))
        except (ValidationError, ValueError, AttributeError, TypeError):
            _invalid_request()
        if checked.model.provider != self.provider or checked.model.revision is not None:
            _invalid_request("model")
        settings = checked.settings
        if settings.temperature is not None and settings.temperature > 2:
            _invalid_request("settings", "temperature")
        if settings.max_output_tokens is not None and settings.max_output_tokens < 16:
            _invalid_request("settings", "max_output_tokens")
        aliases: dict[str, ToolDeclaration] = {}
        tools: list[dict[str, object]] = []
        for index, declaration in enumerate(
            sorted(checked.allowed_tools, key=lambda t: (t.name, t.version))
        ):
            definition = self._registry.resolve(declaration)
            if definition is None:
                _invalid_request("allowed_tools", index)
            try:
                resolved = ToolDeclaration.model_validate(source_snapshot(definition.declaration))
                ToolContract.model_validate(source_snapshot(definition.input_contract))
                ToolContract.model_validate(source_snapshot(definition.output_contract))
                schema = definition.input_type.model_json_schema(mode="validation")
                if resolved != declaration or definition.effects != "read-only":
                    _invalid_request("allowed_tools", index)
                if (
                    not isinstance(schema, dict)
                    or schema.get("type") != "object"
                    or find_json_value_problem(schema) is not None
                ):
                    _invalid_request("allowed_tools", index)
                _schema_refs(schema, schema)
            except (ValidationError, ValueError, AttributeError, TypeError, RecursionError):
                _invalid_request("allowed_tools", index)
            # Preserve canonical alias positions without permitting unadvertised calls.
            if resolved.name in self._hidden_tool_names:
                continue
            alias = f"tool_{index}"
            aliases[alias] = resolved
            tools.append(
                {
                    "type": "function",
                    "name": alias,
                    "parameters": schema,
                    "strict": False,
                    "description": f"{resolved.name} version {resolved.version}",
                }
            )
        payload: dict[str, object] = {
            "model": checked.model.model_id,
            "input": [
                {"role": message.role, "content": message.content} for message in checked.messages
            ],
            "store": False,
            "stream": False,
            "background": False,
        }
        required_tools: frozenset[str] = frozenset()
        if tools:
            payload["tools"] = tools
            if self._parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = self._parallel_tool_calls
            # The installed owner chooses from its frozen round budget, never
            # from provider output. Keep the actual frozen tool definitions.
            if self._source_tools_exhausted is not None and self._source_tools_exhausted(checked):
                payload["tool_choice"] = "none"
                if self._terminal_json_object and checked.context.role is None:
                    payload["text"] = {"format": {"type": "json_object"}}
            elif self._required_source_tools is not None:
                requested = self._required_source_tools(checked)
                if requested:
                    available = {alias: declaration.name for alias, declaration in aliases.items()
                                 if declaration.name in requested}
                    required_tools = frozenset(available.values())
                    if "source.sop.evaluate" not in required_tools:
                        _invalid_request("allowed_tools")
                    selections = [{"type": "function", "name": alias} for alias in available]
                    payload["tool_choice"] = selections[0] if len(selections) == 1 else {
                        "type": "allowed_tools", "mode": "required", "tools": selections,
                    }
        elif not checked.allowed_tools and self._no_tools_json_object is not None and self._no_tools_json_object(checked):
            payload["text"] = {"format": {"type": "json_object"}}
        for name in ("temperature", "top_p", "max_output_tokens"):
            value = getattr(settings, name)
            if value is not None:
                payload[name] = value
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if len(text.encode("utf-8")) > self._limits.max_request_bytes:
            _invalid_request()
        return _Payload(text, aliases, required_tools)

    def input_size(self, request: InferenceRequest) -> int:
        payload = self._payload(request)
        return max(request.input_size(), len(payload.text))

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        transport_stage("adapter_started")
        payload = self._payload(request)
        transport_stage("await_transport")
        if self._http_progress is not None:
            self._http_progress(None)
        try:
            async with (
                httpx.AsyncClient(
                    transport=self._transport,
                    trust_env=False,
                    follow_redirects=False,
                    timeout=None,
                ) as client,
                client.stream(
                    "POST",
                    _ENDPOINT,
                    content=payload.text.encode("utf-8"),
                    extensions=transport_extensions(),
                    headers={
                        "Authorization": f"Bearer {self._key.get_secret_value()}",
                        "Content-Type": "application/json",
                        "Accept-Encoding": "identity",
                    },
                ) as response,
            ):
                transport_headers(response.status_code)
                if self._http_progress is not None:
                    self._http_progress(response.status_code)
                if not 200 <= response.status_code < 300:
                    code = (
                        "openai-rate-limit"
                        if response.status_code == 429
                        else "openai-server-error"
                        if response.status_code >= 500
                        else "openai-http-error"
                    )
                    raise ProviderError(
                        provider_code=code,
                        retryable=response.status_code in (408, 429) or response.status_code >= 500,
                    )
                if response.headers.get("content-encoding", "identity").lower() not in (
                    "identity",
                    "",
                ):
                    raise AdapterResponseRejected(
                        "INVALID_ADAPTER_RESPONSE", rejection_subtype="response_envelope_invalid",
                    )
                transport_stage("read_response_body")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > self._limits.max_response_bytes:
                        raise AdapterResponseRejected("OUTPUT_TOO_LARGE")
                    body.extend(chunk)
        except httpx.HTTPError as error:
            transport_http_exception(error)
            raise ProviderError(provider_code="openai-transport-error", retryable=True) from None
        transport_stage("parse_response")
        try:
            document = strict_json_loads(bytes(body))
        except InvalidJsonError:
            raise AdapterResponseRejected(
                "INVALID_ADAPTER_RESPONSE", rejection_subtype="response_envelope_invalid",
            ) from None
        try:
            result = _response(document, request, payload.aliases)
        except AdapterResponseRejected as error:
            if error.code != "INVALID_ADAPTER_RESPONSE":
                raise
            raise AdapterResponseRejected(
                error.code, error.metadata, rejection_subtype=_response_rejection_subtype(document),
            ) from None
        if payload.required_tools and (
            len(result.tool_requests) != 1
            or result.tool_requests[0].name not in payload.required_tools
        ):
            assert isinstance(document, dict)
            raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", _metadata(document, request))
        if self._parallel_tool_calls is False and len(result.tool_requests) > 1:
            # Do not dispatch, truncate, or infer ownership for a response that
            # violates the frozen serial tool policy.
            assert isinstance(document, dict)
            raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", _metadata(document, request))
        return result


def _response_rejection_subtype(document: object) -> OpenAIResponseRejectionSubtypeV1:
    if not isinstance(document, dict) or document.get("object") != "response":
        return "response_envelope_invalid"
    if document.get("status") == "incomplete":
        details = document.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        if reason == "max_output_tokens":
            return "incomplete_max_output_tokens"
        if reason == "content_filter":
            return "incomplete_content_filter"
        return "incomplete_other"
    output = document.get("output")
    if document.get("status") == "completed" and isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "refusal" for part in content
            ):
                return "refusal"
    return "response_envelope_invalid"


def _metadata(document: dict[str, object], request: InferenceRequest) -> AdapterResponse | None:
    try:
        model = ModelIdentity.model_validate(
            {
                "provider": "openai",
                "model_id": document["model"],
                "revision": None,
                "revision_status": "unavailable",
            }
        )
        usage = document.get("usage")
        if usage is not None and not isinstance(usage, dict):
            raise TypeError("invalid usage")

        def measurement(name: str) -> Measurement:
            value = usage.get(name) if isinstance(usage, dict) else None
            return (
                Measurement.unavailable("not-reported-by-provider")
                if value is None
                else Measurement.model_validate(
                    {"value": value, "availability": "reported", "reason": None}
                )
            )

        settings = []
        for name in SETTING_NAMES:
            requested = request.settings.requested(name)
            observed = document.get(name)
            if name == "seed" and requested is not None:
                setting = EffectiveSetting(
                    name=name,
                    requested=requested,
                    effective=None,
                    status="unsupported",
                    reason="responses-seed-unsupported",
                )
            elif name == "seed" or observed is None:
                setting = EffectiveSetting(
                    name=name,
                    requested=requested,
                    effective=None,
                    status="not_requested" if requested is None else "provider_managed",
                    reason=None if requested is None else "not-reported-by-provider",
                )
            else:
                setting = EffectiveSetting.model_validate(
                    {
                        "name": name,
                        "requested": requested,
                        "effective": observed,
                        "status": "applied",
                        "reason": None,
                    }
                )
            settings.append(setting)
        return AdapterResponse(
            resolved_model=model,
            effective_settings=tuple(settings),
            completion_text=None,
            tool_requests=(),
            finish_reason=None,
            usage=Usage(
                input_tokens=measurement("input_tokens"),
                output_tokens=measurement("output_tokens"),
                provider_latency_ms=Measurement.unavailable("not-reported-by-provider"),
            ),
        )
    except (ValidationError, KeyError, TypeError, ValueError):
        return None


def _response(
    document: object, request: InferenceRequest, aliases: Mapping[str, ToolDeclaration]
) -> AdapterResponse:
    if not isinstance(document, dict):
        raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE")
    metadata = _metadata(document, request)
    if (
        document.get("object") != "response"
        or document.get("status") != "completed"
        or document.get("error") is not None
    ):
        raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", metadata)
    if metadata is None:
        raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE")
    output = document.get("output")
    if not isinstance(output, list) or not output:
        raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", metadata)
    text: list[str] = []
    tools: list[ToolRequest] = []
    try:
        for item in output:
            if not isinstance(item, dict):
                raise TypeError("invalid output")
            kind = item.get("type")
            if kind == "message":
                content = item.get("content")
                if (
                    item.get("role") != "assistant"
                    or item.get("status") != "completed"
                    or not isinstance(content, list)
                ):
                    raise ValueError("invalid message")
                for part in content:
                    if (
                        not isinstance(part, dict)
                        or part.get("type") != "output_text"
                        or not isinstance(part.get("text"), str)
                    ):
                        raise ValueError("unsupported output")
                    text.append(part["text"])
            elif kind == "function_call":
                alias = item.get("name")
                if not isinstance(alias, str) or alias not in aliases:
                    raise AdapterResponseRejected("UNREGISTERED_TOOL_REQUEST", metadata)
                if ("status" in item and item["status"] != "completed") or "version" in item:
                    raise ValueError("invalid function call")
                tool = aliases[alias]
                tools.append(
                    ToolRequest.model_validate(
                        {
                            "name": tool.name,
                            "version": tool.version,
                            "arguments_json": item["arguments"],
                        }
                    )
                )
            elif kind != "reasoning":
                raise ValueError("unsupported output")
        if not text and not tools:
            raise ValueError("no model output")
        return AdapterResponse(
            resolved_model=metadata.resolved_model,
            effective_settings=metadata.effective_settings,
            completion_text="".join(text) if text else None,
            tool_requests=tuple(tools),
            # Responses exposes lifecycle status, not a model stop/finish reason.
            finish_reason=None,
            usage=metadata.usage,
        )
    except (ValidationError, ValueError, TypeError, KeyError):
        raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", metadata) from None
