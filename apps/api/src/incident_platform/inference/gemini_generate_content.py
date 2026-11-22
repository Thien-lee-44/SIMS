"""Opt-in stateless Gemini REST adapter; no benchmark or free-quota approval.

Protocol/usage: https://ai.google.dev/api/generate-content
Signatures: https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures
Only fresh system/user text and application-owned function declarations are sent.
Native function history, caches, remote tools and automatic retries are not supported.
"""

import asyncio
import json
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, NoReturn

import httpx
import rfc8785
from pydantic import BaseModel, ConfigDict, JsonValue, RootModel, SecretStr, ValidationError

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

# Retained for existing consumers and their original settings fingerprints.
MODEL = "gemini-3.5-flash-lite"
_GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
ENDPOINT = f"{_GEMINI_MODELS_URL}/{MODEL}:generateContent"
_MODEL_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)


def validate_gemini_model_id(model_id: str) -> str:
    if _MODEL_SEGMENT.fullmatch(model_id) is None:
        raise ValueError("Gemini model ID must be a single URL segment without models/")
    return model_id


class GeminiControls(BaseModel):
    """Explicit transport controls, fingerprinted rather than silently defaulted."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    thinking_level: Literal["minimal", "low", "medium", "high"] | None
    max_request_bytes: PositiveInt
    max_response_bytes: PositiveInt


@dataclass(frozen=True)
class GeminiHTTPObservation:
    """Internal evidence only, not an exported artifact or authority/approval.

    Bytes are HTTP entity bodies, not transfer framing or TLS wire captures.
    Bytes may contain sensitive application data. The installed sink owns secure
    retention. No credential/header or hidden cross-call history is included.
    A missing response means transport/cancellation prevented a complete bounded read.
    """

    call_id: str
    inference_request_bytes: bytes
    request_bytes: bytes
    response_bytes: bytes | None
    status_code: int | None
    cleanup_status: Literal["idle", "pending", "failed"]


def _invalid(*location: str | int) -> NoReturn:
    raise InferenceRequestError(
        (
            ContractViolation(
                "INVALID_REQUEST", location, "request cannot be represented by this Gemini adapter"
            ),
        )
    ) from None


def _reject(metadata: AdapterResponse | None = None) -> NoReturn:
    raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", metadata) from None


def _local_schema(value: object, root: Mapping[str, object] | None = None) -> None:
    """Never let provider-side schema resolution fetch external resources."""
    if isinstance(value, bool):
        return
    if not isinstance(value, dict):
        _invalid("allowed_tools")
    if root is None:
        root = value
    if any(k in value for k in ("$id", "$anchor", "$dynamicRef", "$recursiveRef")):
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


class GeminiGenerateContentAdapter:
    """Install explicitly, then bind settings_version(settings, allowed_tools).

    Does not enroll a benchmark or select a campaign budget. Model aliases and
    requested settings are not pinned weights or observed applied settings.
    Text output is not provider-validated application JSON. Callers retain their
    ordinary output parser/validator; this adapter never installs an assessor.
    """

    provider = "google-gemini"

    def __init__(
        self,
        *,
        api_key: SecretStr,
        registry: ToolRegistry,
        controls: GeminiControls,
        model_id: str = MODEL,
        frozen_settings: GenerationSettings | None = None,
        expected_resolved_model_id: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        observe: Callable[[GeminiHTTPObservation], None] | None = None,
    ) -> None:
        if not isinstance(api_key, SecretStr):
            raise TypeError("an explicit secret API key is required")
        key = api_key.get_secret_value()
        if not key or any(ord(c) < 33 or ord(c) > 126 for c in key):
            raise ValueError("API key format is invalid")
        self._model_id = validate_gemini_model_id(model_id)
        self._expected_resolved_model_id = (
            validate_gemini_model_id(expected_resolved_model_id)
            if expected_resolved_model_id is not None else None
        )
        self._key = api_key
        self._endpoint = f"{_GEMINI_MODELS_URL}/{model_id}:generateContent"
        self._frozen_settings = (GenerationSettings.model_validate(source_snapshot(frozen_settings))
                                 if frozen_settings is not None else None)
        self._registry = registry
        self._controls = GeminiControls.model_validate(source_snapshot(controls))
        self._transport, self._observe = transport, observe
        self._cleanups: set[asyncio.Task[None]] = set()
        self._cleanup_failed = False

    @property
    def cleanup_status(self) -> Literal["idle", "pending", "failed"]:
        """Local resource lifetime only; never evidence of remote cancellation."""
        if self._cleanup_failed:
            return "failed"
        return "pending" if self._cleanups else "idle"

    def _cleanup_done(self, task: asyncio.Task[None]) -> None:
        self._cleanups.discard(task)
        if task.cancelled() or task.exception() is not None:
            self._cleanup_failed = True

    async def _release(self, response: httpx.Response | None, client: httpx.AsyncClient) -> None:
        original_error = sys.exception()
        cleanup = asyncio.create_task(_close_resources(response, client))
        self._cleanups.add(cleanup)
        cleanup.add_done_callback(self._cleanup_done)
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            if not cleanup.cancelled():
                raise  # Caller cancellation never cancels the shielded cleanup.
            if original_error is None:
                raise ProviderError(
                    provider_code="gemini-local-cleanup-cancelled", retryable=False
                ) from None
            original_error.add_note("gemini-local-cleanup-cancelled")
        except ProviderError:
            if original_error is None:
                raise
            original_error.add_note("gemini-local-cleanup-failed")

    def _tools(
        self, declarations: tuple[ToolDeclaration, ...]
    ) -> tuple[list[dict[str, object]], dict[str, ToolDeclaration], list[dict[str, object]]]:
        functions: list[dict[str, object]] = []
        aliases: dict[str, ToolDeclaration] = {}
        identities: list[dict[str, object]] = []
        for index, declaration in enumerate(
            sorted(declarations, key=lambda t: (t.name, t.version))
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
                    or schema.get("type") != "object"
                ):
                    _invalid("allowed_tools", index)
                _local_schema(schema)
                # Keep constraints verbatim; the ordinary executor still validates
                # arguments. Sending JSON Schema is not proof of provider enforcement.
                alias = f"tool_{index}"
                aliases[alias] = resolved
                functions.append(
                    {
                        "name": alias,
                        "description": f"{resolved.name} version {resolved.version}",
                        "parametersJsonSchema": schema,
                    }
                )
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
        return functions, aliases, identities

    def settings_version(
        self, settings: GenerationSettings, allowed_tools: tuple[ToolDeclaration, ...] = ()
    ) -> str:
        """Content-addressed installation identity; excludes only its own digest."""
        checked = GenerationSettings.model_validate(source_snapshot(settings))
        _, _, identities = self._tools(allowed_tools)
        return self._settings_version(checked, identities)

    def _settings_version(
        self, checked: GenerationSettings, identities: list[dict[str, object]]
    ) -> str:
        identity = RootModel[JsonValue].model_validate(
            {
                "codec": "gemini-stateless-native-r1",
                "endpoint": self._endpoint,
                "model": self._model_id,
                "controls": self._controls.model_dump(mode="json"),
                "tools": identities,
                "settings": checked.model_dump(mode="json", exclude={"settings_version"}),
            }
        )
        return "gemini-" + sha256(rfc8785.dumps(identity.root)).hexdigest()

    def _payload(
        self, request: InferenceRequest
    ) -> tuple[InferenceRequest, bytes, dict[str, ToolDeclaration]]:
        try:
            checked = InferenceRequest.model_validate(source_snapshot(request))
        except (ValueError, TypeError, AttributeError):
            _invalid()
        if (
            checked.model.provider != self.provider
            or checked.model.model_id != self._model_id
            or checked.model.revision is not None
        ):
            _invalid("model")
        settings = checked.settings
        if (
            settings.max_output_tokens is None
            or settings.max_output_tokens > 65536
            or (settings.temperature is not None and settings.temperature > 2)
        ):
            _invalid("settings")
        functions, aliases, identities = self._tools(checked.allowed_tools)
        if self._frozen_settings is not None:
            # DEV30 binds one exact settings object and tool catalog in its plan,
            # including calls that intentionally expose no tools (the verifier).
            if settings != self._frozen_settings:
                _invalid("settings")
        elif settings.settings_version != self._settings_version(settings, identities):
            _invalid("settings", "settings_version")
        # Preserve message boundaries and content exactly. Interleaved system text
        # cannot be relocated honestly; reject it instead of rewriting the prompt.
        systems: list[dict[str, str]] = []
        users: list[dict[str, object]] = []
        for message in checked.messages:
            if message.role == "system":
                if users:
                    _invalid("messages")
                systems.append({"text": message.content})
            else:
                users.append({"role": "user", "parts": [{"text": message.content}]})
        if not users:
            _invalid("messages")
        generation: dict[str, object] = {"candidateCount": 1}
        if self._controls.thinking_level is not None:
            generation["thinkingConfig"] = {"thinkingLevel": self._controls.thinking_level.upper()}
        for source, target in (
            ("temperature", "temperature"),
            ("top_p", "topP"),
            ("max_output_tokens", "maxOutputTokens"),
            ("seed", "seed"),
        ):
            value = getattr(settings, source)
            if value is not None:
                generation[target] = value
        payload: dict[str, object] = {"contents": users, "generationConfig": generation}
        if systems:
            payload["systemInstruction"] = {"parts": systems}
        if functions:
            payload["tools"] = [{"functionDeclarations": functions}]
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
        raw = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        if len(raw) > self._controls.max_request_bytes:
            _invalid()
        return checked, raw, aliases

    def input_size(self, request: InferenceRequest) -> int:
        _, raw, _ = self._payload(request)
        return max(request.input_size(), len(raw.decode()))

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        if self.cleanup_status != "idle":
            raise ProviderError(
                provider_code="gemini-cleanup-" + self.cleanup_status, retryable=False
            )
        checked, raw, aliases = self._payload(request)
        # Snapshot every dependency before any await, including the optional sink.
        key, transport, observe, limit = (
            self._key,
            self._transport,
            self._observe,
            self._controls.max_response_bytes,
        )
        status: int | None = None
        complete: bytes | None = None
        client = httpx.AsyncClient(
            transport=transport, trust_env=False, follow_redirects=False, timeout=None
        )
        response: httpx.Response | None = None
        try:
            try:
                response = await client.send(
                    client.build_request(
                        "POST",
                        self._endpoint,
                        content=raw,
                        headers={
                            "x-goog-api-key": key.get_secret_value(),
                            "Content-Type": "application/json",
                            "Accept-Encoding": "identity",
                        },
                    ),
                    stream=True,
                )
                status = response.status_code
                if response.headers.get("content-encoding", "identity").lower() not in (
                    "identity",
                    "",
                ):
                    _reject()
                if not isinstance(response.stream, httpx.AsyncByteStream):
                    _reject()
                body = bytearray()
                # aiter_bytes/aiter_raw implicitly close in the caller task. Own
                # that lifetime explicitly so a second cancellation cannot abandon it.
                async for chunk in response.stream:
                    if len(body) + len(chunk) > limit:
                        raise AdapterResponseRejected("OUTPUT_TOO_LARGE")
                    body.extend(chunk)
                complete = bytes(body)
                if not 200 <= status < 300:
                    raise ProviderError(
                        provider_code="gemini-http-error",
                        retryable=status in (408, 429) or status >= 500,
                    )
            except httpx.HTTPError:
                raise ProviderError(
                    provider_code="gemini-transport-error", retryable=True
                ) from None
            finally:
                await self._release(response, client)
        finally:
            if observe is not None:
                original_error = sys.exception()
                try:
                    _notify(
                        observe,
                        GeminiHTTPObservation(
                            checked.call_id,
                            rfc8785.dumps(checked.model_dump(mode="json")),
                            raw,
                            complete,
                            status,
                            self.cleanup_status,
                        ),
                    )
                except ProviderError:
                    # The HTTP invocation already happened. Never replace an
                    # in-flight cancellation/failure or suggest a safe retry.
                    if original_error is not None:
                        original_error.add_note("gemini-observation-sink-failed")
                    else:
                        raise ProviderError(
                            provider_code="gemini-observation-sink-failed", retryable=False
                        ) from None
        try:
            document = strict_json_loads(complete)
        except InvalidJsonError:
            _reject()
        result = _response(document, checked, aliases)
        if (self._expected_resolved_model_id is not None
            and result.resolved_model.model_id != self._expected_resolved_model_id):
            raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", result) from None
        return result


async def _close_resources(response: httpx.Response | None, client: httpx.AsyncClient) -> None:
    try:
        try:
            if response is not None:
                await response.aclose()
        finally:
            await client.aclose()
    except Exception:  # noqa: BLE001 - redact failures from installed HTTP transport cleanup.
        raise ProviderError(provider_code="gemini-local-cleanup-failed", retryable=False) from None


def _notify(
    sink: Callable[[GeminiHTTPObservation], None], observation: GeminiHTTPObservation
) -> None:
    try:
        sink(observation)
    except Exception:  # noqa: BLE001 - redact arbitrary application sink failures at this boundary.
        # Application callback is untrusted, and must not leak provider bytes or keys.
        raise ProviderError(
            provider_code="gemini-observation-sink-failed", retryable=False
        ) from None


def _response(
    document: object, request: InferenceRequest, aliases: Mapping[str, ToolDeclaration]
) -> AdapterResponse:
    metadata: AdapterResponse | None = None
    try:
        if not isinstance(document, dict):
            _reject()
        usage = document.get("usageMetadata", {})
        if not isinstance(usage, dict):
            _reject()
        for name in (
            "promptTokenCount",
            "toolUsePromptTokenCount",
            "candidatesTokenCount",
            "thoughtsTokenCount",
            "totalTokenCount",
            "cachedContentTokenCount",
        ):
            if name in usage:
                Measurement.reported(usage[name])

        def tokens(first: str, second: str) -> Measurement:
            if first not in usage or second not in usage:
                return Measurement.unavailable("not-reported-by-provider")
            return Measurement.reported(usage[first] + usage[second])

        inputs, outputs = (
            tokens("promptTokenCount", "toolUsePromptTokenCount"),
            tokens("candidatesTokenCount", "thoughtsTokenCount"),
        )
        if (
            inputs.value is not None
            and outputs.value is not None
            and "totalTokenCount" in usage
            and usage["totalTokenCount"] != inputs.value + outputs.value
        ):
            _reject()
        metadata = AdapterResponse(
            resolved_model=ModelIdentity(
                provider="google-gemini",
                model_id=document["modelVersion"],
                revision=None,
                revision_status="unavailable",
            ),
            effective_settings=tuple(
                EffectiveSetting(
                    name=name,
                    requested=request.settings.requested(name),
                    effective=None,
                    status="not_requested"
                    if request.settings.requested(name) is None
                    else "provider_managed",
                    reason=None
                    if request.settings.requested(name) is None
                    else "not-reported-by-provider",
                )
                for name in SETTING_NAMES
            ),
            completion_text=None,
            tool_requests=(),
            finish_reason=None,
            usage=Usage(
                input_tokens=inputs,
                output_tokens=outputs,
                provider_latency_ms=Measurement.unavailable("not-reported-by-provider"),
            ),
        )
        candidates = document.get("candidates")
        if (
            not isinstance(candidates, list)
            or len(candidates) != 1
            or document.get("promptFeedback", {}).get("blockReason")
        ):
            _reject(metadata)
        candidate = candidates[0]
        if not isinstance(candidate, dict) or candidate.get("finishReason") not in (
            "STOP",
            "MAX_TOKENS",
        ):
            _reject(metadata)
        content = candidate["content"]
        if not isinstance(content, dict) or content.get("role") != "model":
            _reject(metadata)
        parts = content["parts"]
        if not isinstance(parts, list) or not parts:
            _reject(metadata)
        texts: list[str] = []
        calls: list[ToolRequest] = []
        for part in parts:
            if not isinstance(part, dict) or set(part) - {
                "text",
                "functionCall",
                "thought",
                "thoughtSignature",
            }:
                _reject(metadata)
            if "thought" in part and not isinstance(part["thought"], bool):
                _reject(metadata)
            if part.get("thought") is True:
                if not isinstance(part.get("text"), str) or "functionCall" in part:
                    _reject(metadata)
                continue
            if "text" in part and "functionCall" not in part and isinstance(part["text"], str):
                texts.append(part["text"])
            elif "functionCall" in part and "text" not in part:
                call = part["functionCall"]
                if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                    _reject(metadata)
                if call["name"] not in aliases:
                    raise AdapterResponseRejected("UNREGISTERED_TOOL_REQUEST", metadata)
                if set(call) - {"name", "args", "id"} or not isinstance(call.get("args"), dict):
                    _reject(metadata)
                declaration = aliases[call["name"]]
                calls.append(
                    ToolRequest(
                        name=declaration.name,
                        version=declaration.version,
                        arguments_json=json.dumps(
                            call["args"], ensure_ascii=False, separators=(",", ":"), allow_nan=False
                        ),
                    )
                )
            else:
                _reject(metadata)
        if not texts and not calls:
            _reject(metadata)
        return metadata.model_copy(
            update={
                "completion_text": "".join(texts) if texts else None,
                "tool_requests": tuple(calls),
                "finish_reason": candidate["finishReason"],
            }
        )
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        _reject(metadata)
