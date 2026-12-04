"""Check Ollama HTTP requests and replies with a test client."""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from test_inference_port import LIMITS, make_port, make_request

from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    CALL_REJECTED,
    CALL_TIMED_OUT,
    INPUT_TOO_LARGE,
    INVALID_ADAPTER_RESPONSE,
    UNREGISTERED_TOOL_REQUEST,
    InferenceRequest,
    Message,
    SourceToolKind,
    ToolDeclaration,
)
from incident_platform.inference.ollama_chat import (
    CANDIDATE_CONTROLS,
    ENDPOINT,
    MODEL,
    MODEL_DIGEST,
    MODEL_NAME,
    OLLAMA_VERSION,
    OllamaChatAdapter,
    OllamaControls,
)
from incident_platform.inference.port import InferenceRequestError
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition
from incident_platform.tracing.model import ToolContract

SECRET = "must-not-leak"


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity: str
    limit: int | None = None


async def forbidden_handler(*_: object) -> object:
    raise AssertionError("the adapter must not execute tools")


def definition(
    name: str = "dt.query", source_kind: SourceToolKind | None = None,
    input_type: type[BaseModel] = Arguments,
) -> ToolDefinition:
    return ToolDefinition(
        declaration=ToolDeclaration(name=name, source_kind=source_kind),
        input_contract=ToolContract(schema_id="query_input"),
        output_contract=ToolContract(schema_id="query_output"),
        input_type=input_type,
        output_type=Arguments,
        handler=forbidden_handler,
    )


def version_body() -> dict[str, object]:
    return {"version": OLLAMA_VERSION}


def tags_body() -> dict[str, object]:
    return {
        "models": [
            {
                "name": MODEL_NAME,
                "model": MODEL_NAME,
                "modified_at": "2026-10-27T01:02:03Z",
                "size": 6_600_000_000,
                "digest": MODEL_DIGEST.removeprefix("sha256:"),
                "details": {
                    "parent_model": "",
                    "format": "gguf",
                    "family": "qwen35",
                    "families": ["qwen35"],
                    "parameter_size": "9.0B",
                    "quantization_level": "Q4_K_M",
                },
            }
        ]
    }


def show_body() -> dict[str, object]:
    return {
        "details": {
            "format": "gguf",
            "family": "qwen35",
            "parameter_size": "9.0B",
            "quantization_level": "Q4_K_M",
        },
        "capabilities": ["completion", "vision", "tools", "thinking"],
        "thinking": {"values": [False, True], "default": True},
        "template": "synthetic",
        "model_info": {},
    }


def chat_body(**changes: object) -> dict[str, object]:
    value: dict[str, object] = {
        "model": MODEL_NAME,
        "created_at": "2026-10-27T01:02:03.000000Z",
        "message": {"role": "assistant", "content": "  exact output\n"},
        "done": True,
        "done_reason": "stop",
        "total_duration": 2_500_000,
        "load_duration": 100_000,
        "prompt_eval_count": 23,
        "prompt_eval_cached_count": 0,
        "prompt_eval_duration": 400_000,
        "eval_count": 7,
        "eval_duration": 2_000_000,
    }
    value.update(changes)
    return value


def default_handler(request: httpx.Request) -> httpx.Response:
    bodies = {
        "/api/version": version_body(),
        "/api/tags": tags_body(),
        "/api/show": show_body(),
        "/api/chat": chat_body(),
    }
    return httpx.Response(200, json=bodies[request.url.path])


def adapter(
    handler: Callable[
        [httpx.Request], httpx.Response | Awaitable[httpx.Response]
    ] = default_handler,
    *,
    registry: ToolRegistry | None = None,
) -> OllamaChatAdapter:
    return OllamaChatAdapter(
        registry=registry or ToolRegistry([]), transport=httpx.MockTransport(handler)
    )


def request(service: OllamaChatAdapter, **changes: object) -> InferenceRequest:
    raw = make_request(provider=service.provider).model_dump(mode="json")
    raw["model"] = MODEL.model_dump(mode="json")
    raw["settings"]["top_p"] = 1.0
    raw.update(changes)
    selected = InferenceRequest.model_validate(raw)
    settings_id = service.settings_id(selected.settings, selected.allowed_tools)
    return selected.model_copy(
        update={"settings": selected.settings.model_copy(update={"settings_id": settings_id})}
    )


async def test_exact_preflight_stateless_chat_mapping_and_metadata() -> None:
    sent: list[httpx.Request] = []

    def handle(value: httpx.Request) -> httpx.Response:
        sent.append(value)
        response = default_handler(value)
        response.headers["set-cookie"] = "session=must-not-cross-boundaries"
        return response

    service = adapter(handle)
    selected = request(service)
    first = await make_port(service).invoke(selected)
    second = await make_port(service).invoke(selected.model_copy(update={"call_id": "call-2"}))
    assert first.status == second.status == CALL_COMPLETED
    assert first.resolved_model == MODEL and first.resolved_model.revision == MODEL_DIGEST
    assert first.completion_text == "  exact output\n" and first.finish_reason == "stop"
    assert first.usage.input_tokens.value == 23 and first.usage.output_tokens.value == 7
    assert first.usage.provider_latency_ms.value == 3
    assert all(setting.status == "provider_managed" for setting in first.effective_settings)
    assert [item.url.path for item in sent] == [
        "/api/version",
        "/api/tags",
        "/api/show",
        "/api/chat",
        "/api/version",
        "/api/tags",
        "/api/show",
    ] * 2
    for item in sent:
        assert str(item.url).startswith(ENDPOINT)
        assert "authorization" not in item.headers and "cookie" not in item.headers
    assert json.loads(sent[2].content) == {"model": MODEL_NAME, "verbose": False}
    assert json.loads(sent[6].content) == {"model": MODEL_NAME, "verbose": False}
    payload = json.loads(sent[3].content)
    assert payload == {
        "model": MODEL_NAME,
        "messages": [message.model_dump() for message in selected.messages],
        "stream": False,
        "think": False,
        "logprobs": False,
        "keep_alive": 0,
        "options": {
            "num_ctx": 32_768,
            "num_predict": 512,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 7,
        },
    }
    assert "format" not in payload and "context" not in payload
    assert "run-1" not in sent[3].content.decode()


async def test_native_tool_schema_alias_validation_and_no_execution() -> None:
    tool = definition()
    sent: list[httpx.Request] = []

    def handle(value: httpx.Request) -> httpx.Response:
        sent.append(value)
        if value.url.path != "/api/chat":
            return default_handler(value)
        return httpx.Response(
            200,
            json=chat_body(
                message={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "tool_0", "arguments": {"entity": "room-1"}}}
                    ],
                }
            ),
        )

    service = adapter(handle, registry=ToolRegistry([tool]))
    selected = request(service, allowed_tools=(tool.declaration,))
    result = await make_port(service).invoke(selected)
    assert result.status == CALL_COMPLETED and result.completion_text is None
    assert result.tool_requests[0].name == "dt.query"
    assert result.tool_requests[0].source_kind is None
    assert json.loads(result.tool_requests[0].arguments_json) == {"entity": "room-1"}
    chat_request = next(value for value in sent if value.url.path == "/api/chat")
    native = json.loads(chat_request.content)["tools"][0]
    assert native == {
        "type": "function",
        "function": {
            "name": "tool_0",
            "description": "dt.query",
            "parameters": Arguments.model_json_schema(mode="validation"),
        },
    }
    changed = adapter(registry=ToolRegistry([definition(input_type=ChangedArguments)]))
    assert changed.settings_id(selected.settings, selected.allowed_tools) != (
        selected.settings.settings_id
    )
    with pytest.raises(InferenceRequestError):
        await changed.generate(selected)


class ChangedArguments(Arguments):
    required_number: int


@pytest.mark.parametrize(
    "change",
    [
        {"model": make_request(provider="ollama").model},
        {"timeout_ms": CANDIDATE_CONTROLS.max_timeout_ms + 1},
        {"settings": {"temperature": None}},
        {"settings": {"top_p": None}},
        {"settings": {"seed": None}},
        {"settings": {"max_output_tokens": CANDIDATE_CONTROLS.max_output_tokens + 1}},
        {"settings": {"settings_id": "wrong"}},
        {"allowed_tools": (ToolDeclaration(name="missing"),)},
    ],
)
async def test_unrepresentable_requests_fail_before_http(change: dict[str, object]) -> None:
    service = adapter(lambda _: pytest.fail("HTTP must not be attempted"))
    selected = request(service)
    if "settings" in change:
        change = {"settings": selected.settings.model_dump(mode="json") | change["settings"]}
    malformed = selected.model_copy(update=change)
    with pytest.raises(InferenceRequestError):
        await service.generate(malformed)


def test_model_settings_match_the_installed_limits() -> None:
    with pytest.raises(ValueError, match="must fit"):
        OllamaControls(
            **CANDIDATE_CONTROLS.model_dump(mode="json")
            | {"num_ctx": CANDIDATE_CONTROLS.max_input_tokens}
        )
    changed = CANDIDATE_CONTROLS.model_copy(update={"max_response_bytes": 100_000})
    with pytest.raises(ValueError, match="candidate Ollama profile"):
        OllamaChatAdapter(registry=ToolRegistry([]), controls=changed)


async def test_invalid_direct_model_and_character_cap_are_preflight_only() -> None:
    service = adapter(lambda _: pytest.fail("HTTP must not be attempted"))
    selected = request(service)
    with pytest.raises(InferenceRequestError):
        await service.generate(selected.model_copy(update={"messages": SECRET}))
    oversized = selected.model_copy(
        update={"messages": (Message(role="user", content="x" * 100_001),)}
    )
    with pytest.raises(InferenceRequestError):
        await service.generate(oversized)


@pytest.mark.parametrize(
    "schema",
    [
        [],
        {"type": "array"},
        {"type": "object", "$id": "https://evil.invalid/"},
        {"type": "object", "$ref": "https://evil.invalid/x"},
        {"type": "object", "$ref": 7},
        {"type": "object", "$ref": "#/$defs/missing"},
        {"type": "object", "$ref": "#/bad~2pointer"},
        {"type": "object", "$ref": "#/title", "title": "not-a-schema"},
        {
            "type": "object",
            "contentSchema": {"$ref": "https://evil.invalid/hidden"},
        },
        {
            "type": "object",
            "dependencies": {"entity": {"$id": "https://evil.invalid/hidden"}},
        },
        {"type": "object", "properties": []},
        {"type": "object", "anyOf": {}},
        {"type": "object", "items": 3},
    ],
)
def test_invalid_tool_schemas_fail_before_http(schema: object) -> None:
    class Broken(Arguments):
        @classmethod
        def model_json_schema(cls, *args: object, **kwargs: object) -> object:
            return schema

    tool = definition(input_type=Broken)
    service = adapter(registry=ToolRegistry([tool]))
    with pytest.raises(InferenceRequestError):
        request(service, allowed_tools=(tool.declaration,))


def test_schema_link_keeps_a_boolean_definition() -> None:
    class Referenced(Arguments):
        @classmethod
        def model_json_schema(cls, *args: object, **kwargs: object) -> dict[str, object]:
            return {
                "type": "object",
                "$defs": {"with/~name": {"type": "string"}},
                "properties": {"entity": {"$ref": "#/$defs/with~1~0name"}},
                "allOf": [True],
                "additionalProperties": False,
            }

    tool = definition(input_type=Referenced)
    service = adapter(registry=ToolRegistry([tool]))
    settings_id = request(service, allowed_tools=(tool.declaration,)).settings.settings_id
    assert re.fullmatch(
        r"sha256-[0-9a-f]{64}", settings_id,
    )


async def test_mutated_registry_contract_and_expanded_request_are_rejected() -> None:
    tool = definition()
    registry = ToolRegistry([tool])
    object.__setattr__(tool.input_contract, "__pydantic_private__", {SECRET: SECRET})
    service = adapter(registry=registry)
    with pytest.raises(InferenceRequestError):
        request(service, allowed_tools=(tool.declaration,))

    class Huge(Arguments):
        @classmethod
        def model_json_schema(cls, *args: object, **kwargs: object) -> dict[str, object]:
            return {"type": "object", "description": "x" * 263_000}

    huge = definition(input_type=Huge)
    service = adapter(registry=ToolRegistry([huge]))
    selected = make_request(provider=service.provider).model_copy(
        update={
            "model": MODEL,
            "allowed_tools": (huge.declaration,),
            "settings": make_request().settings.model_copy(update={"top_p": 1.0}),
        }
    )
    settings_id = service.settings_id(selected.settings, selected.allowed_tools)
    selected = selected.model_copy(
        update={"settings": selected.settings.model_copy(update={"settings_id": settings_id})}
    )
    with pytest.raises(InferenceRequestError):
        await service.generate(selected)

    class CharacterHeavy(Arguments):
        @classmethod
        def model_json_schema(cls, *args: object, **kwargs: object) -> dict[str, object]:
            return {
                "type": "object",
                "description": "x" * CANDIDATE_CONTROLS.max_input_chars,
            }

    expanded = definition(input_type=CharacterHeavy)
    service = adapter(registry=ToolRegistry([expanded]))
    selected = make_request(provider=service.provider).model_copy(
        update={
            "model": MODEL,
            "allowed_tools": (expanded.declaration,),
            "settings": make_request().settings.model_copy(update={"top_p": 1.0}),
        }
    )
    settings_id = service.settings_id(selected.settings, selected.allowed_tools)
    selected = selected.model_copy(
        update={"settings": selected.settings.model_copy(update={"settings_id": settings_id})}
    )
    with pytest.raises(InferenceRequestError):
        await service.generate(selected)


@pytest.mark.parametrize(
    "path,mutation",
    [
        ("/api/version", {"version": "0.40.12"}),
        ("/api/tags", {"models": []}),
        (
            "/api/tags",
            {"models": [tags_body()["models"][0] | {"digest": "0" * 64}]},
        ),
        ("/api/show", show_body() | {"capabilities": ["completion"]}),
        ("/api/show", show_body() | {"thinking": {"values": [True], "default": True}}),
    ],
)
async def test_profile_drift_fails_closed(path: str, mutation: dict[str, object]) -> None:
    calls: list[str] = []

    def handle(value: httpx.Request) -> httpx.Response:
        calls.append(value.url.path)
        if value.url.path == path:
            return httpx.Response(200, json=mutation)
        return default_handler(value)

    result = await make_port(adapter(handle)).invoke(request(adapter()))
    assert result.status == CALL_PROVIDER_ERROR
    assert result.error.provider_code == "ollama-profile-drift"
    assert "/api/chat" not in calls


async def test_profile_drift_after_chat_discards_the_completion() -> None:
    calls: list[str] = []
    tags_reads = 0

    def handle(value: httpx.Request) -> httpx.Response:
        nonlocal tags_reads
        calls.append(value.url.path)
        if value.url.path == "/api/tags":
            tags_reads += 1
            if tags_reads == 2:
                return httpx.Response(
                    200,
                    json={"models": [tags_body()["models"][0] | {"digest": "0" * 64}]},
                )
        return default_handler(value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_PROVIDER_ERROR
    assert result.error.provider_code == "ollama-profile-drift"
    assert result.completion_text is None and result.tool_requests == ()
    assert calls == [
        "/api/version",
        "/api/tags",
        "/api/show",
        "/api/chat",
        "/api/version",
        "/api/tags",
        "/api/show",
    ]


@pytest.mark.parametrize(
    "path,value",
    [
        ("/api/tags", []),
        ("/api/tags", {"models": "wrong"}),
        ("/api/show", []),
        ("/api/show", show_body() | {"capabilities": [{"bad": "type"}] * 4}),
    ],
)
async def test_malformed_profile_metadata_is_safe(path: str, value: object) -> None:
    def handle(request_value: httpx.Request) -> httpx.Response:
        if request_value.url.path == path:
            return httpx.Response(200, json=value)
        return default_handler(request_value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.error.provider_code == "ollama-profile-drift"


@pytest.mark.parametrize("status,retryable", [(400, False), (408, True), (429, True), (500, True)])
async def test_http_errors_are_redacted_and_never_retried(status: int, retryable: bool) -> None:
    calls: list[httpx.Request] = []

    def handle(value: httpx.Request) -> httpx.Response:
        calls.append(value)
        return httpx.Response(status, text=SECRET, headers={"x-error": SECRET})

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert len(calls) == 1
    assert result.error.provider_code == "ollama-http-error"
    assert result.error.retryable is retryable and SECRET not in result.model_dump_json()


async def test_transport_error_is_safe_and_not_retried() -> None:
    calls = 0

    def handle(value: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError(SECRET, request=value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert calls == 1 and result.error.provider_code == "ollama-transport-error"
    assert SECRET not in result.model_dump_json()


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks
        self.read = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            self.read += 1
            yield chunk


async def test_size_limit_applies_before_decoding_the_reply() -> None:
    stream = Chunks([b"{", b"x" * CANDIDATE_CONTROLS.max_response_bytes, b"not-read"])

    def handle(value: httpx.Request) -> httpx.Response:
        if value.url.path == "/api/version":
            return httpx.Response(200, stream=stream)
        return default_handler(value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.error.code == "OUTPUT_TOO_LARGE" and stream.read == 2


async def test_nonidentity_content_encoding_is_rejected_before_read() -> None:
    stream = Chunks([b"not-gzip"])

    def handle(value: httpx.Request) -> httpx.Response:
        if value.url.path == "/api/version":
            return httpx.Response(200, stream=stream, headers={"content-encoding": "gzip"})
        return default_handler(value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.error.code == INVALID_ADAPTER_RESPONSE and stream.read == 0


@pytest.mark.parametrize(
    "raw,status,code",
    [
        (b'{"version":"0.40.11","version":"other"}', "rejected", INVALID_ADAPTER_RESPONSE),
        (b'{"version":NaN}', "rejected", INVALID_ADAPTER_RESPONSE),
        (b"null", "provider_error", "PROVIDER_ERROR"),
        (b'"\\ud800"', "rejected", INVALID_ADAPTER_RESPONSE),
        (b"\xff", "rejected", INVALID_ADAPTER_RESPONSE),
        (b"{", "rejected", INVALID_ADAPTER_RESPONSE),
    ],
)
async def test_strict_preflight_json_failures_are_rejected(
    raw: bytes, status: str, code: str
) -> None:
    def handle(value: httpx.Request) -> httpx.Response:
        if value.url.path == "/api/version":
            return httpx.Response(200, content=raw)
        return default_handler(value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.status == status and result.error.code == code


@pytest.mark.parametrize(
    "change,code",
    [
        ({"model": "other"}, INVALID_ADAPTER_RESPONSE),
        ({"done": False}, INVALID_ADAPTER_RESPONSE),
        ({"done_reason": "unload"}, INVALID_ADAPTER_RESPONSE),
        ({"created_at": 3}, INVALID_ADAPTER_RESPONSE),
        ({"unexpected": SECRET}, INVALID_ADAPTER_RESPONSE),
        ({"message": {"role": "user", "content": "x"}}, INVALID_ADAPTER_RESPONSE),
        (
            {"message": {"role": "assistant", "content": "x", "thinking": SECRET}},
            INVALID_ADAPTER_RESPONSE,
        ),
        (
            {"message": {"role": "assistant", "content": "x", "images": [SECRET]}},
            INVALID_ADAPTER_RESPONSE,
        ),
        ({"message": {"role": "assistant", "content": ""}}, INVALID_ADAPTER_RESPONSE),
        ({"prompt_eval_count": CANDIDATE_CONTROLS.max_input_tokens + 1}, "OUTPUT_TOO_LARGE"),
        ({"prompt_eval_cached_count": 24}, "OUTPUT_TOO_LARGE"),
        ({"eval_count": 513}, "OUTPUT_TOO_LARGE"),
    ],
)
async def test_malformed_or_out_of_profile_chat_response_is_rejected(
    change: dict[str, object], code: str
) -> None:
    def handle(value: httpx.Request) -> httpx.Response:
        if value.url.path == "/api/chat":
            return httpx.Response(200, json=chat_body(**change))
        return default_handler(value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_REJECTED and result.error.code == code
    assert result.completion_text is None and result.tool_requests == ()
    assert SECRET not in result.model_dump_json()


@pytest.mark.parametrize(
    "change",
    [
        {"message": []},
        {"message": {"role": "assistant", "content": "x", "tool_calls": {}}},
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": ["not-an-object"],
            }
        },
        {"prompt_eval_count": True},
        {"eval_count": "7"},
        {"total_duration": -1},
    ],
)
async def test_invalid_response_types_are_rejected(change: dict[str, object]) -> None:
    def handle(value: httpx.Request) -> httpx.Response:
        if value.url.path == "/api/chat":
            return httpx.Response(200, json=chat_body(**change))
        return default_handler(value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.error.code == INVALID_ADAPTER_RESPONSE


async def test_missing_usage_is_unavailable_not_zero() -> None:
    value = chat_body()
    for name in (
        "prompt_eval_count",
        "prompt_eval_cached_count",
        "eval_count",
        "total_duration",
    ):
        value.pop(name)

    def handle(request_value: httpx.Request) -> httpx.Response:
        if request_value.url.path == "/api/chat":
            return httpx.Response(200, json=value)
        return default_handler(request_value)

    service = adapter(handle)
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_COMPLETED
    assert result.usage.input_tokens.value is None
    assert result.usage.output_tokens.value is None
    assert result.usage.provider_latency_ms.value is None


@pytest.mark.parametrize(
    "function,code",
    [
        ({"name": "unknown", "arguments": {}}, UNREGISTERED_TOOL_REQUEST),
        ({"name": "tool_0", "arguments": []}, INVALID_ADAPTER_RESPONSE),
        ({"name": "tool_0", "arguments": {"entity": "x", "extra": 1}}, INVALID_ADAPTER_RESPONSE),
        ({"name": "tool_0"}, INVALID_ADAPTER_RESPONSE),
    ],
)
async def test_invalid_tool_calls_never_reach_executor(
    function: dict[str, object], code: str
) -> None:
    tool = definition()

    def handle(value: httpx.Request) -> httpx.Response:
        if value.url.path == "/api/chat":
            return httpx.Response(
                200,
                json=chat_body(
                    message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": function}],
                    }
                ),
            )
        return default_handler(value)

    service = adapter(handle, registry=ToolRegistry([tool]))
    result = await make_port(service).invoke(request(service, allowed_tools=(tool.declaration,)))
    assert result.error.code == code and result.tool_requests == ()


async def test_timeout_and_cancellation_propagate_without_retry() -> None:
    entered, exited = asyncio.Event(), asyncio.Event()
    calls = 0

    async def handle(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        entered.set()
        try:
            await asyncio.Future()
        finally:
            exited.set()
        raise AssertionError("unreachable")

    service = adapter(handle)
    task = asyncio.create_task(make_port(service).invoke(request(service)))
    await entered.wait()
    task.cancel("caller cancellation")
    with pytest.raises(asyncio.CancelledError, match="caller cancellation"):
        await task
    await exited.wait()
    assert calls == 1
    entered.clear()
    exited.clear()
    result = await make_port(service).invoke(request(service, timeout_ms=5))
    await exited.wait()
    assert result.status == CALL_TIMED_OUT and calls == 2


async def test_b1_b2_contexts_do_not_enter_provider_payload() -> None:
    chats: list[bytes] = []

    def handle(value: httpx.Request) -> httpx.Response:
        if value.url.path == "/api/chat":
            chats.append(value.content)
        return default_handler(value)

    service = adapter(handle)
    raw = request(service)
    b1 = raw.model_copy(
        update={
            "context": raw.context.model_copy(update={"state_version": None}),
            "messages": (Message(role="user", content="raw evidence"),),
        }
    )
    b2 = raw.model_copy(
        update={
            "call_id": "b2-call",
            "context": raw.context.model_copy(update={"state_version": 4}),
            "messages": (Message(role="user", content="Summarize the incident state."),),
        }
    )
    b1 = request(service, **b1.model_dump(mode="json"))
    b2 = request(service, **b2.model_dump(mode="json"))
    results = await asyncio.gather(make_port(service).invoke(b1), make_port(service).invoke(b2))
    assert all(result.status == CALL_COMPLETED for result in results)
    assert json.loads(chats[0])["messages"][0]["content"] == "raw evidence"
    assert json.loads(chats[1])["messages"][0]["content"] == "Summarize the incident state."
    assert all(b"run-1" not in payload and b"state_version" not in payload for payload in chats)


async def test_request_and_port_character_limits_include_the_maximum() -> None:
    service = adapter()
    selected = request(service)
    exact = service.input_size(selected)
    assert (
        await make_port(
            service, limits=LIMITS.model_copy(update={"max_input_chars": exact})
        ).invoke(selected)
    ).status == CALL_COMPLETED
    rejected = await make_port(
        service, limits=LIMITS.model_copy(update={"max_input_chars": exact - 1})
    ).invoke(selected)
    assert rejected.error.code == INPUT_TOO_LARGE and rejected.adapter_invoked is False
