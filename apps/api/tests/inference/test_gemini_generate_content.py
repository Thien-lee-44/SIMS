"""Check Gemini HTTP requests and replies with a test client."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import FrozenInstanceError

import httpx
import pytest
from pydantic import SecretStr
from test_inference_port import make_port, make_request
from test_openai_responses_adapter import Arguments, NestedArguments, definition

from incident_platform.inference.gemini_generate_content import (
    STREAM_CLOSE_FAILED,
    ENDPOINT,
    MODEL,
    GeminiControls,
    GeminiGenerateContentAdapter,
    GeminiHTTPObservation,
)
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    CALL_REJECTED,
    CALL_TIMED_OUT,
    InferenceRequest,
    Message,
    ToolDeclaration,
)
from incident_platform.inference.port import (
    AdapterResponseRejected,
    InferenceRequestError,
    ProviderError,
)
from incident_platform.tools.executor import ToolRegistry

CONTROLS = GeminiControls(
    thinking_level="minimal", max_request_bytes=100_000, max_response_bytes=100_000
)
KEY = "dummy-gemini-key"


def body(**changes: object) -> dict[str, object]:
    result: dict[str, object] = {
        "modelVersion": "gemini-3.5-flash-lite-2026-07",
        "responseId": "text_reply",
        "usageMetadata": {
            "promptTokenCount": 10,
            "toolUsePromptTokenCount": 2,
            "candidatesTokenCount": 4,
            "thoughtsTokenCount": 3,
            "totalTokenCount": 19,
        },
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "  exact output\n"}]},
                "finishReason": "STOP",
            }
        ],
    }
    result.update(changes)
    return result


def adapter(
    handler: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]] | None = None,
    *,
    registry: ToolRegistry | None = None,
    controls: GeminiControls = CONTROLS,
    observe: Callable[[GeminiHTTPObservation], None] | None = None,
    http_progress: Callable[[int | None], None] | None = None,
) -> GeminiGenerateContentAdapter:
    return GeminiGenerateContentAdapter(
        api_key=SecretStr(KEY),
        registry=registry or ToolRegistry([]),
        controls=controls,
        transport=httpx.MockTransport(handler or (lambda _: httpx.Response(200, json=body()))),
        observe=observe,
        http_progress=http_progress,
    )


def request(service: GeminiGenerateContentAdapter, **changes: object) -> InferenceRequest:
    raw = make_request(provider=service.provider).model_dump(mode="json")
    raw["model"]["model_id"] = MODEL
    raw.update(changes)
    value = InferenceRequest.model_validate(raw)
    settings_id = service.settings_id(value.settings, value.allowed_tools)
    return value.model_copy(
        update={"settings": value.settings.model_copy(update={"settings_id": settings_id})}
    )


async def test_each_request_uses_its_messages_and_reports_its_reply() -> None:
    sent: list[httpx.Request] = []
    observations: list[GeminiHTTPObservation] = []

    def handle(value: httpx.Request) -> httpx.Response:
        sent.append(value)
        return httpx.Response(200, json=body(), headers={"set-cookie": "private=prior-call"})

    service = adapter(handle, observe=observations.append)
    messages = (
        Message(role="system", content=" rules \n"),
        Message(role="user", content='{"within_run_tool_transcript":["exact visible data"]}'),
    )
    selected = request(service, messages=messages)
    for index in range(2):
        result = await make_port(service).invoke(
            selected.model_copy(update={"call_id": f"call-{index}"})
        )
        assert result.status == CALL_COMPLETED and result.completion_text == "  exact output\n"
        assert result.resolved_model.model_id == body()["modelVersion"]
        assert result.resolved_model.revision is None
        assert result.usage.input_tokens.value == 12 and result.usage.output_tokens.value == 7
        assert result.usage.provider_latency_ms.value is None
        assert all(s.effective is None for s in result.effective_settings)
    assert len(sent) == len(observations) == 2
    for wire, observation in zip(sent, observations, strict=True):
        assert wire.method == "POST" and str(wire.url) == ENDPOINT
        assert wire.headers["x-goog-api-key"] == KEY
        assert "cookie" not in wire.headers and "authorization" not in wire.headers
        request_body = json.loads(wire.content)
        assert request_body["systemInstruction"] == {"parts": [{"text": messages[0].content}]}
        assert request_body["contents"] == [{"role": "user", "parts": [{"text": messages[1].content}]}]
        assert request_body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
        assert set(request_body) == {"systemInstruction", "contents", "generationConfig"}
        assert observation.request_bytes == wire.content
        assert json.loads(observation.response_bytes) == body()
        assert KEY.encode() not in observation.request_bytes + observation.response_bytes
        with pytest.raises(FrozenInstanceError):
            observation.call_id = "substitute"


async def test_configured_model_changes_endpoint_and_settings_identity() -> None:
    model_id = "gemini-configured-model"
    urls: list[str] = []

    def handle(value: httpx.Request) -> httpx.Response:
        urls.append(str(value.url))
        return httpx.Response(200, json=body(modelVersion=model_id))

    service = GeminiGenerateContentAdapter(
        api_key=SecretStr(KEY),
        registry=ToolRegistry([]),
        controls=CONTROLS,
        model_id=model_id,
        transport=httpx.MockTransport(handle),
    )
    original = request(adapter())
    changed = request(
        service, model=original.model.model_copy(update={"model_id": model_id}).model_dump()
    )
    assert changed.settings.settings_id != original.settings.settings_id
    result = await make_port(service).invoke(changed)
    assert result.status == CALL_COMPLETED and result.resolved_model is not None
    assert result.resolved_model.model_id == model_id
    assert urls == [f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"]


async def test_native_tool_alias_schema_identity_and_no_tool_execution() -> None:
    declarations = (ToolDeclaration(name="dt.query"),)
    sent = []
    result_body = body(
        candidates=[
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "private thoughts", "thought": True, "thoughtSignature": "opaque"},
                        {
                            "functionCall": {
                                "name": "tool_0",
                                "args": {"entity": "room-1"},
                                "id": "native-call",
                            },
                            "thoughtSignature": "opaque",
                        },
                    ],
                },
                "finishReason": "STOP",
            }
        ]
    )
    service = adapter(
        lambda value: sent.append(value) or httpx.Response(200, json=result_body),
        registry=ToolRegistry([definition()]),
    )
    value = request(service, allowed_tools=declarations)
    result = await make_port(service).invoke(value)
    assert result.status == CALL_COMPLETED and result.completion_text is None
    assert result.tool_requests[0].name == "dt.query" and result.tool_requests[0].source_kind is None
    assert json.loads(result.tool_requests[0].arguments_json) == {"entity": "room-1"}
    native = json.loads(sent[0].content)["tools"][0]["functionDeclarations"][0]
    assert (
        native["name"] == "tool_0"
        and native["parametersJsonSchema"] == Arguments.model_json_schema()
    )
    different = adapter(registry=ToolRegistry([definition(input_type=NestedArguments)]))
    assert (
        different.settings_id(value.settings, declarations) != value.settings.settings_id
    )
    with pytest.raises(InferenceRequestError):
        await different.generate(value)


@pytest.mark.parametrize(
    "usage,inputs,outputs",
    [
        ({}, None, None),
        ({"promptTokenCount": 0}, None, None),
        ({"promptTokenCount": 0, "toolUsePromptTokenCount": 0}, 0, None),
        ({"candidatesTokenCount": 0, "thoughtsTokenCount": 0}, None, 0),
        ({"candidatesTokenCount": 3, "thoughtsTokenCount": 9}, None, 12),
    ],
)
async def test_unknown_counts_never_become_zero(
    usage: dict[str, int], inputs: int | None, outputs: int | None
) -> None:
    service = adapter(lambda _: httpx.Response(200, json=body(usageMetadata=usage)))
    result = await service.generate(request(service))
    assert result.usage.input_tokens.value == inputs and result.usage.output_tokens.value == outputs


@pytest.mark.parametrize(
    "usage",
    [
        None,
        [],
        {"thoughtsTokenCount": True},
        {"promptTokenCount": -1},
        {"totalTokenCount": 1.5},
        {"candidatesTokenCount": 2**60},
        {
            "promptTokenCount": 1,
            "toolUsePromptTokenCount": 0,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": 3,
            "totalTokenCount": 999,
        },
    ],
)
async def test_provider_reply_rejects_invalid_usage_values(usage: object) -> None:
    service = adapter(lambda _: httpx.Response(200, json=body(usageMetadata=usage)))
    with pytest.raises(AdapterResponseRejected):
        await service.generate(request(service))


@pytest.mark.parametrize(
    "change",
    [
        {"modelVersion": None},
        {"candidates": []},
        {"candidates": [{}, {}]},
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"promptFeedback": None},
        {"candidates": [{"finishReason": "SAFETY"}]},
        {"candidates": [{"finishReason": "STOP", "content": {"role": "assistant", "parts": []}}]},
    ],
)
async def test_provider_rejects_responses_with_invalid_required_fields(change: dict[str, object]) -> None:
    service = adapter(lambda _: httpx.Response(200, json=body(**change)))
    with pytest.raises(AdapterResponseRejected):
        await service.generate(request(service))


@pytest.mark.parametrize(
    "part",
    [
        {},
        {"inlineData": {}},
        {"thought": "true", "text": "x"},
        {"thought": True, "functionCall": {}},
        {"text": 7},
        {"text": "x", "functionCall": {}},
        {"functionCall": {"name": "unregistered", "args": {}}},
        {"functionCall": {"name": "tool_0", "args": []}},
        {"functionCall": {"name": "tool_0", "args": {}, "version": "other"}},
        {"functionCall": {"name": "tool_0", "args": {}, "source_kind": "case_sources"}},
    ],
)
async def test_unsupported_parts_do_not_simulate_tools(part: dict[str, object]) -> None:
    document = body(
        candidates=[{"finishReason": "STOP", "content": {"role": "model", "parts": [part]}}]
    )
    service = adapter(
        lambda _: httpx.Response(200, json=document), registry=ToolRegistry([definition()])
    )
    with pytest.raises(AdapterResponseRejected):
        await service.generate(
            request(service, allowed_tools=(ToolDeclaration(name="dt.query"),))
        )


@pytest.mark.parametrize("status", [302, 400, 401, 408, 429, 503])
async def test_http_error_after_one_post_is_saved_without_secrets(status: int) -> None:
    requests, observations, progress = [], [], []
    service = adapter(
        lambda value: (
            requests.append(value)
            or httpx.Response(
                status,
                text="private-provider-body",
                headers={"location": "https://untrusted.invalid"},
            )
        ),
        observe=observations.append,
        http_progress=progress.append,
    )
    with pytest.raises(ProviderError) as error:
        await service.generate(request(service))
    assert "private-provider-body" not in str(error.value)
    assert len(requests) == len(observations) == 1
    assert observations[0].status_code == status
    assert progress == [None, status]
    assert observations[0].response_bytes == b"private-provider-body"


@pytest.mark.parametrize(
    "raw",
    [
        b"not-json",
        b'{"modelVersion":"one","modelVersion":"two"}',
        b'{"usageMetadata":{"totalTokenCount":NaN}}',
    ],
)
async def test_raw_reply_parse_error_is_saved_after_the_call(raw: bytes) -> None:
    observations = []
    service = adapter(lambda _: httpx.Response(200, content=raw), observe=observations.append)
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_REJECTED and len(observations) == 1
    assert observations[0].response_bytes == raw


class BlockedBody(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.entered.set()
        await asyncio.Event().wait()
        yield b"unreachable"

    async def aclose(self) -> None:
        self.closed = True


async def test_cancellation_closes_response_and_keeps_actual_observation() -> None:
    stream = BlockedBody()
    observations = []
    service = adapter(lambda _: httpx.Response(200, stream=stream), observe=observations.append)
    task = asyncio.create_task(service.generate(request(service)))
    await stream.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.closed and len(observations) == 1
    assert observations[0].status_code == 200 and observations[0].response_bytes is None


async def test_observer_failure_is_not_safe_retry_or_cancel_masking() -> None:
    def failing(_: GeminiHTTPObservation) -> None:
        raise RuntimeError(KEY)

    service = adapter(observe=failing)
    with pytest.raises(ProviderError) as error:
        await service.generate(request(service))
    assert KEY not in str(error.value) and error.value.retryable is False
    stream = BlockedBody()
    service = adapter(lambda _: httpx.Response(200, stream=stream), observe=failing)
    task = asyncio.create_task(service.generate(request(service)))
    await stream.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.closed


async def test_request_gates_before_dispatch_and_size_counts_schema() -> None:
    sent = []
    service = adapter(lambda req: sent.append(req) or httpx.Response(200, json=body()))
    valid = request(service)
    invalid = [
        valid.model_copy(
            update={"settings": valid.settings.model_copy(update={"settings_id": "wrong"})}
        ),
        valid.model_copy(
            update={"model": valid.model.model_copy(update={"model_id": "other-model"})}
        ),
        valid.model_copy(
            update={
                "messages": (Message(role="user", content="u"), Message(role="system", content="s"))
            }
        ),
        valid.model_copy(update={"messages": (Message(role="system", content="s"),)}),
    ]
    for value in invalid:
        with pytest.raises(InferenceRequestError):
            await service.generate(value)
    assert not sent
    assert service.input_size(valid) > valid.input_size()
    limited = adapter(controls=CONTROLS.model_copy(update={"max_request_bytes": 1}))
    with pytest.raises(InferenceRequestError):
        await limited.generate(request(limited))


async def test_checks_reply_size_and_reports_connection_errors() -> None:
    observations = []
    service = adapter(
        lambda _: httpx.Response(200, content=b"oversized"),
        controls=CONTROLS.model_copy(update={"max_response_bytes": 2}),
        observe=observations.append,
    )
    with pytest.raises(AdapterResponseRejected):
        await service.generate(request(service))
    assert observations[0].response_bytes is None

    def failed(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(KEY)

    service = adapter(failed)
    with pytest.raises(ProviderError) as error:
        await service.generate(request(service))
    assert KEY not in str(error.value)


@pytest.mark.parametrize(
    "schema",
    [
        1,
        {"$id": "https://foreign.invalid"},
        {"$ref": "https://foreign.invalid"},
        {"properties": []},
        {"anyOf": {}},
        {"$ref": "#/$defs/missing"},
        {"$ref": "#/$defs/a~7", "$defs": {}},
        {"$ref": "#/description", "description": "not-schema"},
        {"unevaluatedProperties": {"$ref": "https://foreign.invalid"}},
    ],
)
def test_tool_schema_rejects_external_and_invalid_references(schema: object) -> None:
    from incident_platform.inference.gemini_generate_content import _check_tool_schema

    with pytest.raises(InferenceRequestError):
        _check_tool_schema(schema)


def test_tool_schema_accepts_links_to_definitions_in_the_same_schema() -> None:
    from incident_platform.inference.gemini_generate_content import _check_tool_schema

    _check_tool_schema(
        {
            "type": "object",
            "$defs": {"a/b": {"type": "string"}},
            "properties": {
                "$ref": {"enum": ["https://not-a-reference"]},
                "value": {"$ref": "#/$defs/a~1b"},
            },
        }
    )


@pytest.mark.parametrize("key", ["", "has space", "line\nbreak", "é"])
def test_invalid_secret_rejected_without_client(key: str) -> None:
    with pytest.raises(ValueError):
        GeminiGenerateContentAdapter(
            api_key=SecretStr(key), registry=ToolRegistry([]), controls=CONTROLS
        )


async def test_malformed_request_and_unsupported_controls_fail_before_http() -> None:
    service = adapter()
    with pytest.raises(InferenceRequestError):
        await service.generate(request(service).model_copy(update={"messages": ()}))
    for changes in ({"max_output_tokens": None}, {"max_output_tokens": 65537}, {"temperature": 3}):
        value = request(service)
        value = value.model_copy(update={"settings": value.settings.model_copy(update=changes)})
        with pytest.raises(InferenceRequestError):
            await service.generate(value)
    with pytest.raises(InferenceRequestError):
        request(service, allowed_tools=(ToolDeclaration(name="absent"),))


async def test_text_plus_multiple_native_calls_stay_the_same_not_executed() -> None:
    parts = [
        {"text": "prelude"},
        {"functionCall": {"name": "tool_0", "args": {"entity": "a"}}},
        {"functionCall": {"name": "tool_0", "args": {"entity": "b"}}},
        {"text": "tail"},
    ]
    service = adapter(
        lambda _: httpx.Response(
            200,
            json=body(
                candidates=[{"finishReason": "STOP", "content": {"role": "model", "parts": parts}}]
            ),
        ),
        registry=ToolRegistry([definition()]),
    )
    value = request(service, allowed_tools=(ToolDeclaration(name="dt.query"),))
    result = await make_port(service).invoke(value)
    assert result.status == CALL_COMPLETED and result.completion_text == "preludetail"
    assert [json.loads(call.arguments_json)["entity"] for call in result.tool_requests] == [
        "a",
        "b",
    ]


@pytest.mark.parametrize(
    "parts", [[], [{"functionCall": []}], [{"text": "hidden", "thought": True}]]
)
async def test_missing_actual_response_content_is_rejected(parts: list[object]) -> None:
    service = adapter(
        lambda _: httpx.Response(
            200,
            json=body(
                candidates=[{"finishReason": "STOP", "content": {"role": "model", "parts": parts}}]
            ),
        )
    )
    with pytest.raises(AdapterResponseRejected):
        await service.generate(request(service))


async def test_user_only_and_non_object_response() -> None:
    sent = []
    service = adapter(lambda value: sent.append(value) or httpx.Response(200, json=[]))
    with pytest.raises(AdapterResponseRejected):
        await service.generate(request(service, messages=(Message(role="user", content="exact"),)))
    assert "systemInstruction" not in json.loads(sent[0].content)


async def test_compressed_response_refused_before_content_decoding() -> None:
    import gzip

    service = adapter(
        lambda _: httpx.Response(
            200, content=gzip.compress(b"{}"), headers={"content-encoding": "gzip"}
        )
    )
    with pytest.raises(AdapterResponseRejected):
        await service.generate(request(service))


async def test_port_stops_waiting_on_timeout_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    original = asyncio.timeout
    deadlines = []

    def record_deadline(delay: float | None) -> asyncio.Timeout:
        deadline = original(delay)
        deadlines.append(deadline)
        return deadline

    monkeypatch.setattr(asyncio, "timeout", record_deadline)
    stream = BlockedBody()
    observations = []
    observed = asyncio.Event()

    def observe(value: GeminiHTTPObservation) -> None:
        observations.append(value)
        observed.set()

    service = adapter(lambda _: httpx.Response(200, stream=stream), observe=observe)
    task = asyncio.create_task(make_port(service).invoke(request(service, timeout_ms=1000)))
    await stream.entered.wait()
    assert len(deadlines) == 1
    deadlines[0].reschedule(asyncio.get_running_loop().time())
    result = await task
    await asyncio.wait_for(observed.wait(), 1)
    assert result.status == CALL_TIMED_OUT and stream.closed
    assert len(observations) == 1 and observations[0].response_bytes is None


async def test_failed_log_write_keeps_the_client_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = httpx.AsyncClient
    configurations = []
    calls = []

    def client(**kwargs: object) -> httpx.AsyncClient:
        configurations.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setenv("HTTPS_PROXY", "https://should-not-be-used.invalid")

    def failing(_: GeminiHTTPObservation) -> None:
        raise RuntimeError("private_callback_details")

    service = adapter(
        lambda value: calls.append(value) or httpx.Response(200, json=body()), observe=failing
    )
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_PROVIDER_ERROR and result.error.retryable is False
    assert len(calls) == len(configurations) == 1
    assert (
        configurations[0]["trust_env"] is False and configurations[0]["follow_redirects"] is False
    )
    assert configurations[0]["timeout"] is None
    assert "private_callback_details" not in result.model_dump_json()


async def test_repeated_cancellation_closes_the_stream_without_another_model_call() -> None:
    stream = BlockedBody()
    calls, observations = [], []
    service = adapter(
        lambda value: calls.append(value) or httpx.Response(200, stream=stream),
        observe=observations.append,
    )
    task = asyncio.create_task(service.generate(request(service)))
    await stream.entered.wait()
    task.cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.closed and len(calls) == len(observations) == 1
    assert json.loads(observations[0].inference_request_bytes)["context"]["run_id"] == "run-1"


async def test_oversized_chunked_stream_is_closed_with_no_partial_response_promotion() -> None:
    class Chunks(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"123"
            yield b"456"

        async def aclose(self) -> None:
            self.closed = True

    stream = Chunks()
    observations = []
    service = adapter(
        lambda _: httpx.Response(200, stream=stream),
        controls=CONTROLS.model_copy(update={"max_response_bytes": 5}),
        observe=observations.append,
    )
    with pytest.raises(AdapterResponseRejected):
        await service.generate(request(service))
    assert stream.closed and observations[0].response_bytes is None


class ControlledCloseStream(httpx.AsyncByteStream):
    def __init__(self, *, block_read: bool, fail_close: bool = False) -> None:
        self.block_read = block_read
        self.fail_close = fail_close
        self.read_started = asyncio.Event()
        self.close_started = asyncio.Event()
        self.release_close = asyncio.Event()
        self.close_completed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.read_started.set()
        if self.block_read:
            await asyncio.Event().wait()
        yield json.dumps(body()).encode()

    async def aclose(self) -> None:
        self.close_started.set()
        await self.release_close.wait()
        try:
            if self.fail_close:
                raise RuntimeError(KEY)
        finally:
            self.close_completed.set()


class ControlledCloseTransport(httpx.MockTransport):
    def __init__(
        self,
        stream: ControlledCloseStream,
        *,
        block_close: bool,
        fail_close: bool = False,
        status: int = 200,
    ) -> None:
        self.stream = stream
        self.calls = 0
        self.block_close, self.fail_close = block_close, fail_close
        self.close_started = asyncio.Event()
        self.release_close = asyncio.Event()
        self.close_completed = asyncio.Event()

        def handler(_: httpx.Request) -> httpx.Response:
            self.calls += 1
            return httpx.Response(status, stream=stream)

        super().__init__(handler)

    async def aclose(self) -> None:
        self.close_started.set()
        if self.block_close:
            await self.release_close.wait()
        try:
            if self.fail_close:
                raise RuntimeError(KEY)
        finally:
            self.close_completed.set()


@pytest.mark.parametrize("stage", ["response", "client"])
@pytest.mark.parametrize("failure", [False, True])
async def test_late_cancellation_keeps_the_response_and_closes_the_client(
    stage: str, failure: bool
) -> None:
    stream = ControlledCloseStream(block_read=True, fail_close=failure and stage == "response")
    transport = ControlledCloseTransport(
        stream, block_close=stage == "client", fail_close=failure and stage == "client"
    )
    observations = []
    service = GeminiGenerateContentAdapter(
        api_key=SecretStr(KEY),
        registry=ToolRegistry([]),
        controls=CONTROLS,
        transport=transport,
        observe=observations.append,
    )
    value = request(service)
    task = asyncio.create_task(service.generate(value))
    await stream.read_started.wait()
    task.cancel()
    await stream.close_started.wait()
    if stage == "client":
        stream.release_close.set()
        await transport.close_started.wait()
    assert service.cleanup_status == "closing"
    task.cancel()  # Cancel again while the close call is still waiting.
    with pytest.raises(asyncio.CancelledError):
        await task
    assert observations[0].cleanup_status == "closing"
    assert observations[0].response_bytes is None
    with pytest.raises(ProviderError) as closing_error:
        await service.generate(value)
    assert closing_error.value.provider_code == "response_is_closing"
    assert transport.calls == 1
    cleanup = tuple(service._cleanups)
    assert len(cleanup) == 1 and not cleanup[0].done()
    stream.release_close.set()
    transport.release_close.set()
    if failure:
        with pytest.raises(ProviderError) as error:
            await cleanup[0]
        assert error.value.provider_code == "gemini-stream-close-failed"
        assert KEY not in str(error.value)
    else:
        await cleanup[0]
    assert stream.close_completed.is_set() and transport.close_completed.is_set()
    assert not service._cleanups
    assert service.cleanup_status == (STREAM_CLOSE_FAILED if failure else "idle")
    if failure:
        with pytest.raises(ProviderError) as failed:
            await service.generate(value)
        assert failed.value.provider_code == "response_close_failed"
        assert transport.calls == 1
    else:
        stream.block_read = False
        result = await service.generate(value)
        assert result.completion_text == "  exact output\n" and transport.calls == 2
    assert observations[0].cleanup_status == "closing"


@pytest.mark.parametrize("original", ["success", "http-error", "cancel"])
async def test_cleanup_failure_reported_without_masking_original_outcome(original: str) -> None:
    stream = ControlledCloseStream(block_read=original == "cancel", fail_close=True)
    stream.release_close.set()
    transport = ControlledCloseTransport(
        stream, block_close=False, status=503 if original == "http-error" else 200
    )
    observations = []
    service = GeminiGenerateContentAdapter(
        api_key=SecretStr(KEY),
        registry=ToolRegistry([]),
        controls=CONTROLS,
        transport=transport,
        observe=observations.append,
    )
    task = asyncio.create_task(service.generate(request(service)))
    if original == "cancel":
        await stream.read_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await task
        assert "gemini-stream-close-failed" in cancelled.value.__notes__
    else:
        with pytest.raises(ProviderError) as error:
            await task
        assert error.value.provider_code == (
            "gemini-http-error" if original == "http-error" else "gemini-stream-close-failed"
        )
    assert transport.close_completed.is_set() and service.cleanup_status == STREAM_CLOSE_FAILED
    assert observations[0].cleanup_status == STREAM_CLOSE_FAILED
    assert transport.calls == 1


async def test_cancellation_first_arrives_during_normal_cleanup() -> None:
    stream = ControlledCloseStream(block_read=False)
    transport = ControlledCloseTransport(stream, block_close=False)
    observations = []
    service = GeminiGenerateContentAdapter(
        api_key=SecretStr(KEY),
        registry=ToolRegistry([]),
        controls=CONTROLS,
        transport=transport,
        observe=observations.append,
    )
    task = asyncio.create_task(service.generate(request(service)))
    await stream.close_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert observations[0].cleanup_status == "closing"
    assert json.loads(observations[0].response_bytes) == body()
    cleanup = tuple(service._cleanups)
    stream.release_close.set()
    await cleanup[0]
    assert service.cleanup_status == "idle" and transport.close_completed.is_set()


@pytest.mark.parametrize("http_status", [200, 503])
async def test_transport_cancelled_cleanup_is_failed_not_remote_cancel_success(
    http_status: int,
) -> None:
    class CancelClose(ControlledCloseStream):
        async def aclose(self) -> None:
            raise asyncio.CancelledError()

    stream = CancelClose(block_read=False)
    transport = ControlledCloseTransport(stream, block_close=False, status=http_status)
    observations = []
    service = GeminiGenerateContentAdapter(
        api_key=SecretStr(KEY),
        registry=ToolRegistry([]),
        controls=CONTROLS,
        transport=transport,
        observe=observations.append,
    )
    with pytest.raises(ProviderError) as error:
        await service.generate(request(service))
    assert error.value.provider_code == (
        "gemini-http-error" if http_status == 503 else "gemini-stream-close-cancelled"
    )
    assert transport.close_completed.is_set() and service.cleanup_status == STREAM_CLOSE_FAILED
    assert observations[0].cleanup_status == STREAM_CLOSE_FAILED
