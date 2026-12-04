"""Responses protocol tests use only HTTPX MockTransport, never a provider network."""

import asyncio
import json
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import cast

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from test_inference_port import LIMITS, make_port, make_request

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.experiments.runs.model_requests import (
    MODEL_SOURCE_INPUT_KIND,
    required_sop_tools,
    source_tools_exhausted,
)
from incident_platform.inference import (
    AdapterResponse,
    InferenceRequest,
    InferenceRequestError,
    InMemoryCallRecorder,
    Message,
    ModelIdentity,
    ToolDeclaration,
)
from incident_platform.inference.model import (
    CALL_CANCELLED,
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    CALL_REJECTED,
    CALL_TIMED_OUT,
    INPUT_TOO_LARGE,
    INVALID_ADAPTER_RESPONSE,
    PROVIDER_MISMATCH,
    UNREGISTERED_TOOL_REQUEST,
    SourceToolKind,
)
from incident_platform.inference.openai_responses import (
    OpenAIResponsesAdapter,
    ResponsesHTTPLimits,
)
from incident_platform.inference.port import AdapterResponseRejected
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition
from incident_platform.tracing.model import ToolContract

KEY = "synthetic-test-credential"
HTTP_LIMITS = ResponsesHTTPLimits(max_request_bytes=100_000, max_response_bytes=100_000)


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity: str
    optional: int | None = None


class NestedArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arguments: Arguments
    reference: str = Field(alias="$ref", default="#/not-a-schema-reference")


async def forbidden_handler(*args: object) -> object:
    raise AssertionError("the inference adapter must never execute a tool")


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


def request(**changes: object) -> InferenceRequest:
    raw = make_request(provider="openai").model_dump()
    raw.update(changes)
    return InferenceRequest.model_validate(raw)


def body(**changes: object) -> dict[str, object]:
    result: dict[str, object] = {
        "object": "response",
        "status": "completed",
        "error": None,
        "model": "synthetic-resolved-model",
        "temperature": 0.0,
        "usage": {"input_tokens": 23, "output_tokens": 0},
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "  {raw completion}\n"}],
            }
        ],
    }
    result.update(changes)
    return result


def adapter(
    handler: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]] | None = None,
    *,
    registry: ToolRegistry | None = None,
    http_limits: ResponsesHTTPLimits = HTTP_LIMITS,
    http_progress: Callable[[int | None], None] | None = None,
    parallel_tool_calls: bool | None = None,
    hidden_tool_names: frozenset[str] = frozenset(),
    source_tools_exhausted: Callable[[InferenceRequest], bool] | None = None,
    required_source_tools: Callable[[InferenceRequest], frozenset[str]] | None = None,
    request_json_when_tools_stop: bool = False,
) -> OpenAIResponsesAdapter:
    if handler is None:
        handler = lambda _: httpx.Response(200, json=body())
    return OpenAIResponsesAdapter(
        api_key=SecretStr(KEY),
        registry=registry or ToolRegistry([]),
        http_limits=http_limits,
        transport=httpx.MockTransport(handler),
        http_progress=http_progress,
        parallel_tool_calls=parallel_tool_calls,
        hidden_tool_names=hidden_tool_names,
        source_tools_exhausted=source_tools_exhausted,
        required_source_tools=required_source_tools,
        request_json_when_tools_stop=request_json_when_tools_stop,
    )


async def test_exact_stateless_mapping_and_honest_actual_metadata() -> None:
    requests = []

    def handle(sent: httpx.Request) -> httpx.Response:
        requests.append(sent)
        return httpx.Response(
            200,
            json=body(top_p=0.7, max_output_tokens=512),
            headers={"set-cookie": "secret=previous-response"},
        )

    service = adapter(handle)
    port = make_port(service)
    first = await port.invoke(request())
    second = await port.invoke(request(call_id="call-2"))
    assert first.status == second.status == CALL_COMPLETED
    assert first.completion_text == "  {raw completion}\n"
    assert first.resolved_model == ModelIdentity(
        provider="openai",
        model_id="synthetic-resolved-model",
        revision=None,
        revision_status="unavailable",
    )
    assert first.usage.input_tokens.value == 23
    assert first.usage.output_tokens.value == 0
    assert first.usage.provider_latency_ms.value is None
    effective = {s.name: s for s in first.effective_settings}
    assert effective["seed"].status == "unsupported" and effective["seed"].effective is None
    assert effective["seed"].requested == 7
    assert effective["top_p"].effective == 0.7 and effective["top_p"].requested is None
    for sent in requests:
        assert sent.method == "POST" and str(sent.url) == "https://api.openai.com/v1/responses"
        assert sent.headers["authorization"] == "Bearer " + KEY
        assert "cookie" not in sent.headers
        payload = json.loads(sent.content)
        assert payload == {
            "model": "sample-model",
            "input": [m.model_dump() for m in request().messages],
            "store": False,
            "stream": False,
            "background": False,
            "temperature": 0.0,
            "max_output_tokens": 512,
        }
        assert KEY not in sent.content.decode()
        assert "run-1" not in sent.content.decode()
    assert KEY not in first.model_dump_json()


async def test_concurrent_calls_have_no_cookie_or_conversation_state() -> None:
    seen = []

    async def handle(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        await asyncio.sleep(0)
        return httpx.Response(200, json=body(), headers={"set-cookie": "session=wrong"})

    port = make_port(adapter(handle))
    results = await asyncio.gather(*(port.invoke(request(call_id=f"call-{i}")) for i in range(4)))
    assert all(r.status == CALL_COMPLETED for r in results)
    assert len(seen) == 4
    assert all(
        "cookie" not in r.headers
        and "previous_response_id" not in json.loads(r.content)
        and "conversation" not in json.loads(r.content)
        for r in seen
    )


async def test_missing_observations_are_not_copied_from_requested_settings() -> None:
    result = await make_port(
        adapter(lambda _: httpx.Response(200, json=body(temperature=None, usage=None)))
    ).invoke(request(settings=request().settings.model_dump() | {"seed": None}))
    assert result.status == CALL_COMPLETED
    settings = {s.name: s for s in result.effective_settings}
    assert (
        settings["temperature"].status == settings["max_output_tokens"].status == "provider_managed"
    )
    assert settings["temperature"].effective is None
    assert settings["seed"].status == settings["top_p"].status == "not_requested"
    assert result.usage.input_tokens.value is result.usage.output_tokens.value is None


@pytest.mark.parametrize("hide_dt", [False, True], ids=["show_digital_twin", "hide_digital_twin"])
async def test_openai_hidden_dt_wire_alias_cannot_be_returned(hide_dt: bool) -> None:
    dt = definition(DIGITAL_TWIN_SOURCE_TOOL, SourceToolKind.CASE)
    sop_eval = definition(SOP_CHECK_TOOL, SourceToolKind.CASE)
    sop_missing = definition(SOP_MISSING_FACTS_TOOL, SourceToolKind.CASE)
    source_tools = (dt.declaration, sop_eval.declaration, sop_missing.declaration)

    def handle(sent: httpx.Request) -> httpx.Response:
        payload = json.loads(sent.content)
        assert payload["parallel_tool_calls"] is False
        expected = {
            "tool_1": SOP_CHECK_TOOL,
            "tool_2": SOP_MISSING_FACTS_TOOL,
        }
        if not hide_dt:
            expected["tool_0"] = DIGITAL_TWIN_SOURCE_TOOL
        assert {tool["name"]: tool["description"] for tool in payload["tools"]} == expected
        return httpx.Response(200, json=body(output=[
            {"type": "function_call", "name": "tool_0", "status": "completed", "arguments": "{}"},
        ]))

    original = request(allowed_tools=source_tools)
    service = adapter(
        handle,
        registry=ToolRegistry([dt, sop_eval, sop_missing]),
        parallel_tool_calls=False,
        hidden_tool_names=frozenset({dt.declaration.name}) if hide_dt else frozenset(),
    )
    if hide_dt:
        with pytest.raises(AdapterResponseRejected) as rejected:
            await service.generate(original)
        assert rejected.value.code == UNREGISTERED_TOOL_REQUEST
    else:
        result = await service.generate(original)
        assert tuple(tool.name for tool in result.tool_requests) == (dt.declaration.name,)
    assert original.allowed_tools == source_tools


@pytest.mark.parametrize("parallel_tool_calls", [None, False], ids=["provider-default", "serial"])
async def test_registered_exact_schema_aliases_and_raw_tool_arguments(
    parallel_tool_calls: bool | None,
) -> None:
    a, b = definition("a:b", SourceToolKind.CASE, NestedArguments), definition("a-b")

    def handle(sent: httpx.Request) -> httpx.Response:
        payload = json.loads(sent.content)
        assert payload["top_p"] == 0.5
        if parallel_tool_calls is None:
            assert "parallel_tool_calls" not in payload
        else:
            assert payload["parallel_tool_calls"] is False
        tools = payload["tools"]
        assert [t["name"] for t in tools] == ["tool_0", "tool_1"]
        assert tools[1]["parameters"] == NestedArguments.model_json_schema(mode="validation")
        assert all(t["strict"] is False for t in tools)
        assert tools[0]["parameters"]["required"] == ["entity"]
        return httpx.Response(
            200,
            json=body(
                output=[
                    {"type": "reasoning", "summary": []},
                    {
                        "type": "function_call",
                        "name": "tool_1",
                        "status": "completed",
                        "arguments": " { untrusted: raw } ",
                    },
                ]
            ),
        )

    settings = request().settings.model_dump() | {"top_p": 0.5}
    service = adapter(
        handle, registry=ToolRegistry([a, b]), parallel_tool_calls=parallel_tool_calls,
    )
    result = await make_port(service).invoke(
        request(settings=settings, allowed_tools=(a.declaration, b.declaration))
    )
    assert result.status == CALL_COMPLETED and result.completion_text is None
    assert len(result.tool_requests) == 1
    assert result.tool_requests[0].name == "a:b"
    assert result.tool_requests[0].source_kind is SourceToolKind.CASE
    assert result.tool_requests[0].arguments_json == " { untrusted: raw } "


@pytest.mark.parametrize(
    "change",
    [
        {
            "model": {
                "provider": "openai",
                "model_id": "synthetic",
                "revision": "test_model_weights",
                "revision_status": "pinned",
            }
        },
        {"settings": request().settings.model_dump() | {"temperature": 2.01}},
        {"settings": request().settings.model_dump() | {"max_output_tokens": 15}},
        {"allowed_tools": (ToolDeclaration(name="missing"),)},
    ],
)
async def test_unrepresentable_request_rejects_before_adapter_admission(
    change: dict[str, object],
) -> None:
    recorder = InMemoryCallRecorder()
    service = adapter(lambda _: pytest.fail("HTTP must not be attempted"))
    with pytest.raises(InferenceRequestError) as exc:
        await make_port(service, recorder).invoke(request(**change))
    assert exc.value.violations[0].code == "INVALID_REQUEST"
    assert recorder.results == ()
    assert KEY not in str(exc.value.to_dict())


async def test_complete_resolved_payload_has_exact_existing_input_cap() -> None:
    tool = definition()
    req = request(allowed_tools=(tool.declaration,))
    service = adapter(registry=ToolRegistry([tool]))
    exact = service.input_size(req)
    assert exact > req.input_size()
    rejected = await make_port(
        service, limits=LIMITS.model_copy(update={"max_input_chars": exact - 1})
    ).invoke(req)
    assert rejected.error.code == INPUT_TOO_LARGE and rejected.adapter_invoked is False
    completed = await make_port(
        service, limits=LIMITS.model_copy(update={"max_input_chars": exact})
    ).invoke(req)
    assert completed.status == CALL_COMPLETED


async def test_request_accepts_the_utf8_byte_limit_and_rejects_larger_input() -> None:
    req = request(messages=[{"role": "user", "content": "Tiếng Việt"}])
    sent = []

    def handle(message: httpx.Request) -> httpx.Response:
        sent.append(message.content)
        return httpx.Response(200, json=body())

    await make_port(adapter(handle)).invoke(req)
    cap = len(sent[0])
    good = adapter(handle, http_limits=HTTP_LIMITS.model_copy(update={"max_request_bytes": cap}))
    assert (await make_port(good).invoke(req)).status == CALL_COMPLETED
    bad = adapter(
        lambda _: pytest.fail("no HTTP"),
        http_limits=HTTP_LIMITS.model_copy(update={"max_request_bytes": cap - 1}),
    )
    with pytest.raises(InferenceRequestError):
        await make_port(bad).invoke(req)


@pytest.mark.parametrize(
    "status,code,retryable",
    [
        (301, "openai-http-error", False),
        (400, "openai-http-error", False),
        (408, "openai-http-error", True),
        (429, "openai-rate-limit", True),
        (500, "openai-server-error", True),
    ],
)
async def test_http_failure_is_redacted_and_not_retried(
    status: int, code: str, retryable: bool
) -> None:
    calls = []
    progress: list[int | None] = []

    def handle(sent: httpx.Request) -> httpx.Response:
        assert progress == [None]
        calls.append(sent)
        return httpx.Response(
            status, text=KEY, headers={"location": "https://evil.invalid/", "x-error": KEY}
        )

    result = await make_port(adapter(handle, http_progress=progress.append)).invoke(request())
    assert progress == [None, status]
    assert len(calls) == 1
    assert result.status == CALL_PROVIDER_ERROR and result.adapter_invoked is True
    assert result.error.provider_code == code and result.error.retryable is retryable
    assert KEY not in result.model_dump_json()


@pytest.mark.parametrize("failure", [httpx.ConnectError(KEY), httpx.ReadTimeout(KEY)])
async def test_transport_errors_have_fixed_safe_code(failure: httpx.HTTPError) -> None:
    def handle(_: httpx.Request) -> httpx.Response:
        raise failure

    result = await make_port(adapter(handle)).invoke(request())
    assert result.error.provider_code == "openai-transport-error"
    assert KEY not in result.model_dump_json()


async def test_port_deadline_and_cancellation_propagate_without_http_retries() -> None:
    entered, exited = asyncio.Event(), asyncio.Event()

    async def handle(_: httpx.Request) -> httpx.Response:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            exited.set()
        raise AssertionError("unreachable")

    recorder = InMemoryCallRecorder()
    port = make_port(adapter(handle), recorder)
    task = asyncio.create_task(port.invoke(request()))
    await entered.wait()
    task.cancel("original cancellation")
    with pytest.raises(asyncio.CancelledError, match="original cancellation"):
        await task
    await exited.wait()
    assert recorder.results[0].status == CALL_CANCELLED
    assert recorder.results[0].usage.input_tokens.value is None
    exited.clear()
    result = await port.invoke(request(call_id="timeout", timeout_ms=5))
    await exited.wait()
    assert result.status == CALL_TIMED_OUT and result.error.code == "TIMEOUT"


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks
        self.read = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            self.read += 1
            yield chunk


async def test_oversize_response_is_rejected_without_reading_the_rest() -> None:
    stream = Chunks([b"{", b"x" * 20, b"not-read"])
    service = adapter(
        lambda _: httpx.Response(200, stream=stream),
        http_limits=HTTP_LIMITS.model_copy(update={"max_response_bytes": 20}),
    )
    result = await make_port(service).invoke(request())
    assert result.error.code == "OUTPUT_TOO_LARGE" and stream.read == 2
    assert result.usage.input_tokens.value is None
    raw = json.dumps(body()).encode()
    result = await make_port(
        adapter(
            lambda _: httpx.Response(200, content=raw),
            http_limits=HTTP_LIMITS.model_copy(update={"max_response_bytes": len(raw)}),
        )
    ).invoke(request())
    assert result.status == CALL_COMPLETED


@pytest.mark.parametrize(
    "raw",
    [
        b'{"secret":"a","secret":"b"}',
        b'{"x":NaN}',
        b"null",
        b'"\\ud800"',
        b"\xff",
        b"{",
        b"[" * 65 + b"]" * 65,
    ],
)
async def test_strict_json_failure_is_safe(raw: bytes) -> None:
    result = await make_port(adapter(lambda _: httpx.Response(200, content=raw))).invoke(request())
    assert result.status == CALL_REJECTED and result.error.code == INVALID_ADAPTER_RESPONSE
    assert result.completion_text is None and KEY not in result.model_dump_json()


async def test_nonidentity_encoding_is_rejected_before_reading() -> None:
    stream = Chunks([b"not valid gzip"])
    result = await make_port(
        adapter(lambda _: httpx.Response(200, stream=stream, headers={"content-encoding": "gzip"}))
    ).invoke(request())
    assert result.error.code == INVALID_ADAPTER_RESPONSE and stream.read == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"object": "other"},
        {"status": "incomplete"},
        {"error": {"message": KEY}},
        {"model": 42},
        {"usage": []},
        {"usage": {"input_tokens": True}},
        {"usage": {"input_tokens": -1}},
        {"temperature": "0.5"},
        {"output": []},
        {"output": None},
        {"output": [1]},
        {"output": [{"type": "unknown", "message": KEY}]},
        {"output": [{"type": "reasoning"}]},
        {"output": [{"type": "message", "role": "user", "status": "completed", "content": []}]},
        {
            "output": [
                {"type": "message", "role": "assistant", "status": "completed", "content": None}
            ]
        },
        {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "refusal", "refusal": KEY}],
                }
            ]
        },
        {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": 42}],
                }
            ]
        },
    ],
)
async def test_malformed_or_unsupported_response_never_becomes_completed(
    changes: dict[str, object],
) -> None:
    result = await make_port(adapter(lambda _: httpx.Response(200, json=body(**changes)))).invoke(
        request()
    )
    assert result.status == CALL_REJECTED and result.error.code == INVALID_ADAPTER_RESPONSE
    assert result.adapter_invoked is True
    assert result.completion_text is None and result.tool_requests == ()
    assert KEY not in result.model_dump_json()
    if changes.keys().isdisjoint({"model", "usage", "temperature"}):
        assert result.usage.input_tokens.value == 23


@pytest.mark.parametrize(
    "call,code",
    [
        (
            {"name": "unknown", "status": "completed", "arguments": "{}"},
            UNREGISTERED_TOOL_REQUEST,
        ),
        ({"name": 12, "status": "completed", "arguments": "{}"}, UNREGISTERED_TOOL_REQUEST),
        (
            {"name": "tool_0", "status": "in_progress", "arguments": "{}"},
            INVALID_ADAPTER_RESPONSE,
        ),
        (
            {"name": "tool_0", "status": "completed", "arguments": "{}", "version": "other"},
            INVALID_ADAPTER_RESPONSE,
        ),
        (
            {"name": "tool_0", "status": "completed", "arguments": "{}", "source_kind": "case_sources"},
            INVALID_ADAPTER_RESPONSE,
        ),
        ({"name": "tool_0", "status": "completed", "arguments": {}}, INVALID_ADAPTER_RESPONSE),
        ({"name": "tool_0", "status": "completed"}, INVALID_ADAPTER_RESPONSE),
    ],
)
async def test_invalid_tool_calls_keep_metadata_but_never_dispatch(
    call: dict[str, object], code: str
) -> None:
    tool = definition()
    result = await make_port(
        adapter(
            lambda _: httpx.Response(200, json=body(output=[{"type": "function_call"} | call])),
            registry=ToolRegistry([tool]),
        )
    ).invoke(request(allowed_tools=(tool.declaration,)))
    assert result.error.code == code and result.tool_requests == ()
    assert result.usage.input_tokens.value == 23


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array"},
        {"type": "object", "$ref": "https://evil.invalid/x"},
        {"type": "object", "$ref": "#/$defs/missing"},
        {"type": "object", "$ref": 7},
        {"type": "object", "$ref": "#/bad~2pointer"},
        {"type": "object", "$ref": "#/title", "title": "not a schema"},
        {"type": "object", "$id": "https://evil.invalid/"},
        {"type": "object", "properties": []},
        {"type": "object", "anyOf": {}},
        {"type": "object", "items": 3},
        {"type": "object", "default": float("nan")},
    ],
)
async def test_bad_registry_schema_is_invalid_request_before_http(schema: object) -> None:
    class Broken(Arguments):
        @classmethod
        def model_json_schema(cls, *args: object, **kwargs: object):
            return schema

    tool = definition(input_type=Broken)
    recorder = InMemoryCallRecorder()
    with pytest.raises(InferenceRequestError) as exc:
        await make_port(
            adapter(lambda _: pytest.fail("no HTTP"), registry=ToolRegistry([tool])), recorder
        ).invoke(request(allowed_tools=(tool.declaration,)))
    assert recorder.results == () and exc.value.violations[0].code == "INVALID_REQUEST"


@pytest.mark.parametrize("key", ["", "bad\nkey", "space key", "non-ascii-ä"])
def test_credential_configuration_has_safe_errors(key: str) -> None:
    with pytest.raises(ValueError, match="API key format is invalid"):
        OpenAIResponsesAdapter(
            api_key=SecretStr(key), registry=ToolRegistry([]), http_limits=HTTP_LIMITS
        )


def test_explicit_secret_type_is_required() -> None:
    with pytest.raises(TypeError, match="explicit secret"):
        OpenAIResponsesAdapter(
            api_key=cast(SecretStr, "plaintext"), registry=ToolRegistry([]), http_limits=HTTP_LIMITS
        )


class RejectedAdapter:
    provider = "openai"

    def __init__(self, rejection: AdapterResponseRejected):
        self.rejection = rejection

    async def generate(self, _: InferenceRequest) -> AdapterResponse:
        raise self.rejection


async def test_rejection_metadata_is_revalidated_without_content_forwarding() -> None:
    good = await adapter().generate(request())
    bad = good.model_copy(
        update={"usage": good.usage.model_copy(update={"input_tokens": "secret"})}
    )
    rejection = AdapterResponseRejected("OUTPUT_TOO_LARGE", bad)
    result = await make_port(RejectedAdapter(rejection)).invoke(request())
    assert result.error.code == INVALID_ADAPTER_RESPONSE
    assert result.resolved_model is None and result.usage.input_tokens.value is None
    assert result.completion_text is None
    rejection = AdapterResponseRejected("OUTPUT_TOO_LARGE", good)
    result = await make_port(RejectedAdapter(rejection)).invoke(request())
    assert result.error.code == "OUTPUT_TOO_LARGE" and result.usage.input_tokens.value == 23
    assert result.completion_text is None


async def test_rejection_private_extras_subclasses_and_wrong_echoes_are_not_silently_dropped() -> (
    None
):
    good = await adapter().generate(request())

    class Extended(AdapterResponse):
        secret: str = KEY

    private = good.model_copy()
    object.__setattr__(private, "__pydantic_private__", {KEY: KEY})
    bad_echo = good.model_copy(
        update={
            "effective_settings": tuple(
                s.model_copy(update={"requested": 1.0}) if s.name == "temperature" else s
                for s in good.effective_settings
            )
        }
    )
    for bad in (Extended.model_validate(good.model_dump()), private, bad_echo):
        rejection = AdapterResponseRejected("OUTPUT_TOO_LARGE", bad)
        result = await make_port(RejectedAdapter(rejection)).invoke(request())
        assert result.error.code == INVALID_ADAPTER_RESPONSE
        assert result.effective_settings == () and KEY not in result.model_dump_json()
    rejection = AdapterResponseRejected("OUTPUT_TOO_LARGE", good)
    rejection.code = cast(object, {KEY: KEY})
    result = await make_port(RejectedAdapter(rejection)).invoke(request())
    assert result.error.code == INVALID_ADAPTER_RESPONSE


async def test_input_sizing_seam_rejects_invalid_accounting_before_generate() -> None:
    class BadSize(RejectedAdapter):
        def input_size(self, _: InferenceRequest):
            return True

    with pytest.raises(InferenceRequestError):
        await make_port(BadSize(AdapterResponseRejected("OUTPUT_TOO_LARGE"))).invoke(request())


async def test_documented_function_call_without_optional_status_is_supported() -> None:
    # Official guide sample: id/call_id/type/name/arguments, no item status.
    tool = definition()
    output = [
        {
            "id": "fc_12345xyz",
            "call_id": "call_12345xyz",
            "type": "function_call",
            "name": "tool_0",
            "arguments": '{"entity":"synthetic"}',
        }
    ]
    result = await make_port(
        adapter(
            lambda _: httpx.Response(200, json=body(output=output)), registry=ToolRegistry([tool])
        )
    ).invoke(request(allowed_tools=(tool.declaration,)))
    assert result.status == CALL_COMPLETED and result.tool_requests[0].source_kind is None


@pytest.mark.parametrize("status", [None, "incomplete"])
async def test_unfinished_tool_status_fails_even_when_absent_status_is_allowed(
    status: object,
) -> None:
    tool = definition()
    output = [{"type": "function_call", "name": "tool_0", "status": status, "arguments": "{}"}]
    result = await make_port(
        adapter(
            lambda _: httpx.Response(200, json=body(output=output)), registry=ToolRegistry([tool])
        )
    ).invoke(request(allowed_tools=(tool.declaration,)))
    assert result.error.code == INVALID_ADAPTER_RESPONSE


async def test_actual_http_result_reaches_opt_in_action_trace() -> None:
    from test_action_trace_runtime import new_session, scope, traced

    session = new_session()
    result = await traced(session, adapter()).invoke(request(), scope=scope())
    assert result.status == CALL_COMPLETED
    observation = session.seal().events[-1].details.result.inference
    assert observation.adapter_invoked is True
    assert observation.resolved_model == result.resolved_model
    assert observation.usage.output_tokens.value == 0
    assert observation.usage.provider_latency_ms.value is None


async def test_actual_protocol_rejection_reaches_trace_without_raw_rejected_content() -> None:
    from test_action_trace_runtime import new_session, scope, traced

    session = new_session()
    service = adapter(
        lambda _: httpx.Response(200, json=body(output=[{"type": "refusal", "text": KEY}]))
    )
    result = await traced(session, service).invoke(request(), scope=scope())
    trace = session.seal()
    observation = trace.events[-1].details.result.inference
    assert result.status == CALL_REJECTED and observation.adapter_invoked is True
    assert observation.usage.input_tokens.value == 23
    assert KEY not in trace.model_dump_json()


async def test_mutated_registry_contract_and_invalid_direct_request_are_safe() -> None:
    tool = definition()
    registry = ToolRegistry([tool])
    object.__setattr__(tool.input_contract, "__pydantic_private__", {KEY: KEY})
    service = adapter(lambda _: pytest.fail("no HTTP"), registry=registry)
    with pytest.raises(InferenceRequestError) as exc:
        await make_port(service).invoke(request(allowed_tools=(tool.declaration,)))
    assert KEY not in str(exc.value.to_dict())
    with pytest.raises(InferenceRequestError):
        await service.generate(request().model_copy(update={"messages": ()}))
    with pytest.raises(InferenceRequestError):
        await service.generate(make_request(provider="fake"))


async def test_rejection_metadata_provider_mismatch_uses_existing_port_guard() -> None:
    good = await adapter().generate(request())
    metadata = good.model_copy(
        update={
            "resolved_model": ModelIdentity(
                provider="different",
                model_id="synthetic",
                revision=None,
                revision_status="unavailable",
            )
        }
    )
    result = await make_port(
        RejectedAdapter(AdapterResponseRejected("OUTPUT_TOO_LARGE", metadata))
    ).invoke(request())
    assert result.error.code == PROVIDER_MISMATCH and result.usage.input_tokens.value == 23
    assert result.completion_text is None


async def test_generated_reference_schema_keeps_optional_fields_and_pointer_escapes() -> None:
    class Schema(Arguments):
        @classmethod
        def model_json_schema(cls, *args: object, **kwargs: object) -> dict[str, object]:
            return {
                "type": "object",
                "$defs": {"with/~name": {"type": "string"}},
                "properties": {"value": {"$ref": "#/$defs/with~1~0name"}},
                "allOf": [True],
                "additionalProperties": False,
            }

    tool = definition(input_type=Schema)
    result = await make_port(adapter(registry=ToolRegistry([tool]))).invoke(
        request(allowed_tools=(tool.declaration,))
    )
    assert result.status == CALL_COMPLETED


async def test_missing_effective_fields_and_multi_message_raw_output_remain_honest() -> None:
    response = body(
        output=[
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "first\n"}],
            },
            {"type": "reasoning", "summary": [{"text": KEY}]},
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "second"}],
            },
        ]
    )
    response.pop("temperature")
    response.pop("usage")
    result = await make_port(adapter(lambda _: httpx.Response(200, json=response))).invoke(
        request()
    )
    assert result.completion_text == "first\nsecond" and result.finish_reason is None
    assert result.usage.output_tokens.value is None and KEY not in result.model_dump_json()


async def test_downstream_recorder_failure_still_propagates_with_http_adapter() -> None:
    class Recorder:
        def record(self, _: object) -> None:
            raise RuntimeError("application recorder failed")

    with pytest.raises(RuntimeError, match="application recorder failed"):
        await make_port(adapter(), Recorder()).invoke(request())


async def test_preflight_rejection_traceback_does_not_echo_invalid_request_values() -> None:
    malformed = request().model_copy(update={"messages": KEY})
    service = adapter(lambda _: pytest.fail("no HTTP"))
    with pytest.raises(InferenceRequestError) as caught:
        await service.generate(malformed)
    assert KEY not in "".join(traceback.format_exception(caught.value))
    assert KEY not in str(caught.value.to_dict())


async def test_serial_policy_rejects_parallel_model_output_before_source_dispatch() -> None:
    registry = ToolRegistry([definition()])

    def handle(sent: httpx.Request) -> httpx.Response:
        payload = json.loads(sent.content)
        assert payload["parallel_tool_calls"] is False
        alias = payload["tools"][0]["name"]
        return httpx.Response(200, json=body(output=[
            {"type": "function_call", "name": alias, "arguments": '{"entity":"one"}'},
            {"type": "function_call", "name": alias, "arguments": '{"entity":"two"}'},
        ]))

    result = await make_port(
        adapter(handle, registry=registry, parallel_tool_calls=False)
    ).invoke(request(allowed_tools=(definition().declaration,)))
    assert result.status != CALL_COMPLETED
    assert result.adapter_invoked
    assert not result.tool_requests


async def test_tool_limit_leaves_the_last_call_for_the_reply() -> None:
    tool = definition()
    seen = []

    def handle(sent: httpx.Request) -> httpx.Response:
        payload = json.loads(sent.content)
        assert payload["parallel_tool_calls"] is False
        assert len(payload["tools"]) == 1
        seen.append(payload)
        if len(seen) == 1:
            assert "tool_choice" not in payload
            return httpx.Response(200, json=body(output=[
                {"type": "function_call", "name": "tool_0", "arguments": '{"entity":"one"}'},
            ]))
        assert payload["tool_choice"] == "none"
        assert payload["tools"] == seen[0]["tools"]
        return httpx.Response(200, json=body())

    port = make_port(adapter(handle, registry=ToolRegistry([tool]), parallel_tool_calls=False,
                            source_tools_exhausted=lambda req: source_tools_exhausted(req, max_tool_rounds=1, max_tool_attempts=3)))

    def reasoning(call_id: str, rounds: int) -> InferenceRequest:
        return request(call_id=call_id, allowed_tools=(tool.declaration,), messages=(
            Message(role="system", content="fixture reasoning"),
            Message(role="user", content=json.dumps({
                "input_kind": "model_source_inputs",
                "tool_rounds": rounds,
                "prior_tool_results": [{}] * rounds,
            })),
        ))

    first = await port.invoke(reasoning("call-1", 0))
    final = await port.invoke(reasoning("call-2", 1))
    assert first.status == final.status == CALL_COMPLETED
    assert len(first.tool_requests) == 1 and not final.tool_requests
    assert final.completion_text == "  {raw completion}\n"
    assert len(seen) == 2


async def test_source_choice_respects_digital_twin_order_and_call_limit() -> None:
    dt = definition(DIGITAL_TWIN_SOURCE_TOOL, SourceToolKind.CASE)
    sop = definition(SOP_CHECK_TOOL, SourceToolKind.CASE)
    missing = definition(SOP_MISSING_FACTS_TOOL, SourceToolKind.CASE)
    registry = ToolRegistry([dt, sop, missing])
    seen: list[object] = []

    def dispatch(off: bool, observations: tuple[str, ...], response_alias: str | None):
        def handle(sent: httpx.Request) -> httpx.Response:
            payload = json.loads(sent.content)
            seen.append(payload.get("tool_choice"))
            assert payload["parallel_tool_calls"] is False
            if off:
                assert all(tool["name"] != "tool_0" for tool in payload["tools"])
            if response_alias is None:
                return httpx.Response(200, json=body())
            return httpx.Response(200, json=body(output=[{
                "type": "function_call", "name": response_alias,
                "status": "completed", "arguments": "{}",
            }]))

        material = {
            "input_kind": MODEL_SOURCE_INPUT_KIND,
            "tool_rounds": len(observations),
            "source_resources": {"dt": [] if off else ["dt-location-0"], "sop": ["sop-main"]},
            "source_observations": [{"operation": operation} for operation in observations],
            "prior_tool_results": [{} for _ in observations],
        }
        service = adapter(
            handle, registry=registry, parallel_tool_calls=False,
            hidden_tool_names=frozenset({dt.declaration.name}) if off else frozenset(),
            source_tools_exhausted=lambda req: source_tools_exhausted(
                req, max_tool_rounds=2, max_tool_attempts=2,
            ),
            required_source_tools=lambda req: required_sop_tools(req, max_tool_attempts=2),
        )
        original = request(
            messages=(Message(role="system", content="Return JSON."),
                      Message(role="user", content=json.dumps(material))),
            allowed_tools=(dt.declaration, sop.declaration, missing.declaration),
        )
        return service.generate(original)

    assert (await dispatch(False, (), "tool_0")).tool_requests[0].name == dt.declaration.name
    assert (await dispatch(False, (READ_DIGITAL_TWIN,), "tool_1")).tool_requests[0].name == sop.declaration.name
    assert (await dispatch(False, (READ_DIGITAL_TWIN, CHECK_SOP), None)).completion_text is not None
    assert (await dispatch(True, (), "tool_1")).tool_requests[0].name == sop.declaration.name
    assert (await dispatch(True, (CHECK_SOP,), None)).completion_text is not None
    with pytest.raises(AdapterResponseRejected) as rejected:
        await dispatch(True, (), None)
    assert rejected.value.code == INVALID_ADAPTER_RESPONSE
    exact_sop = {"type": "function", "name": "tool_1"}
    assert seen == [
        {"type": "allowed_tools", "mode": "required", "tools": [
            {"type": "function", "name": "tool_0"}, exact_sop,
        ]},
        exact_sop, "none", exact_sop, None, exact_sop,
    ]


async def test_openai_error_keeps_only_allowed_error_details() -> None:
    private = "not-a-public-provider-value"
    variants = (
        (body(status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
         "incomplete_max_output_tokens"),
        (body(status="incomplete", incomplete_details={"reason": "content_filter"}),
         "incomplete_content_filter"),
        (body(status="incomplete", incomplete_details={"reason": private}), "incomplete_other"),
        (body(output=[{"type": "message", "role": "assistant", "status": "completed",
                       "content": [{"type": "refusal", "refusal": private}]}]), "refusal"),
        (body(output=[{"type": private}]), "response_envelope_invalid"),
    )
    for document, subtype in variants:
        def handle(_request: httpx.Request, response: dict[str, object] = document) -> httpx.Response:
            return httpx.Response(200, json=response)

        result = await make_port(adapter(handle)).invoke(request())
        assert result.status == CALL_REJECTED and result.error is not None
        assert (result.error.code, result.error.provider_code) == (INVALID_ADAPTER_RESPONSE, subtype)
        assert result.completion_text is None and not result.tool_requests
        assert private not in result.model_dump_json()

@pytest.mark.parametrize("hide_dt", [False, True], ids=["show_digital_twin", "hide_digital_twin"])
async def test_request_asks_for_json_when_tools_stop(hide_dt: bool) -> None:
    dt = definition(DIGITAL_TWIN_SOURCE_TOOL, SourceToolKind.CASE)
    sop = definition(SOP_CHECK_TOOL, SourceToolKind.CASE)
    sent = []
    def handle(wire: httpx.Request) -> httpx.Response:
        sent.append(json.loads(wire.content))
        return httpx.Response(200, json=body())

    original = request(allowed_tools=(dt.declaration, sop.declaration))
    for enabled, exhausted, no_tools in ((True, False, False), (True, True, False),
                                          (False, True, False), (True, True, True)):
        service = adapter(handle, registry=ToolRegistry([dt, sop]),
                          hidden_tool_names=frozenset({dt.declaration.name}) if hide_dt else frozenset(),
                          source_tools_exhausted=lambda _, exhausted=exhausted: exhausted,
                          request_json_when_tools_stop=enabled)
        candidate = original.model_copy(update={"allowed_tools": ()}) if no_tools else original
        await service.generate(candidate)
    assert "tool_choice" not in sent[0] and "text" not in sent[0]
    assert sent[1]["tool_choice"] == "none"
    assert sent[1]["text"] == {"format": {"type": "json_object"}}
    assert sent[2]["tool_choice"] == "none" and "text" not in sent[2]
    assert "tool_choice" not in sent[3] and "text" not in sent[3]


async def test_transport_observations_split_headers_parse_and_application_deadline() -> None:
    from incident_platform.inference.model_reply_progress import watch_responses_progress

    events = []
    requests_seen = 0

    async def handler(outbound: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        trace = outbound.extensions["trace"]
        for name in ("connection.connect_tcp.started", "http11.send_request_headers.started",
                     "http11.receive_response_headers.started"):
            await trace(name, {"private": "do-not-log-this-value"})
        if requests_seen == 2:
            await asyncio.Event().wait()
        return httpx.Response(200, json=body())

    port = make_port(adapter(handler))
    with watch_responses_progress(events.append):
        first = await port.invoke(request(timeout_ms=500))
        raw = request(timeout_ms=100).model_dump()
        raw["context"] = raw["context"] | {"role": ROLE_VERIFICATION}
        second = await port.invoke(InferenceRequest.model_validate(raw))
    assert first.status == CALL_COMPLETED
    assert second.status == CALL_TIMED_OUT
    first_events = [event for event in events if event["call_index"] == 1]
    second_events = [event for event in events if event["call_index"] == 2]
    assert [event["stage"] for event in first_events[:-1]] == [
        "request_validation", "adapter_task_scheduled", "adapter_started", "await_transport",
        "connect_tcp", "write_request", "await_response_headers", "headers_received",
        "read_response_body", "parse_response",
    ]
    assert first_events[-1]["phase"] == "reasoning"
    observed = second_events[-1]
    assert observed["phase"] == "verification"
    assert observed["termination"] == "application_model_call_deadline"
    assert observed["stage"] == "await_response_headers" and not observed["http_headers_observed"]
    assert observed["application_call_timeout_ms"] == 100
    assert observed["exception_class"] == "TimeoutError"
    assert "do-not-log-this-value" not in json.dumps(events)


async def test_response_body_timeout_after_success_headers_keeps_run_details() -> None:
    from incident_platform.inference.model_reply_progress import (
        observe_benchmark_transport_attempt,
        watch_responses_progress,
    )

    class NeverBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            await asyncio.Event().wait()
            yield b"{}"

    async def handler(_outbound: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=NeverBody())

    events = []
    port = make_port(adapter(handler))
    with watch_responses_progress(events.append), observe_benchmark_transport_attempt(
        case_id="smoke-in-corridor-complete-evidence", condition="on", baseline=B4, repetition=1, attempt=2,
    ):
        result = await port.invoke(request(timeout_ms=100))
    assert result.status == CALL_TIMED_OUT
    assert any(event["stage"] == "headers_received" and event["http_status"] == 200 for event in events)
    decision_state = events[-1]
    assert decision_state["stage"] == "read_response_body"
    assert decision_state["http_headers_observed"] and decision_state["http_status"] == 200
    assert decision_state["termination"] == "application_model_call_deadline"
    assert (decision_state["case_id"], decision_state["condition"], decision_state["baseline"], decision_state["repetition"],
            decision_state["attempt"], decision_state["case_call_index"]) == ("smoke-in-corridor-complete-evidence", "on", B4, 1, 2, 1)
    assert not any(event["stage"] == "parse_response" for event in events)


@pytest.mark.parametrize("enabled", [False, True])
async def test_json_response_format_keeps_role_tools_available(enabled: bool) -> None:
    dt = definition()
    sent = []

    def handle(wire: httpx.Request) -> httpx.Response:
        sent.append(json.loads(wire.content))
        return httpx.Response(200, json=body(output=[{
            "type": "function_call", "id": "function-test", "call_id": "provider-call",
            "name": "tool_0", "arguments": '{"entity":"point"}', "status": "completed",
        }]))

    service = OpenAIResponsesAdapter(
        api_key=SecretStr(KEY), registry=ToolRegistry([dt]), http_limits=HTTP_LIMITS,
        transport=httpx.MockTransport(handle), json_object_responses=enabled,
    )
    original = request(allowed_tools=(dt.declaration,))
    candidate = original.model_copy(update={"context": original.context.model_copy(update={"role": "planning"})})
    result = await service.generate(candidate)
    assert sent[0]["tools"][0]["name"] == "tool_0"
    assert "tool_choice" not in sent[0]
    assert result.tool_requests[0].name == dt.declaration.name
    assert result.tool_requests[0].arguments_json == '{"entity":"point"}'
    if enabled:
        assert sent[0]["text"] == {"format": {"type": "json_object"}}
    else:
        assert "text" not in sent[0]


@pytest.mark.parametrize("role", ["planning", "evidence_checking", "situation_assessment"])
async def test_building_roles_use_assigned_state_in_strict_response_schema(role):
    from incident_platform.buildings.analysis.environment_setup import building_response_schema
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.contracts.artifact_references import (
        JSON_FORMAT_RFC8785,
        SHA256_ALGORITHM,
    )
    from incident_platform.inference.model import Message

    sent = []
    def handle(actual):
        sent.append(json.loads(actual.content))
        return httpx.Response(200, json=body())

    actual = request()
    context = actual.context.model_copy(update={"role": role, "state_version": 3})
    basis = {
        "schema_id": "incident_state", "run_id": context.run_id,
        "incident_id": context.incident_id, "state_version": context.state_version,
        "state_hash": {"value": hash_bytes(b"checked state"),
                       "hash_algorithm": SHA256_ALGORITHM, "json_format": JSON_FORMAT_RFC8785},
    }
    actual = actual.model_copy(update={"context": context, "messages": (
        Message(role="user", content=json.dumps({"role_input": {"basis": basis}})),
    )})
    client = OpenAIResponsesAdapter(
        api_key=SecretStr(KEY), registry=ToolRegistry([]), http_limits=HTTP_LIMITS,
        transport=httpx.MockTransport(handle), json_object_responses=True,
        response_schema=building_response_schema,
    )
    await client.generate(actual)
    fmt = sent[0]["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    schema = fmt["schema"]
    assigned = schema["properties"]["basis"]["properties"]
    assert assigned["state_hash"]["properties"]["value"]["enum"] == [basis["state_hash"]["value"]]
    assert assigned["state_version"]["enum"] == [3]
    assert schema["properties"]["role_id"]["enum"] == [role]
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["ReplyOutcome"]["required"].count("operator_decision_requested") == 1
    assert "oneOf" not in json.dumps(schema)
    assert "discriminator" not in json.dumps(schema)
