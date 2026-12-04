"""Modal protocol tests use synthetic credentials and MockTransport only."""

import asyncio
import json
import traceback
from collections.abc import Awaitable, Callable
from typing import cast

import httpx
import pytest
from pydantic import SecretStr
from test_inference_port import make_port, make_request
from test_openai_responses_adapter import Chunks, NestedArguments, definition

from incident_platform.inference import (
    InferenceRequest,
    InferenceRequestError,
    InMemoryCallRecorder,
    ModelIdentity,
    ToolDeclaration,
)
from incident_platform.inference.modal_chat import (
    EndpointKind,
    ModalChatAdapter,
    ModalChatLimits,
    OutputTokenField,
    ReasoningEffort,
    TransportSecurity,
)
from incident_platform.inference.model import (
    CALL_CANCELLED,
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    CALL_REJECTED,
    CALL_TIMED_OUT,
    INVALID_ADAPTER_RESPONSE,
    UNREGISTERED_TOOL_REQUEST,
    SourceToolKind,
)
from incident_platform.inference.port import ProviderError
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition

KEY = "synthetic-modal-test-credential"
ENDPOINT = "https://synthetic-endpoint.invalid"
MODEL = make_request(provider="modal").model
LIMITS = ModalChatLimits(max_request_bytes=100000, max_response_bytes=100000,
                        max_output_tokens=512, max_timeout_ms=60000)


def body(**changes: object) -> dict[str, object]:
    return {
        "object": "chat.completion", "model": MODEL.model_id,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "  {raw completion}\n"}}],
        "usage": {"prompt_tokens": 23, "completion_tokens": 0},
    } | changes


def adapter(
    handler: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]] | None = None,
    *, tools: tuple[ToolDefinition, ...] = (), limits: ModalChatLimits = LIMITS,
    endpoint: str = ENDPOINT, allowed: tuple[str, ...] = (ENDPOINT,),
    output_field: OutputTokenField = "max_tokens", key: str = KEY,
    resolved: tuple[str, ...] = (MODEL.model_id,),
    enable_thinking: bool | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    endpoint_kind: EndpointKind = "service_root",
    transport_security: TransportSecurity = "https",
    http_progress: Callable[[int | None], None] | None = None,
) -> ModalChatAdapter:
    if handler is None:
        handler = lambda _: httpx.Response(200, json=body())
    return ModalChatAdapter(
        endpoint_url=endpoint, allowed_endpoint_urls=allowed, api_key=SecretStr(key),
        model=MODEL, allowed_resolved_model_ids=resolved, output_token_field=output_field,
        registry=ToolRegistry(list(tools)), catalog=tuple(t.declaration for t in tools),
        limits=limits, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
        endpoint_kind=endpoint_kind, transport_security=transport_security,
        transport=httpx.MockTransport(handler),
        http_progress=http_progress,
    )


def request(service: ModalChatAdapter, **changes: object) -> InferenceRequest:
    original = InferenceRequest.model_validate(make_request(provider="modal").model_dump() | changes)
    settings = original.settings.model_dump() | {
        "settings_id": service.settings_id(original.settings, original.allowed_tools),
    }
    return InferenceRequest.model_validate(original.model_dump() | {"settings": settings})


@pytest.mark.parametrize("output_field", ["max_tokens", "max_completion_tokens"])
async def test_exact_wire_and_no_cookie_or_conversation_carryover(output_field: OutputTokenField) -> None:
    seen: list[httpx.Request] = []

    def handle(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        return httpx.Response(200, json=body(), headers={"set-cookie": "wrong=previous"})

    service = adapter(handle, output_field=output_field)
    original = request(service)
    results = await asyncio.gather(*(make_port(service).invoke(request(service, call_id=f"call-{i}")) for i in range(2)))
    assert all(r.status == CALL_COMPLETED for r in results)
    assert results[0].completion_text == "  {raw completion}\n"
    assert results[0].usage.output_tokens.value == 0
    assert results[0].usage.provider_latency_ms.value is None
    assert results[0].resolved_model.revision is None
    assert results[0].resolved_model.revision_status == "unavailable"
    settings = {s.name: s for s in results[0].effective_settings}
    assert settings["top_p"].status == "not_requested"
    assert settings["seed"].status == "provider_managed" and settings["seed"].effective is None
    for sent in seen:
        assert str(sent.url) == ENDPOINT + "/v1/chat/completions"
        assert sent.headers["authorization"] == "Bearer " + KEY
        assert "cookie" not in sent.headers
        assert json.loads(sent.content) == {
            "model": MODEL.model_id, "messages": [m.model_dump() for m in original.messages],
            "stream": False, "store": False, "n": 1, output_field: 512,
            "temperature": 0.0, "seed": 7,
        }
    assert KEY not in json.dumps(service.transport_identity(original.settings))
    assert KEY not in results[0].model_dump_json()


async def test_shared_catalog_identity_and_subset_aliases_keep_untrusted_arguments() -> None:
    first, second = definition("a-tool"), definition("z-tool", SourceToolKind.CASE, NestedArguments)
    seen: list[dict[str, object]] = []

    def handle(sent: httpx.Request) -> httpx.Response:
        document = json.loads(sent.content)
        seen.append(document)
        if "tools" not in document:
            return httpx.Response(200, json=body())
        assert document["tools"][0]["function"]["name"] == "tool_1"
        assert document["tools"][0]["function"]["parameters"] == NestedArguments.model_json_schema()
        return httpx.Response(200, json=body(choices=[{
            "index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "opaque-call", "type": "function",
                    "function": {"name": "tool_1", "arguments": " {untrusted raw} "},
                }],
            },
        }]))

    service = adapter(handle, tools=(second, first))
    role = request(service, allowed_tools=(second.declaration,))
    verifier = request(service)
    assert role.settings.settings_id == verifier.settings.settings_id
    result = await make_port(service).invoke(role)
    assert result.status == CALL_COMPLETED
    assert result.tool_requests[0].name == second.declaration.name
    assert result.tool_requests[0].source_kind is SourceToolKind.CASE
    assert result.tool_requests[0].arguments_json == " {untrusted raw} "
    assert (await make_port(service).invoke(verifier)).status == CALL_COMPLETED
    assert "tools" not in seen[1]


async def test_explicit_response_alias_and_missing_usage_are_honest() -> None:
    service = adapter(lambda _: httpx.Response(200, json=body(model="underlying-model", usage=None)),
                      resolved=("underlying-model",))
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_COMPLETED
    assert result.requested_model.model_id == MODEL.model_id
    assert result.resolved_model.model_id == "underlying-model"
    assert result.usage.input_tokens.value is result.usage.output_tokens.value is None
    assert all(s.effective is None for s in result.effective_settings)


@pytest.mark.parametrize("endpoint", ["http://synthetic.invalid", "https://user:secret@host.invalid",
                                      "https://host.invalid?q=secret", "https://host.invalid#secret",
                                      "https://host.invalid/", "https://host.invalid\n"])
def test_endpoint_rejection_does_not_echo_unsafe_configuration(endpoint: str) -> None:
    with pytest.raises(ValueError) as error:
        adapter(endpoint=endpoint, allowed=(endpoint,))
    assert "secret" not in "".join(traceback.format_exception(error.value))


def test_allowlist_and_plaintext_credentials_are_not_inferred() -> None:
    with pytest.raises(ValueError, match="allowlisted"):
        adapter(endpoint="https://another.invalid")
    for key in ("", "bad\nkey", "space key"):
        with pytest.raises(ValueError, match="credential format"):
            adapter(key=key)


@pytest.mark.parametrize(
    "endpoint", ["http://127.0.0.1:20128/v1", "http://localhost:20128/v1"]
)
async def test_loopback_http_keeps_request_limits_and_records_usage(endpoint: str) -> None:
    service = adapter(
        endpoint=endpoint,
        allowed=(endpoint,),
        endpoint_kind="api_base",
        transport_security="loopback_http",
    )

    result = await make_port(service).invoke(request(service))

    assert result.status == CALL_COMPLETED
    identity = service.transport_identity(request(service).settings)
    assert identity["endpoint"] == endpoint + "/chat/completions"
    assert identity["transport_security"] == "loopback_http"


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.invalid/v1",
        "http://192.0.2.1:20128/v1",
        "https://synthetic-endpoint.invalid/v1",
    ],
)
def test_loopback_http_mode_rejects_public_dns_and_https(endpoint: str) -> None:
    with pytest.raises(ValueError, match="loopback HTTP"):
        adapter(
            endpoint=endpoint,
            allowed=(endpoint,),
            endpoint_kind="api_base",
            transport_security="loopback_http",
        )


@pytest.mark.parametrize("field,value", [
    ("max_output_tokens", None), ("max_output_tokens", 513), ("temperature", 2.1),
])
async def test_generation_caps_fail_before_http(field: str, value: object) -> None:
    service = adapter(lambda _: pytest.fail("must not dispatch"))
    settings = make_request().settings.model_dump() | {field: value}
    with pytest.raises(InferenceRequestError):
        await make_port(service).invoke(request(service, settings=settings))


async def test_identity_and_input_size_drift_fail_before_http() -> None:
    service = adapter(lambda _: pytest.fail("must not dispatch"))
    original = request(service)
    for changed in (
        {"model": MODEL.model_dump() | {"model_id": "other"}},
        {"settings": original.settings.model_dump() | {"settings_id": "different_model_settings"}},
        {"timeout_ms": 60001},
    ):
        with pytest.raises(InferenceRequestError):
            await service.generate(InferenceRequest.model_validate(original.model_dump() | changed))
    small_request_limit = adapter(
        lambda _: pytest.fail("must not dispatch"),
        limits=LIMITS.model_copy(update={"max_request_bytes": 50}),
    )
    with pytest.raises(InferenceRequestError):
        small_request_limit.input_size(request(small_request_limit))
    assert service.input_size(original) > original.input_size()


@pytest.mark.parametrize("status", [301, 307, 401, 403, 429, 500])
async def test_http_failure_never_redirects_retries_or_records_raw_body(status: int) -> None:
    seen: list[httpx.Request] = []

    def handle(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        return httpx.Response(status, content=KEY, headers={"location": "https://other.invalid"})

    progress: list[int | None] = []
    service = adapter(handle, http_progress=progress.append)
    result = await make_port(service).invoke(request(service))
    assert progress == [None, status]
    assert len(seen) == 1 and result.status == CALL_PROVIDER_ERROR
    assert KEY not in result.model_dump_json()
    assert result.usage.output_tokens.value is None


async def test_transport_error_is_static_and_redacted() -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(KEY)

    service = adapter(fail)
    with pytest.raises(ProviderError) as error:
        await service.generate(request(service))
    assert KEY not in "".join(traceback.format_exception(error.value))


async def test_deadline_cancellation_and_direct_timeout_do_not_retry() -> None:
    entered, exited = asyncio.Event(), asyncio.Event()
    calls = 0

    async def hang(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        entered.set()
        try:
            await asyncio.Future()
        finally:
            exited.set()
        raise AssertionError("unreachable")

    service = adapter(hang)
    recorder = InMemoryCallRecorder()
    port = make_port(service, recorder)
    task = asyncio.create_task(port.invoke(request(service)))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel("original cancellation")
    with pytest.raises(asyncio.CancelledError, match="original cancellation"):
        await task
    await asyncio.wait_for(exited.wait(), 1)
    assert recorder.results[0].status == CALL_CANCELLED
    exited.clear()
    result = await port.invoke(request(service, call_id="timeout", timeout_ms=10))
    await asyncio.wait_for(exited.wait(), 1)
    assert result.status == CALL_TIMED_OUT and result.error.code == "TIMEOUT"
    with pytest.raises(ProviderError, match="provider error") as error:
        await service.generate(request(service, timeout_ms=10))
    assert error.value.provider_code == "modal-transport-timeout"
    assert calls == 3


async def test_stream_stops_on_excess_bytes_or_invalid_encoding() -> None:
    stream = Chunks([b"{", b"x" * 20, b"never read"])
    service = adapter(lambda _: httpx.Response(200, stream=stream),
                      limits=LIMITS.model_copy(update={"max_response_bytes": 20}))
    result = await make_port(service).invoke(request(service))
    assert result.error.code == "OUTPUT_TOO_LARGE" and stream.read == 2
    encoded = Chunks([b"not gzip"])
    service = adapter(lambda _: httpx.Response(200, stream=encoded, headers={"content-encoding": "gzip"}))
    result = await make_port(service).invoke(request(service))
    assert result.error.code == INVALID_ADAPTER_RESPONSE and encoded.read == 0


@pytest.mark.parametrize("change", [
    {"choices": []}, {"model": "unlisted-model"}, {"error": {"message": KEY}},
    {"choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "partial"}}]},
    {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": ""}}]},
    {"usage": {"prompt_tokens": 23, "completion_tokens": 513}},
])
async def test_protocol_error_keeps_valid_usage(change: dict[str, object]) -> None:
    service = adapter(lambda _: httpx.Response(200, json=body(**change)))
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_REJECTED and result.completion_text is None
    assert result.usage.input_tokens.value == 23
    assert KEY not in result.model_dump_json()


@pytest.mark.parametrize("raw", [b'{"a":1,"a":2}', b'{"a":NaN}', b"{", b'"\\ud800"'])
async def test_strict_json_errors_are_rejected(raw: bytes) -> None:
    service = adapter(lambda _: httpx.Response(200, content=raw))
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_REJECTED and result.error.code == INVALID_ADAPTER_RESPONSE


async def test_unregistered_tool_never_crosses_port_but_keeps_measurements() -> None:
    service = adapter(lambda _: httpx.Response(200, json=body(choices=[{
        "index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{
                "id": "call-one", "type": "function", "function": {"name": "tool_0", "arguments": "{}"},
            }],
        },
    }])))
    result = await make_port(service).invoke(request(service))
    assert result.error.code == UNREGISTERED_TOOL_REQUEST and result.tool_requests == ()
    assert result.usage.input_tokens.value == 23


@pytest.mark.parametrize("invalid", ["duplicate_id", "object_arguments", "missing_id", "bad_finish", "refusal"])
async def test_malformed_tool_protocol_keeps_original_usage_without_dispatch(invalid: str) -> None:
    tool = definition()
    call: dict[str, object] = {"id": "call-one", "type": "function",
                               "function": {"name": "tool_0", "arguments": "{}"}}
    calls = [call, call] if invalid == "duplicate_id" else [call]
    if invalid == "object_arguments":
        call["function"] = {"name": "tool_0", "arguments": {}}
    if invalid == "missing_id":
        del call["id"]
    message: dict[str, object] = {"role": "assistant", "content": None, "tool_calls": calls}
    if invalid == "refusal":
        message["refusal"] = "refused"
    service = adapter(lambda _: httpx.Response(200, json=body(choices=[{
        "index": 0, "finish_reason": "stop" if invalid == "bad_finish" else "tool_calls",
        "message": message,
    }])), tools=(tool,))
    result = await make_port(service).invoke(request(service, allowed_tools=(tool.declaration,)))
    assert result.error.code == INVALID_ADAPTER_RESPONSE and result.tool_requests == ()
    assert result.usage.input_tokens.value == 23


def test_changed_transport_choices_have_distinct_nonsecret_identity() -> None:
    settings = make_request(provider="modal").settings
    base = adapter()
    original = base.settings_id(settings)
    for service in (
        adapter(output_field="max_completion_tokens"),
        adapter(resolved=("underlying-model",)),
        adapter(limits=LIMITS.model_copy(update={"max_output_tokens": 128})),
        adapter(endpoint="https://other.invalid", allowed=("https://other.invalid",)),
    ):
        assert service.settings_id(settings) != original
    assert adapter(key="another-synthetic-secret").settings_id(settings) == original
    assert "implementation_sha256" in base.transport_identity(settings)


@pytest.mark.parametrize("case", ["plaintext_key", "other_provider", "pinned_revision",
                                  "empty_resolved", "duplicate_resolved", "output_field",
                                  "duplicate_catalog", "unregistered_catalog"])
def test_invalid_installation_fails_without_network(case: str) -> None:
    tool = definition()
    model = MODEL
    if case == "other_provider":
        model = ModelIdentity.model_validate(MODEL.model_dump() | {"provider": "other"})
    elif case == "pinned_revision":
        model = ModelIdentity.model_validate(MODEL.model_dump() | {"revision": "unattested", "revision_status": "pinned"})
    catalog = (tool.declaration, tool.declaration) if case == "duplicate_catalog" else (tool.declaration,)
    # Deliberately bypass annotations to exercise runtime installation admission.
    key = cast(SecretStr, "plaintext") if case == "plaintext_key" else SecretStr(KEY)
    field = cast(OutputTokenField, "unknown") if case == "output_field" else "max_tokens"
    resolved = () if case == "empty_resolved" else (MODEL.model_id, MODEL.model_id) if case == "duplicate_resolved" else (MODEL.model_id,)
    with pytest.raises((TypeError, ValueError, InferenceRequestError)):
        ModalChatAdapter(
            endpoint_url=ENDPOINT, allowed_endpoint_urls=(ENDPOINT,), api_key=key,
            model=model, allowed_resolved_model_ids=resolved, output_token_field=field,
            registry=ToolRegistry([] if case == "unregistered_catalog" else [tool]),
            catalog=catalog, limits=LIMITS,
            transport=httpx.MockTransport(lambda _: pytest.fail("must not dispatch")),
        )


@pytest.mark.parametrize("schema", [{"type": "array"}, {"type": "object", "$ref": "https://untrusted.invalid/schema"}])
def test_invalid_registry_schema_cannot_become_provider_tool(
    monkeypatch: pytest.MonkeyPatch, schema: dict[str, object],
) -> None:
    monkeypatch.setattr(NestedArguments, "model_json_schema", lambda **kwargs: schema)
    with pytest.raises(InferenceRequestError):
        adapter(tools=(definition(input_type=NestedArguments),))


def test_unknown_request_catalog_and_unchecked_request_are_rejected() -> None:
    service = adapter()
    with pytest.raises(InferenceRequestError):
        service.settings_id(make_request().settings, (ToolDeclaration(name="not-installed"),))
    with pytest.raises(InferenceRequestError):
        service.input_size(cast(InferenceRequest, {"messages": KEY}))


@pytest.mark.parametrize("response", [
    [], body(usage=[]), body(usage={"prompt_tokens": True}), body(model=123),
    body(choices=[{"index": True}]), body(choices=[{"index": 1}]),
    body(choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": []}}]),
    body(choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "x", "tool_calls": {}}}]),
    body(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [None]}}]),
])
async def test_malformed_wire_values_do_not_reach_consumers(response: object) -> None:
    service = adapter(lambda _: httpx.Response(200, json=response))
    result = await make_port(service).invoke(request(service))
    assert result.status == CALL_REJECTED and result.error.code == INVALID_ADAPTER_RESPONSE
    assert result.completion_text is None and result.tool_requests == ()


@pytest.mark.parametrize("thinking", [None, False, True])
async def test_optional_thinking_is_submitted_only_and_shared_across_tool_subsets(
    thinking: bool | None,
) -> None:
    seen: list[dict[str, object]] = []

    def respond(sent: httpx.Request) -> httpx.Response:
        seen.append(json.loads(sent.content))
        return httpx.Response(200, json=body())

    tool = definition()
    service = adapter(respond, tools=(tool,), enable_thinking=thinking)
    original = request(service, allowed_tools=(tool.declaration,))
    assert original.settings.settings_id == request(service).settings.settings_id
    result = await make_port(service).invoke(original)
    assert result.status == CALL_COMPLETED and len(seen) == 1
    if thinking is None:
        assert "chat_template_kwargs" not in seen[0]
    else:
        assert seen[0]["chat_template_kwargs"] == {"enable_thinking": thinking}
    assert service.transport_identity(original.settings)["chat_template_kwargs"] == (
        None if thinking is None else {"enable_thinking": thinking}
    )
    assert seen[0]["messages"] == [message.model_dump(mode="json") for message in original.messages]
    assert len(seen[0]["tools"]) == 1
    # The transport option supplies no provider attestation or new setting family.
    assert {item.name for item in result.effective_settings} == {
        "temperature", "top_p", "max_output_tokens", "seed",
    }
    assert all(item.effective is None for item in result.effective_settings)
    assert all(item.status == "provider_managed" for item in result.effective_settings
               if item.requested is not None)


def test_unset_and_explicit_thinking_settings_have_different_hashes() -> None:
    settings = make_request().settings
    assert len({adapter(enable_thinking=thinking).settings_id(settings)
                for thinking in (None, False, True)}) == 3


@pytest.mark.parametrize("invalid", [0, 1, "false", "true", {}, []])
def test_thinking_control_rejects_coercion_before_http(invalid: object) -> None:
    with pytest.raises(TypeError, match="Set the thinking option to true or false"):
        adapter(lambda _: pytest.fail("invalid configuration must not dispatch"),
                enable_thinking=cast(bool | None, invalid))


@pytest.mark.parametrize("original,changed", [(None, False), (False, True), (True, None)])
async def test_changed_thinking_setting_is_rejected_before_http(
    original: bool | None, changed: bool | None,
) -> None:
    service = adapter(lambda _: pytest.fail("changed transport must not dispatch"),
                      enable_thinking=original)
    original_request = request(service)
    service._enable_thinking = changed
    with pytest.raises(InferenceRequestError):
        await make_port(service).invoke(original_request)


@pytest.mark.parametrize("option", ["thinking", "reasoning"])
async def test_endpoint_rejection_of_transport_option_is_not_retried_or_reinterpreted(option: str) -> None:
    seen: list[httpx.Request] = []

    def reject(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        document = json.loads(sent.content)
        if option == "thinking":
            assert document["chat_template_kwargs"] == {"enable_thinking": False}
        else:
            assert document["reasoning_effort"] == "high"
        return httpx.Response(400, json={"error": {"message": KEY}})

    service = adapter(reject, enable_thinking=False if option == "thinking" else None,
                      reasoning_effort="high" if option == "reasoning" else None)
    result = await make_port(service).invoke(request(service))
    assert len(seen) == 1 and result.status == CALL_PROVIDER_ERROR and result.adapter_invoked
    assert result.error.provider_code == "modal-http-error" and result.error.retryable is False
    assert result.usage.input_tokens.value is result.usage.output_tokens.value is None
    assert result.effective_settings == () and result.completion_text is None
    assert KEY not in result.model_dump_json()


async def test_explicit_deepseek_configuration_and_api_base_keep_shared_identity() -> None:
    seen: list[httpx.Request] = []
    model = ModelIdentity.model_validate(MODEL.model_dump() | {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash"})
    first, second = definition("a-tool"), definition("z-tool", SourceToolKind.CASE, NestedArguments)

    def respond(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        return httpx.Response(200, json=body(model=model.model_id))

    service = ModalChatAdapter(
        endpoint_url=ENDPOINT + "/v1", allowed_endpoint_urls=(ENDPOINT + "/v1",),
        endpoint_kind="api_base", api_key=SecretStr("test-id:test-secret"), model=model,
        allowed_resolved_model_ids=(model.model_id,), output_token_field="max_tokens",
        registry=ToolRegistry([second, first]), catalog=(second.declaration, first.declaration),
        limits=LIMITS.model_copy(update={"max_output_tokens": 2048}), reasoning_effort="high",
        transport=httpx.MockTransport(respond),
    )
    settings = make_request().settings.model_dump() | {
        "temperature": 0.3, "top_p": 0.9, "max_output_tokens": 2048, "seed": None,
    }
    role = request(service, model=model, settings=settings, allowed_tools=(second.declaration,))
    verifier = request(service, model=model, settings=settings)
    assert role.settings.settings_id == verifier.settings.settings_id
    for original in (role, verifier):
        result = await make_port(service).invoke(original)
        assert result.status == CALL_COMPLETED
        assert all(item.effective is None for item in result.effective_settings)
        assert all(item.status == "provider_managed" for item in result.effective_settings
                   if item.requested is not None)
    for sent, original in zip(seen, (role, verifier), strict=True):
        assert str(sent.url) == ENDPOINT + "/v1/chat/completions"
        assert sent.headers["authorization"] == "Bearer test-id:test-secret"
        document = json.loads(sent.content)
        tools = document.pop("tools", [])
        assert document == {
            "model": model.model_id, "messages": [message.model_dump(mode="json") for message in original.messages],
            "temperature": 0.3, "top_p": 0.9, "max_tokens": 2048, "stream": False,
            "store": False, "n": 1, "reasoning_effort": "high",
        }
        assert [tool["function"]["name"] for tool in tools] == (["tool_1"] if original.allowed_tools else [])
    assert service.transport_identity(role.settings)["reasoning_effort"] == "high"


@pytest.mark.parametrize("thinking", [None, False, True])
async def test_reasoning_effort_is_independent_of_thinking_control(thinking: bool | None) -> None:
    seen: list[dict[str, object]] = []

    def respond(sent: httpx.Request) -> httpx.Response:
        seen.append(json.loads(sent.content))
        return httpx.Response(200, json=body())

    service = adapter(respond, reasoning_effort="high", enable_thinking=thinking)
    assert (await make_port(service).invoke(request(service))).status == CALL_COMPLETED
    assert seen[0]["reasoning_effort"] == "high"
    assert seen[0].get("chat_template_kwargs") == (None if thinking is None else {"enable_thinking": thinking})


def test_reasoning_effort_is_explicit_and_changes_the_fingerprint() -> None:
    settings = make_request().settings
    assert adapter().transport_identity(settings)["reasoning_effort"] is None
    assert adapter().settings_id(settings) != adapter(reasoning_effort="high").settings_id(settings)


class StringSubclass(str):
    pass


@pytest.mark.parametrize("invalid", [True, 1, "", "low", "HIGH", {}, [], StringSubclass("high")])
def test_reasoning_effort_rejects_unsupported_or_coerced_values(invalid: object) -> None:
    with pytest.raises(ValueError, match="Set reasoning effort to high"):
        adapter(lambda _: pytest.fail("invalid effort must not dispatch"),
                reasoning_effort=cast(ReasoningEffort | None, invalid))


@pytest.mark.parametrize("original,changed", [(None, "high"), ("high", None)])
async def test_changed_reasoning_effort_is_rejected_before_http(
    original: ReasoningEffort | None, changed: ReasoningEffort | None,
) -> None:
    service = adapter(lambda _: pytest.fail("changed effort must not dispatch"), reasoning_effort=original)
    original_request = request(service)
    service._reasoning_effort = changed
    with pytest.raises(InferenceRequestError):
        await make_port(service).invoke(original_request)


def test_equivalent_explicit_endpoint_forms_have_identical_transport_identity() -> None:
    root = adapter()
    base = adapter(endpoint=ENDPOINT + "/v1", allowed=(ENDPOINT + "/v1",), endpoint_kind="api_base")
    assert root.settings_id(make_request().settings) == base.settings_id(make_request().settings)


@pytest.mark.parametrize("endpoint,allowed,kind", [
    (ENDPOINT, (ENDPOINT,), "api_base"),
    (ENDPOINT + "/v1", (ENDPOINT,), "api_base"),
    (ENDPOINT + "/v10", (ENDPOINT + "/v10",), "api_base"),
    (ENDPOINT + "/v1/", (ENDPOINT + "/v1/",), "api_base"),
    (ENDPOINT, (ENDPOINT,), "guess"),
    (ENDPOINT, (ENDPOINT,), None),
    (ENDPOINT, (ENDPOINT,), StringSubclass("service_root")),
])
def test_endpoint_kind_and_exact_api_base_allowlist_fail_closed(
    endpoint: str, allowed: tuple[str, ...], kind: object,
) -> None:
    with pytest.raises(ValueError):
        adapter(lambda _: pytest.fail("invalid endpoint must not dispatch"), endpoint=endpoint,
                allowed=allowed, endpoint_kind=cast(EndpointKind, kind))


@pytest.mark.parametrize("final_text", [None, "final completion"])
async def test_reasoning_extension_never_substitutes_for_final_content_and_keeps_usage(
    final_text: str | None,
) -> None:
    # Synthetic extension only: this test data does not attest a provider format.
    message: dict[str, object] = {"role": "assistant", "reasoning_content": "synthetic internal reasoning"}
    if final_text is not None:
        message["content"] = final_text
    service = adapter(lambda _: httpx.Response(200, json=body(
        choices=[{"index": 0, "finish_reason": "stop", "message": message}],
        usage={"prompt_tokens": 23, "completion_tokens": 37},
    )), reasoning_effort="high")
    result = await make_port(service).invoke(request(service))
    assert result.completion_text == final_text and result.tool_requests == ()
    assert result.usage.input_tokens.value == 23 and result.usage.output_tokens.value == 37
    assert result.usage.output_tokens.availability == "reported"
    assert "synthetic internal reasoning" not in result.model_dump_json()
    if final_text is None:
        assert result.status == CALL_REJECTED and result.error.code == INVALID_ADAPTER_RESPONSE
    else:
        assert result.status == CALL_COMPLETED
