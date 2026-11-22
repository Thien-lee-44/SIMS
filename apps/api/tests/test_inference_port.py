"""AGENT-01 (#76) tests for the provider-neutral inference port and the fake adapter.

No test performs network I/O: every call goes through `FakeInferenceAdapter` or a
local test adapter.
"""

import asyncio
import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from pydantic import ValidationError

from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.inference import (
    AdapterResponse,
    CallRecorder,
    EffectiveSetting,
    FakeInferenceAdapter,
    FakeReply,
    GenerationSettings,
    InferenceAdapter,
    InferenceLimits,
    InferencePort,
    InferenceRequest,
    InferenceRequestError,
    InferenceResult,
    InMemoryCallRecorder,
    Measurement,
    Message,
    ModelIdentity,
    PromptReference,
    ProviderError,
    RunContext,
    ToolDeclaration,
    ToolRequest,
    Usage,
)
from incident_platform.inference.port import AdapterResponseRejected

START = datetime(2026, 10, 21, 8, 0, tzinfo=UTC)


def fixed_clock() -> Iterator[datetime]:
    moment = START
    while True:
        yield moment
        moment += timedelta(milliseconds=250)


def fixed_monotonic() -> Iterator[float]:
    value = 100.0
    while True:
        yield value
        value += 0.25


LIMITS = InferenceLimits(
    max_input_chars=10_000,
    max_tools=16,
    max_output_chars=100_000,
    max_tool_requests=8,
    max_timeout_ms=60_000,
)


def make_port(
    adapter: InferenceAdapter,
    recorder: CallRecorder | None = None,
    *,
    limits: InferenceLimits = LIMITS,
) -> InferencePort:
    clock, monotonic = fixed_clock(), fixed_monotonic()
    return InferencePort(
        adapter,
        limits=limits,
        recorder=recorder,
        clock=lambda: next(clock),
        monotonic=lambda: next(monotonic),
    )


def make_request(
    *,
    call_id: str = "call-1",
    content: str = "Evidence: smoke alarm in room 201.",
    provider: str = "fake",
    timeout_ms: int = 5_000,
    seed: int | None = 7,
    tools: tuple[ToolDeclaration, ...] = (),
) -> InferenceRequest:
    return InferenceRequest(
        call_id=call_id,
        context=RunContext(
            run_id="run-1", trace_id="trace-1", incident_id="incident-1", state_version=None, role=None
        ),
        model=ModelIdentity(
            provider=provider,
            model_id="pilot-model",
            revision=None,
            revision_status="provider_managed",
        ),
        settings=GenerationSettings(
            settings_version="settings-r1",
            temperature=0.0,
            top_p=None,
            max_output_tokens=512,
            seed=seed,
        ),
        prompt=PromptReference(prompt_id="b1-single-agent", prompt_version="p1"),
        messages=(
            Message(role="system", content="Return one structured_output document."),
            Message(role="user", content=content),
        ),
        allowed_tools=tools,
        timeout_ms=timeout_ms,
    )


# --- success, settings and measurements (AC1, AC2, AC3) -----------------------------


async def test_completed_call_records_resolved_model_effective_settings_and_timing() -> None:
    resolved = ModelIdentity(
        provider="fake", model_id="pilot-model", revision="2026-10-01", revision_status="pinned"
    )
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}", resolved_model=resolved)])
    recorder = InMemoryCallRecorder()

    result = await make_port(adapter, recorder).invoke(make_request())

    assert result.status == "completed"
    assert result.error is None
    assert result.completion_text == "{}"
    assert result.requested_model.revision_status == "provider_managed"
    assert result.resolved_model == resolved
    settings = {setting.name: setting for setting in result.effective_settings}
    assert settings["temperature"].status == "applied"
    assert settings["temperature"].effective == 0.0
    assert settings["top_p"].status == "not_requested"
    # Requested but unsupported: recorded with a reason, never invented.
    assert settings["seed"].status == "unsupported"
    assert settings["seed"].requested == 7
    assert settings["seed"].effective is None
    assert settings["seed"].reason
    assert result.timing.started_at == "2026-10-21T08:00:00.000000Z"
    assert result.timing.finished_at == "2026-10-21T08:00:00.250000Z"
    assert result.timing.duration_ms == 250
    assert recorder.results == (result,)


async def test_unreported_usage_is_null_with_a_reason_and_a_reported_zero_is_kept() -> None:
    reported = Usage(
        input_tokens=Measurement.reported(120),
        output_tokens=Measurement.reported(0),
        provider_latency_ms=Measurement.unavailable("not-reported-by-provider"),
    )
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}"), FakeReply(usage=reported)])
    port = make_port(adapter, InMemoryCallRecorder())

    unreported = (await port.invoke(make_request())).usage
    assert unreported.input_tokens.value is None
    assert unreported.input_tokens.availability == "unavailable"
    assert unreported.input_tokens.reason

    usage = (await port.invoke(make_request(call_id="call-2"))).usage
    assert usage.output_tokens.value == 0
    assert usage.output_tokens.availability == "reported"
    assert usage.provider_latency_ms.value is None


@pytest.mark.parametrize(
    ("factory", "code"),
    [
        (lambda: Measurement(value=None, availability="reported", reason=None),
         "INVALID_REPORTED_MEASUREMENT"),
        (lambda: Measurement(value=0, availability="unavailable", reason="x"),
         "INVALID_UNAVAILABLE_MEASUREMENT"),
        (lambda: Measurement(value=None, availability="unavailable", reason=None),
         "INVALID_UNAVAILABLE_MEASUREMENT"),
        (lambda: EffectiveSetting(
            name="seed", requested=7, effective=None, status="unsupported", reason=None
        ), "MISSING_SETTING_REASON"),
        (lambda: EffectiveSetting(
            name="seed", requested=7, effective=None, status="applied", reason=None
        ), "MISSING_EFFECTIVE_VALUE"),
        (lambda: EffectiveSetting(
            name="seed", requested=7, effective=None, status="not_requested", reason=None
        ), "REQUESTED_SETTING_NOT_RECORDED"),
        (lambda: EffectiveSetting(
            name="seed", requested=7, effective=7, status="unsupported", reason="no-seed-control"
        ), "UNEXPECTED_EFFECTIVE_VALUE"),
        (lambda: EffectiveSetting(
            name="max_output_tokens", requested=256, effective=-0.5, status="applied",
            reason=None,
        ), "INVALID_SETTING_VALUE"),
        (lambda: EffectiveSetting(
            name="max_output_tokens", requested=256, effective=0, status="applied", reason=None
        ), "INVALID_SETTING_VALUE"),
        (lambda: EffectiveSetting(
            name="seed", requested=7, effective=0.5, status="applied", reason=None
        ), "INVALID_SETTING_VALUE"),
        (lambda: EffectiveSetting(
            name="top_p", requested=0.9, effective=2.0, status="applied", reason=None
        ), "INVALID_SETTING_VALUE"),
        (lambda: EffectiveSetting(
            name="temperature", requested=-0.5, effective=None, status="unsupported",
            reason="no-temperature-control",
        ), "INVALID_SETTING_VALUE"),
        (lambda: EffectiveSetting(
            name="seed", requested=7, effective=None, status="unsupported",
            reason="a provider message with spaces",
        ), "string_pattern_mismatch"),
        (lambda: Measurement(value=None, availability="unavailable", reason="x" * 129),
         "string_pattern_mismatch"),
        (lambda: ModelIdentity(
            provider="fake", model_id="m", revision=None, revision_status="pinned"
        ), "REVISION_STATUS_MISMATCH"),
        (lambda: ModelIdentity(
            provider="fake", model_id="m", revision="r1", revision_status="provider_managed"
        ), "REVISION_STATUS_MISMATCH"),
    ],
)
def test_unknown_values_are_never_fabricated(factory: Callable[[], object], code: str) -> None:
    with pytest.raises(ValidationError) as caught:
        factory()
    assert code in [violation.code for violation in violations_from_pydantic(caught.value)]


# --- timeout, provider error, cancellation (AC1) -------------------------------------


async def test_timeout_is_a_recorded_result_without_a_completion() -> None:
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    recorder = InMemoryCallRecorder()

    result = await make_port(adapter, recorder).invoke(make_request(timeout_ms=10))

    assert result.status == "timeout"
    assert result.error is not None and result.error.code == "TIMEOUT"
    assert result.completion_text is None
    assert result.resolved_model is None
    assert result.usage.input_tokens.value is None
    assert recorder.results == (result,)


class CancellationSwallowingAdapter:
    """An SDK layer that catches the deadline's cancellation and answers anyway."""

    provider = "fake"

    def __init__(self) -> None:
        self._fake = FakeInferenceAdapter([FakeReply(completion_text="{}")])
        self.started = asyncio.Event()
        self.answered = False

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            pass  # deliberately suppressed, as a misbehaving SDK might
        response = await self._fake.generate(request)
        self.answered = True
        return response


async def test_a_response_after_the_deadline_is_a_timeout_even_if_cancellation_was_swallowed() -> None:
    recorder = InMemoryCallRecorder()

    result = await make_port(CancellationSwallowingAdapter(), recorder).invoke(
        make_request(timeout_ms=1)
    )

    assert result.status == "timeout"
    assert result.error is not None and result.error.code == "TIMEOUT"
    assert result.completion_text is None
    assert result.adapter_invoked is True
    assert recorder.results == (result,)
    # The port's own cancellation request is withdrawn; the caller's task is not cancelled.
    current = asyncio.current_task()
    assert current is not None and current.cancelling() == 0


async def test_caller_cancellation_propagates_even_if_the_adapter_swallows_it() -> None:
    adapter = CancellationSwallowingAdapter()
    recorder = InMemoryCallRecorder()
    call = asyncio.create_task(
        make_port(adapter, recorder).invoke(make_request(timeout_ms=5000))
    )
    await adapter.started.wait()

    call.cancel("external-stop")
    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.sleep(0)  # the abandoned adapter call finishes; its answer is discarded

    [result] = recorder.results
    assert (result.status, result.error is not None and result.error.code) == (
        "cancelled", "CANCELLED")
    assert result.completion_text is None
    assert adapter.answered


async def test_a_timeout_raised_by_the_adapter_is_not_the_port_deadline() -> None:
    adapter = FakeInferenceAdapter([FakeReply(error=TimeoutError())])

    result = await make_port(adapter, InMemoryCallRecorder()).invoke(make_request())

    assert result.status == "provider_error"
    assert result.error is not None
    assert (result.error.code, result.error.error_type) == ("ADAPTER_FAILURE", "TimeoutError")


async def test_provider_error_records_its_code_and_retryability() -> None:
    adapter = FakeInferenceAdapter(
        [FakeReply(error=ProviderError(provider_code="rate_limited", retryable=True))]
    )

    result = await make_port(adapter, InMemoryCallRecorder()).invoke(make_request())

    assert result.status == "provider_error"
    assert result.error is not None
    assert result.error.code == "PROVIDER_ERROR"
    assert result.error.provider_code == "rate_limited"
    assert result.error.retryable is True


@pytest.mark.parametrize(
    "make_error",
    [
        lambda: ProviderError(provider_code="rate limited"),
        lambda: ProviderError(retryable=cast(bool, "yes")),
    ],
)
def test_a_malformed_provider_error_fails_inside_the_adapter(
    make_error: Callable[[], ProviderError],
) -> None:
    with pytest.raises((ValidationError, TypeError)):
        make_error()


async def test_cancellation_is_recorded_and_then_propagates() -> None:
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    recorder = InMemoryCallRecorder()
    task = asyncio.create_task(make_port(adapter, recorder).invoke(make_request()))
    await adapter.call_started(0).wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [result.status for result in recorder.results] == ["cancelled"]
    assert recorder.results[0].error is not None
    assert recorder.results[0].error.code == "CANCELLED"


# --- secrets (ADR 0004 §6) -----------------------------------------------------------


async def test_adapter_exception_text_never_reaches_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-test-0123456789"
    monkeypatch.setenv("FAKE_PROVIDER_API_KEY", secret)
    adapter = FakeInferenceAdapter(
        [FakeReply(error=RuntimeError(f"401 for key {secret} and prompt text"))]
    )

    result = await make_port(adapter, InMemoryCallRecorder()).invoke(make_request())

    exported = json.dumps(result.model_dump(mode="json"))
    assert secret not in exported
    assert "prompt text" not in exported
    assert result.error is not None
    assert (result.error.code, result.error.error_type) == ("ADAPTER_FAILURE", "RuntimeError")


def test_requests_have_no_place_for_credentials() -> None:
    document = make_request().model_dump()
    document["api_key"] = "sk-test-0123456789"
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate(document)


# --- no conversation state (AC4) -----------------------------------------------------


async def test_each_call_sends_only_its_own_messages() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="a"), FakeReply(completion_text="b")])
    port = make_port(adapter, InMemoryCallRecorder())
    first = make_request(call_id="call-1", content="first scenario evidence")
    second = make_request(call_id="call-2", content="second scenario evidence")

    await port.invoke(first)
    await port.invoke(second)

    assert adapter.received == [first, second]
    assert "first scenario evidence" not in json.dumps(adapter.received[1].model_dump())


def test_messages_cannot_carry_an_assistant_turn() -> None:
    with pytest.raises(ValidationError):
        Message.model_validate({"role": "assistant", "content": "earlier answer"})


# --- boundary checks -----------------------------------------------------------------


async def test_oversized_input_is_rejected_before_any_provider_call() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    recorder = InMemoryCallRecorder()

    limits = LIMITS.model_copy(update={"max_input_chars": 20})
    result = await make_port(adapter, recorder, limits=limits).invoke(make_request())

    assert result.status == "rejected"
    assert result.error is not None and result.error.code == "INPUT_TOO_LARGE"
    assert adapter.received == []
    assert recorder.results == (result,)
    assert result.adapter_invoked is False


async def test_a_request_for_another_provider_is_rejected_without_a_call() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])

    result = await make_port(adapter, InMemoryCallRecorder()).invoke(make_request(provider="other"))

    assert result.error is not None and result.error.code == "PROVIDER_MISMATCH"
    assert adapter.received == []


async def test_a_provider_switch_in_the_response_is_rejected_but_recorded() -> None:
    switched = ModelIdentity(
        provider="other", model_id="pilot-model", revision=None, revision_status="unavailable"
    )
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}", resolved_model=switched)])

    result = await make_port(adapter, InMemoryCallRecorder()).invoke(make_request())

    assert result.status == "rejected"
    assert result.error is not None and result.error.code == "PROVIDER_MISMATCH"
    assert result.resolved_model == switched
    assert result.completion_text is None
    # The provider answered, so the attempt still records what it applied (AC2).
    assert {setting.name for setting in result.effective_settings} == {
        "temperature", "top_p", "max_output_tokens", "seed"
    }


async def test_only_allowed_tool_requests_are_accepted() -> None:
    lookup = ToolDeclaration(name="dt-context-lookup", version="v1")
    allowed = ToolRequest(name="dt-context-lookup", version="v1", arguments_json="{}")
    unregistered = ToolRequest(name="actuate-sprinkler", version="v1", arguments_json="{}")
    adapter = FakeInferenceAdapter(
        [FakeReply(tool_requests=(allowed,)), FakeReply(tool_requests=(unregistered,))]
    )
    port = make_port(adapter, InMemoryCallRecorder())

    accepted = await port.invoke(make_request(tools=(lookup,)))
    rejected = await port.invoke(make_request(call_id="call-2", tools=(lookup,)))

    assert accepted.status == "completed"
    assert accepted.tool_requests == (allowed,)
    assert rejected.status == "rejected"
    assert rejected.error is not None and rejected.error.code == "UNREGISTERED_TOOL_REQUEST"
    assert rejected.tool_requests == ()


class OmitsSeedAdapter:
    """An adapter that forgets to account for one setting."""

    provider = "fake"

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        settings = tuple(
            EffectiveSetting(
                name=name,
                requested=request.settings.requested(name),
                effective=None,
                status="provider_managed",
                reason="provider-default",
            )
            for name in ("temperature", "top_p", "max_output_tokens")
        )
        return AdapterResponse(
            resolved_model=request.model,
            effective_settings=settings,
            completion_text="{}",
            tool_requests=(),
            finish_reason="stop",
            usage=Usage(
                input_tokens=Measurement.unavailable("not-reported"),
                output_tokens=Measurement.unavailable("not-reported"),
                provider_latency_ms=Measurement.unavailable("not-reported"),
            ),
        )


async def test_every_setting_must_be_accounted_for_by_the_adapter() -> None:
    port = make_port(OmitsSeedAdapter())

    result = await port.invoke(make_request())

    assert result.status == "rejected"
    assert result.error is not None and result.error.code == "INVALID_ADAPTER_RESPONSE"


class ResponsePathAdapter(FakeInferenceAdapter):
    """Return or reject the same provider response to compare the recording boundary."""

    def __init__(self, reply: FakeReply, *, adapter_rejected: bool, settings_valid: bool) -> None:
        super().__init__([reply])
        self._adapter_rejected = adapter_rejected
        self._settings_valid = settings_valid

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        response = await super().generate(request)
        if not self._settings_valid:
            response = response.model_copy(update={"effective_settings": ()})
        if self._adapter_rejected:
            raise AdapterResponseRejected("INVALID_ADAPTER_RESPONSE", response)
        return response


@pytest.mark.parametrize(
    ("adapter_rejected", "settings_valid", "expected_code"),
    [
        (False, True, "PROVIDER_MISMATCH"),
        (False, False, "PROVIDER_MISMATCH"),
        (True, True, "PROVIDER_MISMATCH"),
        (True, False, "INVALID_ADAPTER_RESPONSE"),
    ],
)
async def test_rejected_response_preserves_measurements_without_content(
    adapter_rejected: bool, settings_valid: bool, expected_code: str
) -> None:
    request = make_request()
    resolved = request.model.model_copy(update={"provider": "other-provider"})
    usage = Usage(
        input_tokens=Measurement.reported(100),
        output_tokens=Measurement.reported(0),
        provider_latency_ms=Measurement.unavailable("not-reported-by-provider"),
    )
    adapter = ResponsePathAdapter(
        FakeReply(completion_text="not retained", resolved_model=resolved, usage=usage),
        adapter_rejected=adapter_rejected,
        settings_valid=settings_valid,
    )
    recorder = InMemoryCallRecorder()
    result = await make_port(adapter, recorder).invoke(request)

    assert result.status == "rejected"
    assert result.error is not None and result.error.code == expected_code
    assert result.resolved_model == resolved
    assert result.usage == usage
    assert bool(result.effective_settings) is settings_valid
    assert result.completion_text is None and result.tool_requests == ()
    assert recorder.results == (result,)


class MalformedResponseAdapter:
    provider = "fake"

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        # An SDK wrapper returning the wrong shape, as unvalidated adapters can.
        return cast(AdapterResponse, {"completion_text": "{}"})


async def test_a_malformed_adapter_response_is_rejected() -> None:
    port = make_port(MalformedResponseAdapter())

    result = await port.invoke(make_request())

    assert result.status == "rejected"
    assert result.error is not None and result.error.code == "INVALID_ADAPTER_RESPONSE"
    assert result.resolved_model is None
    # The adapter ran, so the provider may have been called and billed (review of #87).
    assert result.adapter_invoked is True


class RewritingAdapter:
    """Returns a fake response after `rewrite` edits its serialized form."""

    provider = "fake"

    def __init__(self, rewrite: Callable[[dict[str, object]], None]) -> None:
        self._fake = FakeInferenceAdapter([FakeReply(completion_text="{}")])
        self._rewrite = rewrite

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        document = (await self._fake.generate(request)).model_dump()
        self._rewrite(document)
        return cast(AdapterResponse, document)


def _oversized_reason(document: dict[str, object]) -> None:
    usage = cast(dict[str, dict[str, object]], document["usage"])
    usage["provider_latency_ms"]["reason"] = "x" * 4_000_000


def _repeated_settings(document: dict[str, object]) -> None:
    settings = cast(list[object], document["effective_settings"])
    document["effective_settings"] = settings * 1000


def _setting_out_of_domain(document: dict[str, object]) -> None:
    settings = cast(list[dict[str, object]], document["effective_settings"])
    top_p = next(item for item in settings if item["name"] == "top_p")
    top_p.update(requested=None, effective=2.0, status="applied")


@pytest.mark.parametrize(
    "rewrite", [_oversized_reason, _repeated_settings, _setting_out_of_domain],
    ids=["oversized-reason", "repeated-settings", "top-p-out-of-domain"],
)
async def test_provider_metadata_outside_its_contract_is_rejected(
    rewrite: Callable[[dict[str, object]], None],
) -> None:
    result = await make_port(RewritingAdapter(rewrite)).invoke(make_request())

    assert result.status == "rejected"
    assert result.error is not None and result.error.code == "INVALID_ADAPTER_RESPONSE"
    assert result.effective_settings == ()
    assert result.usage.provider_latency_ms.reason == "no-provider-response"


async def test_an_exhausted_fake_script_is_a_recorded_adapter_failure() -> None:
    adapter = FakeInferenceAdapter([])

    result = await make_port(adapter, InMemoryCallRecorder()).invoke(make_request())

    assert result.error is not None
    assert (result.error.code, result.error.error_type) == ("ADAPTER_FAILURE", "LookupError")


async def test_an_invalid_request_is_rejected_before_any_call() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    unsafe = make_request().model_copy(update={"timeout_ms": 0})

    with pytest.raises(InferenceRequestError) as caught:
        await make_port(adapter, InMemoryCallRecorder()).invoke(unsafe)

    assert caught.value.violations[0].loc == ("timeout_ms",)
    exported = cast(list[dict[str, object]], caught.value.to_dict()["violations"])
    assert exported == [caught.value.violations[0].to_dict()]
    assert exported[0]["code"] == "greater_than_equal"
    assert adapter.received == []


async def completed_result_document() -> dict[str, object]:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    result = await make_port(adapter, InMemoryCallRecorder()).invoke(make_request())
    return result.model_dump()


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"error": {"code": "TIMEOUT", "error_type": None, "provider_code": None, "retryable": None}},
         "STATUS_ERROR_MISMATCH"),
        ({"status": "timeout"}, "STATUS_ERROR_MISMATCH"),
        ({"resolved_model": None}, "MISSING_RESOLVED_MODEL"),
        ({"status": "timeout",
          "error": {"code": "TIMEOUT", "error_type": None, "provider_code": None, "retryable": None}},
         "UNEXPECTED_COMPLETION"),
    ],
)
async def test_result_outcomes_are_internally_consistent(
    change: dict[str, object], code: str
) -> None:
    document = await completed_result_document()
    document.update(change)

    with pytest.raises(ValidationError) as caught:
        InferenceResult.model_validate(document)

    assert code in [violation.code for violation in violations_from_pydantic(caught.value)]


async def test_a_result_records_each_setting_once() -> None:
    document = await completed_result_document()
    settings = cast(list[object], document["effective_settings"])
    document["effective_settings"] = [*settings, settings[0]]

    with pytest.raises(ValidationError) as caught:
        InferenceResult.model_validate(document)

    codes = [violation.code for violation in violations_from_pydantic(caught.value)]
    assert "DUPLICATE_EFFECTIVE_SETTING" in codes


@pytest.mark.parametrize(
    "document_change",
    [
        {"messages": [{"role": "user", "content": "smoke \ud800"}]},
        {"messages": [{"role": "user", "content": "   "}]},
        {"messages": []},
        {"timeout_ms": True},
        {"allowed_tools": [{"name": "t", "version": "v1"}, {"name": "t", "version": "v2"}]},
    ],
)
def test_malformed_requests_are_rejected(document_change: dict[str, object]) -> None:
    document = make_request().model_dump()
    document.update(document_change)
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate(document)


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": float("nan")},
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"max_output_tokens": True},
        {"seed": -1},
    ],
)
def test_out_of_range_generation_settings_are_rejected(change: dict[str, object]) -> None:
    document = make_request().settings.model_dump()
    document.update(change)
    with pytest.raises(ValidationError):
        GenerationSettings.model_validate(document)


async def test_a_naive_clock_is_a_programming_error() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    naive = START.replace(tzinfo=None)
    port = InferencePort(adapter, limits=LIMITS, clock=lambda: naive)

    with pytest.raises(ValueError, match="timezone-aware"):
        await port.invoke(make_request())


@pytest.mark.parametrize("field", list(InferenceLimits.model_fields))
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_every_limit_must_be_a_positive_int(field: str, value: object) -> None:
    document = LIMITS.model_dump()
    document[field] = value
    with pytest.raises(ValidationError):
        InferenceLimits.model_validate(document)


def test_the_port_revalidates_its_limits() -> None:
    unsafe = LIMITS.model_copy(update={"max_tools": 0})
    with pytest.raises(ValidationError):
        InferencePort(FakeInferenceAdapter([]), limits=unsafe)


# --- bounds, recorder failures and error mapping (review of #86) ---------------------


class RaisingRecorder:
    def record(self, result: InferenceResult) -> None:
        raise RuntimeError("recorder unavailable")


async def test_a_failing_recorder_never_replaces_task_cancellation() -> None:
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    task = asyncio.create_task(make_port(adapter, RaisingRecorder()).invoke(make_request()))
    await adapter.call_started(0).wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError) as caught:
        await task

    notes = getattr(caught.value, "__notes__", [])
    assert any("call-1" in note and "RuntimeError" in note for note in notes)


async def test_a_failing_recorder_on_a_finished_call_reaches_the_caller() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])

    with pytest.raises(RuntimeError, match="recorder unavailable"):
        await make_port(adapter, RaisingRecorder()).invoke(make_request())


def test_tool_declarations_count_toward_the_input_size() -> None:
    plain = make_request()
    tools = (ToolDeclaration(name="dt-context-lookup", version="v1"),)

    assert make_request(tools=tools).input_size() == plain.input_size() + len("dt-context-lookup") + len("v1")


async def test_a_request_inflated_by_tool_declarations_is_rejected() -> None:
    tools = tuple(ToolDeclaration(name=f"tool-{index}", version="v1") for index in range(10))
    request = make_request(content="x", tools=tools)
    limits = LIMITS.model_copy(update={"max_input_chars": make_request(content="x").input_size()})
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])

    result = await make_port(adapter, limits=limits).invoke(request)

    assert result.error is not None and result.error.code == "INPUT_TOO_LARGE"
    assert adapter.received == []


async def test_too_many_allowed_tools_are_rejected() -> None:
    tools = tuple(ToolDeclaration(name=f"tool-{index}", version="v1") for index in range(3))
    limits = LIMITS.model_copy(update={"max_tools": 2})
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])

    result = await make_port(adapter, limits=limits).invoke(make_request(tools=tools))

    assert result.error is not None and result.error.code == "TOO_MANY_TOOLS"
    assert adapter.received == []


async def test_a_timeout_above_the_ceiling_is_rejected() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])

    result = await make_port(adapter).invoke(make_request(timeout_ms=LIMITS.max_timeout_ms + 1))

    assert result.error is not None and result.error.code == "TIMEOUT_TOO_LONG"
    assert adapter.received == []


@pytest.mark.parametrize(
    "reply",
    [
        FakeReply(completion_text="x" * (LIMITS.max_output_chars + 1)),
        FakeReply(
            tool_requests=(
                ToolRequest(
                    name="dt-context-lookup",
                    version="v1",
                    arguments_json="x" * LIMITS.max_output_chars,
                ),
            )
        ),
        FakeReply(
            tool_requests=tuple(
                ToolRequest(name="dt-context-lookup", version="v1", arguments_json="{}")
                for _ in range(LIMITS.max_tool_requests + 1)
            )
        ),
    ],
)
async def test_oversized_adapter_output_is_rejected_without_its_content(reply: FakeReply) -> None:
    tools = (ToolDeclaration(name="dt-context-lookup", version="v1"),)
    adapter = FakeInferenceAdapter([reply])

    result = await make_port(adapter).invoke(make_request(tools=tools))

    assert result.status == "rejected"
    assert result.error is not None and result.error.code == "OUTPUT_TOO_LARGE"
    assert result.completion_text is None
    assert result.tool_requests == ()
    assert result.resolved_model is not None


def make_exception(class_name: str) -> Exception:
    return type(class_name, (Exception,), {})()


@pytest.mark.parametrize(
    ("class_name", "recorded"),
    [
        ("Bad Error", "Bad-Error"),
        ("LỗiProvider", "L-iProvider"),
        ("E" * 300, "E" * 128),
        ("___", None),
    ],
)
async def test_exception_type_names_are_recorded_as_safe_identifiers(
    class_name: str, recorded: str | None
) -> None:
    adapter = FakeInferenceAdapter([FakeReply(error=make_exception(class_name))])
    recorder = InMemoryCallRecorder()

    result = await make_port(adapter, recorder).invoke(make_request())

    assert result.error is not None
    assert (result.error.code, result.error.error_type) == ("ADAPTER_FAILURE", recorded)
    assert recorder.results == (result,)


async def test_a_provider_error_with_invalid_metadata_falls_back_to_adapter_failure() -> None:
    error = ProviderError(provider_code="rate_limited")
    error.provider_code = "not a stable id"
    adapter = FakeInferenceAdapter([FakeReply(error=error)])

    result = await make_port(adapter).invoke(make_request())

    assert result.status == "provider_error"
    assert result.error is not None
    assert (result.error.code, result.error.provider_code) == ("ADAPTER_FAILURE", None)


@pytest.mark.parametrize(
    ("status", "code", "invoked"),
    [
        ("completed", None, False),
        ("timeout", "TIMEOUT", False),
        ("rejected", "INPUT_TOO_LARGE", True),
        ("rejected", "INVALID_ADAPTER_RESPONSE", False),
    ],
)
async def test_adapter_invocation_must_agree_with_the_outcome(
    status: str, code: str | None, invoked: bool
) -> None:
    document = await completed_result_document()
    document["adapter_invoked"] = invoked
    if code is not None:
        document.update(status=status, error=call_error(code), completion_text=None)

    with pytest.raises(ValidationError) as caught:
        InferenceResult.model_validate(document)

    codes = [violation.code for violation in violations_from_pydantic(caught.value)]
    assert codes == ["ADAPTER_INVOCATION_MISMATCH"]


def call_error(code: str) -> dict[str, object]:
    return {"code": code, "error_type": None, "provider_code": None, "retryable": None}


@pytest.mark.parametrize(
    ("status", "code"),
    [
        ("timeout", "CANCELLED"),
        ("cancelled", "TIMEOUT"),
        ("provider_error", "TIMEOUT"),
        ("rejected", "PROVIDER_ERROR"),
        ("timeout", "INPUT_TOO_LARGE"),
    ],
)
async def test_status_and_error_code_must_agree(status: str, code: str) -> None:
    document = await completed_result_document()
    document.update(
        status=status,
        error=call_error(code),
        completion_text=None,
        tool_requests=(),
    )

    with pytest.raises(ValidationError) as caught:
        InferenceResult.model_validate(document)

    codes = [violation.code for violation in violations_from_pydantic(caught.value)]
    assert codes == ["STATUS_ERROR_CODE_MISMATCH"]


@pytest.mark.parametrize(
    "readings",
    [
        [float("nan")],
        [100.0, 99.0],
        [100.0, float("inf")],
    ],
)
async def test_a_broken_monotonic_clock_is_a_programming_error(readings: list[float]) -> None:
    values = iter(readings)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    port = InferencePort(adapter, limits=LIMITS, monotonic=lambda: next(values))

    with pytest.raises(ValueError, match="monotonic clock"):
        await port.invoke(make_request())


async def test_fake_start_events_are_per_call() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="a"), FakeReply(hang=True)])
    port = make_port(adapter)

    await port.invoke(make_request())
    assert adapter.call_started(0).is_set()
    assert not adapter.call_started(1).is_set()

    task = asyncio.create_task(port.invoke(make_request(call_id="call-2")))
    await adapter.call_started(1).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


class CancellingRecorder:
    """A recorder that raises its own cancellation (review of #86, follow-up)."""

    def record(self, result: InferenceResult) -> None:
        raise asyncio.CancelledError("recorder replacement")


async def test_a_recorder_cancellation_never_replaces_the_original_cancellation() -> None:
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    task = asyncio.create_task(make_port(adapter, CancellingRecorder()).invoke(make_request()))
    await adapter.call_started(0).wait()

    task.cancel("original cancellation")
    with pytest.raises(asyncio.CancelledError) as caught:
        await task

    assert caught.value.args == ("original cancellation",)
    notes = getattr(caught.value, "__notes__", [])
    assert any("call-1" in note and "CancelledError" in note for note in notes)
