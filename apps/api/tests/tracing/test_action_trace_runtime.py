"""Runtime recorder proofs with synthetic metadata and actual stub-backed inference."""

import asyncio
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from itertools import count
from typing import Any  # Heterogeneous adversarial source and scope test data.

import pytest
from pydantic import Field, model_serializer
from test_inference_port import LIMITS, START, fixed_clock, fixed_monotonic, make_request
from trace_test_data import available, events, state_binding, trace_doc, unavailable

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.inference import (
    AdapterResponse,
    FakeInferenceAdapter,
    FakeReply,
    InferencePort,
    InferenceRequest,
    InferenceResult,
    InMemoryCallRecorder,
    Measurement,
    Message,
    ModelIdentity,
    ProviderError,
    ToolDeclaration,
    ToolRequest,
    Usage,
)
from incident_platform.inference.model import CALL_CANCELLED
from incident_platform.tracing import basic_run_trace_json_bytes, parse_basic_run_trace
from incident_platform.tracing.errors import (
    OPERATION_ERROR,
    TRACE_ACTION_LIFECYCLE_INVALID,
    TRACE_CALL_MISMATCH,
    TRACE_CLOCK_INVALID,
    TRACE_LIMIT_EXCEEDED,
    TRACE_PARENT_INVALID,
    TRACE_RESULT_MISMATCH,
    TRACE_UNFINISHED_ACTION,
    TraceValidationError,
)
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    TracedInferencePort,
    _observation,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_REJECTED,
    TRACE_ACTION_SUCCEEDED,
    LlmResult,
)
from incident_platform.tracing.session import ActionHandle, TraceSession

SECRET = "DO-NOT-RETAIN-secret-token"


def new_session(
    document: dict[str, Any] | None = None,
    *,
    ticks: Iterator[float] | None = None,
    moments: Iterator[datetime] | None = None,
    identifiers: Iterator[str] | None = None,
) -> TraceSession:
    ticks = ticks if ticks is not None else fixed_monotonic()
    moments = moments if moments is not None else fixed_clock()
    identifiers = identifiers if identifiers is not None else (f"id-{i}" for i in count())
    return TraceSession(
        parse_basic_run_trace(document if document is not None else trace_doc(sealed=False)),
        new_id=lambda: next(identifiers),
        clock=lambda: next(moments),
        monotonic=lambda: next(ticks),
    )


def begin(session: TraceSession, kind: str = "llm_call", **changes: Any) -> ActionHandle:
    start = events(kind)[0]
    return session.begin(
        actor=changes.pop("actor", start["actor"]),
        basis=changes.pop("basis", start["basis"]),
        operation=changes.pop("operation", start["details"]["operation"]),
        **changes,
    )


def finish(
    session: TraceSession, handle: ActionHandle, kind: str = "llm_call", **changes: Any
) -> None:
    details = events(kind)[1]["details"]
    session.finish(
        handle,
        status=changes.pop("status", details["status"]),
        result=changes.pop("result", details["result"]),
        issues=changes.pop("issues", details["issues"]),
        **changes,
    )


def scope(**changes: Any) -> InferenceTraceScope:
    start = events()[0]
    return InferenceTraceScope.model_validate(
        {
            "actor": start["actor"],
            "basis": start["basis"],
            "request_input": available("inference_request", "saved-request-1"),
            "parent_action_id": None,
            "retry_of_action_id": None,
            **changes,
        }
    )


def traced(
    session: TraceSession,
    adapter: FakeInferenceAdapter,
    recorder: Any = None,
    *,
    clock: Any = None,
    monotonic: Any = None,
) -> TracedInferencePort:
    moments, ticks = fixed_clock(), fixed_monotonic()
    return TracedInferencePort(
        adapter,
        limits=LIMITS,
        session=session,
        recorder=recorder,
        clock=clock if clock is not None else lambda: next(moments),
        monotonic=monotonic if monotonic is not None else lambda: next(ticks),
    )


@pytest.mark.parametrize(
    "kind",
    [
        "role_action",
        "llm_call",
        "tool_call",
        "state_transition",
        "validation",
        "verification",
        "routing",
        "output_decision",
    ],
)
def test_session_records_generic_metadata_without_invoking_services(kind: str) -> None:
    session = new_session()
    handle = begin(session, kind)
    open_trace = session.read_trace()
    assert open_trace.trace_status == "open" and len(open_trace.events) == 1
    finish(session, handle, kind)
    sealed = session.seal()
    assert sealed.trace_status == "sealed"
    assert sealed.events[1].details.duration_ms == 250
    assert parse_basic_run_trace(sealed) == sealed
    assert session.read_trace() == sealed
    assert session.seal() == sealed
    with pytest.raises(TraceValidationError):
        begin(session)
    with pytest.raises(TraceValidationError):
        finish(session, handle)


def test_session_nested_siblings_atomic_parent_and_retry() -> None:
    session = new_session()
    parent = begin(session)
    child1 = begin(session, parent_action_id=parent.action_id)
    child2 = begin(session, parent_action_id=parent.action_id)
    with pytest.raises(TraceValidationError, match=TRACE_PARENT_INVALID):
        finish(session, parent)
    finish(session, child2)
    failure = events(status="error")[1]["details"]
    session.finish(
        child1, status=TRACE_ACTION_ERROR, result=failure["result"], issues=failure["issues"]
    )
    retry = begin(session, parent_action_id=parent.action_id, retry_of_action_id=child1.action_id)
    finish(session, retry)
    finish(session, parent)
    assert len(session.seal().events) == 8


def test_failure_does_not_poison_input_indexes_or_finish_handle() -> None:
    session = new_session()
    op = events()[0]["details"]["operation"]
    op["request"]["input"]["input_id"] = "replacement_input"
    with pytest.raises(TraceValidationError):
        begin(session, operation=op, parent_action_id="missing-parent")
    valid = begin(
        session,
        basis={
            "kind": "raw_evidence",
            "state_version": None,
            "input": available("raw_evidence_sequence", "replacement_input"),
        },
    )
    with pytest.raises(TraceValidationError):
        finish(session, valid, status="timeout")
    assert len(session.read_trace().events) == 1
    finish(session, valid)
    with pytest.raises(TraceValidationError):
        finish(session, valid)
    assert len(session.seal().events) == 2


def test_handles_cross_session_and_forged_values_cannot_finish() -> None:
    first, second = new_session(), new_session()
    handle, other = begin(first), begin(second)
    for invalid in (handle, ActionHandle(other.action_id)):
        with pytest.raises(TraceValidationError):
            finish(second, invalid)
    finish(second, other)
    with pytest.raises(TraceValidationError, match=TRACE_UNFINISHED_ACTION):
        first.seal()
    assert first.read_trace().trace_status == "open"


@pytest.mark.parametrize("document", [trace_doc(), trace_doc(events(), sealed=False)])
def test_session_requires_empty_open_template(document: dict[str, Any]) -> None:
    with pytest.raises(TraceValidationError, match=TRACE_ACTION_LIFECYCLE_INVALID):
        new_session(document)


def test_trace_copy_and_template_do_not_change_the_session() -> None:
    template = parse_basic_run_trace(trace_doc(sealed=False))
    session = TraceSession(
        template, new_id=lambda: "unused", clock=lambda: START, monotonic=lambda: 1.0
    )
    saved_trace = session.read_trace()
    object.__setattr__(template.config, "config_id", "changed")
    object.__setattr__(saved_trace.config, "config_id", "changed-again")
    assert session.read_trace().config.config_id == "report_source_settings"


@pytest.mark.parametrize(
    "identifiers",
    [
        iter(["same", "same"]),
        iter(["bad value", "valid"]),
        iter(["a", "b", "b"]),
        iter(["a", "b", "a"]),
    ],
)
def test_bad_ids_and_failed_finish_keep_the_trace(
    identifiers: Iterator[str],
) -> None:
    session = new_session(identifiers=identifiers)
    try:
        handle = begin(session)
    except TraceValidationError:
        assert not session.read_trace().events
    else:
        with pytest.raises(TraceValidationError):
            finish(session, handle)
        assert len(session.read_trace().events) == 1


@pytest.mark.parametrize("tick", [float("nan"), float("inf"), -float("inf"), True, "secret"])
def test_trace_rejects_an_invalid_clock_value_before_saving_an_event(tick: Any) -> None:
    session = new_session(ticks=iter([tick]))
    with pytest.raises(TraceValidationError, match=TRACE_CLOCK_INVALID):
        begin(session)
    assert not session.read_trace().events


@pytest.mark.parametrize("ticks", [[2.0, 1.0, 3.0], [0.0, 1e308, 1.0]])
def test_invalid_finish_clock_remains_open_and_can_recover(ticks: list[float]) -> None:
    session = new_session(ticks=iter(ticks))
    handle = begin(session)
    with pytest.raises(TraceValidationError, match=TRACE_CLOCK_INVALID):
        finish(session, handle)
    with pytest.raises(TraceValidationError, match=TRACE_UNFINISHED_ACTION):
        session.seal()
    finish(session, handle)
    assert len(session.seal().events) == 2


@pytest.mark.parametrize("moment", [datetime(2026, 1, 1), "bad", None])
def test_naive_or_malformed_wall_clock(moment: Any) -> None:
    session = new_session(moments=iter([moment]))
    with pytest.raises(TraceValidationError, match=TRACE_CLOCK_INVALID):
        begin(session)


def test_wall_time_can_move_back_without_changing_monotonic_duration() -> None:
    session = new_session(moments=iter([START, START - timedelta(days=1)]), ticks=iter([1.0, 1.5]))
    handle = begin(session)
    finish(session, handle)
    sealed = session.seal()
    assert sealed.events[1].recorded_at < sealed.events[0].recorded_at
    assert sealed.events[1].details.duration_ms == 500


def test_reentrant_source_rejects_without_deadlock_or_partial_append() -> None:
    session: TraceSession
    calls = 0

    def new_id() -> str:
        nonlocal calls
        calls += 1
        with pytest.raises(TraceValidationError):
            session.read_trace()
        return f"id-{calls}"

    session = TraceSession(
        parse_basic_run_trace(trace_doc(sealed=False)),
        new_id=new_id,
        clock=lambda: START,
        monotonic=lambda: 1.0,
    )
    handle = begin(session)
    finish(session, handle)
    assert len(session.seal().events) == 2


def test_finish_reservation_action_count_and_oversized_result() -> None:
    document = trace_doc(sealed=False)
    document["limits"].update(
        max_actions=1, max_events=2, max_event_bytes=2500, max_total_bytes=8000
    )
    session = new_session(document)
    handle = begin(session)
    with pytest.raises(TraceValidationError, match=TRACE_LIMIT_EXCEEDED):
        begin(session)
    details = events()[1]["details"]
    huge = details["result"]
    huge["inference"]["requested_model"]["model_id"] = "x" * 256
    huge["inference"]["resolved_model"]["model_id"] = "x" * 256
    huge["request_observation"]["model"]["model_id"] = "x" * 256
    with pytest.raises(TraceValidationError):
        finish(session, handle, result=huge)
    finish(session, handle)
    assert len(basic_run_trace_json_bytes(session.seal())) <= 8000


async def test_finished_call_keeps_usage_without_saving_content() -> None:
    session, recorder = new_session(), InMemoryCallRecorder()
    usage = Usage(
        input_tokens=Measurement.reported(0),
        output_tokens=Measurement.unavailable("not-reported"),
        provider_latency_ms=Measurement.reported(3),
    )
    adapter = FakeInferenceAdapter(
        [
            FakeReply(
                completion_text=SECRET,
                usage=usage,
                tool_requests=(ToolRequest(name="read", arguments_json=SECRET),),
            )
        ]
    )
    port = traced(session, adapter, recorder)
    request = make_request(content=SECRET, tools=(ToolDeclaration(name="read"),))
    result = await port.invoke(request, scope=scope())
    assert result.completion_text == SECRET
    assert recorder.results == (result,) and len(adapter.received) == 1
    assert port.provider == "fake" and port.limits == LIMITS
    saved_trace = session.seal()
    finish_event = saved_trace.events[1]
    assert isinstance(finish_event.details.result, LlmResult)
    observed = finish_event.details.result.inference
    assert observed.adapter_invoked and observed.usage == usage
    assert (
        observed.requested_model == request.model
        and observed.effective_settings == result.effective_settings
    )
    assert SECRET not in basic_run_trace_json_bytes(saved_trace).decode()
    assert saved_trace.events[0].basis.kind == "raw_evidence"
    assert saved_trace.events[0].basis.state_version is None


@pytest.mark.parametrize(
    "outcome", ["pre", "post", "provider", "adapter", "timeout", "unregistered"]
)
async def test_failure_trace_records_dispatch_and_unknown_model_use(outcome: str) -> None:
    reply = {
        "pre": FakeReply(),
        "post": FakeReply(completion_text="x" * (LIMITS.max_output_chars + 1)),
        "provider": FakeReply(error=ProviderError(provider_code="safe-code")),
        "adapter": FakeReply(error=ValueError(SECRET)),
        "timeout": FakeReply(hang=True),
        "unregistered": FakeReply(
            tool_requests=(ToolRequest(name="unknown", arguments_json=SECRET),)
        ),
    }[outcome]
    session = new_session()
    adapter = FakeInferenceAdapter([reply])
    request = make_request(
        timeout_ms=1 if outcome == "timeout" else 5000,
        content="x" * (LIMITS.max_input_chars + 1) if outcome == "pre" else SECRET,
    )
    result = await traced(session, adapter).invoke(request, scope=scope())
    saved_trace = session.seal()
    observed = saved_trace.events[1].details.result
    assert isinstance(observed, LlmResult)
    assert observed.inference.status == result.status
    assert observed.inference.adapter_invoked == (outcome != "pre")
    assert len(adapter.received) == int(outcome != "pre")
    assert observed.inference.usage.input_tokens.availability == "unavailable"
    assert SECRET not in basic_run_trace_json_bytes(saved_trace).decode()


async def test_cancellation_records_actual_result_then_reraises_original() -> None:
    session = new_session()
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    task = asyncio.create_task(traced(session, adapter).invoke(make_request(), scope=scope()))
    await adapter.call_started(0).wait()
    task.cancel("caller-cancel")
    with pytest.raises(asyncio.CancelledError, match="caller-cancel"):
        await task
    observed = session.seal().events[1].details.result
    assert isinstance(observed, LlmResult)
    assert observed.inference.status == CALL_CANCELLED and observed.inference.adapter_invoked


async def test_concurrent_invocations_have_isolated_recorders_and_out_of_order_finishes() -> None:
    session = new_session()
    adapter = FakeInferenceAdapter([FakeReply(hang=True), FakeReply(completion_text="second")])
    port = traced(session, adapter)
    first = asyncio.create_task(port.invoke(make_request(call_id="first"), scope=scope()))
    await adapter.call_started(0).wait()
    second = await port.invoke(
        make_request(call_id="second"),
        scope=scope(request_input=available("inference_request", "second-input")),
    )
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    saved_trace = session.seal()
    assert [event.phase for event in saved_trace.events] == [
        "started",
        "started",
        "finished",
        "finished",
    ]
    assert isinstance(saved_trace.events[2].details.result, LlmResult)
    assert saved_trace.events[2].details.result.inference.call_id == second.call_id
    assert isinstance(saved_trace.events[3].details.result, LlmResult)
    assert saved_trace.events[3].details.result.inference.call_id == "first"


@pytest.mark.parametrize("available_request", [True, False])
async def test_input_retention_does_not_claim_provider_dispatch(available_request: bool) -> None:
    session = new_session()
    adapter = FakeInferenceAdapter([])
    saved = scope() if available_request else scope(request_input=unavailable("not_saved"))
    result = await traced(session, adapter).invoke(make_request(provider="other"), scope=saved)
    assert not result.adapter_invoked
    saved_trace = session.seal()
    operation = saved_trace.events[0].details.operation
    assert operation.request.status == ("available" if available_request else "unavailable")


@pytest.mark.parametrize(
    "bad", ["request", "context", "version", "role", "retention", "representation"]
)
async def test_invalid_request_uses_independent_scope_and_never_dispatches(bad: str) -> None:
    session = new_session()
    adapter = FakeInferenceAdapter([])
    request = make_request()
    saved = scope()
    if bad == "request":
        request = request.model_copy(
            update={"messages": (Message.model_construct(role="user", content=""),)}
        )
        request.__dict__[SECRET] = SECRET
    elif bad in ("context", "version", "role"):
        key, value = {
            "context": ("run_id", "another-run"),
            "version": ("state_version", 1),
            "role": ("role", "unexpected"),
        }[bad]
        request = request.model_copy(
            update={"context": request.context.model_copy(update={key: value})}
        )
    elif bad == "retention":
        saved = scope(request_input=unavailable("not-assembled"))
    else:
        saved = scope(request_input=available("tool_arguments"))
    with pytest.raises(TraceValidationError) as raised:
        await traced(session, adapter).invoke(request, scope=saved)
    assert not adapter.received and SECRET not in str(raised.value.to_dict())
    saved_trace = session.seal()
    assert saved_trace.events[0].run_id == "run-1"
    assert saved_trace.events[0].details.operation.request.reason == "invalid-request"
    assert saved_trace.events[1].details.status == TRACE_ACTION_REJECTED


async def test_scope_validation_and_capacity_admission_precede_dispatch() -> None:
    document = trace_doc(sealed=False)
    document["limits"]["max_total_bytes"] = 1000
    session = new_session(document)
    adapter = FakeInferenceAdapter([])
    port = traced(session, adapter)
    malformed = scope().model_copy(update={SECRET: SECRET})
    with pytest.raises(TraceValidationError) as raised:
        await port.invoke(make_request(), scope=malformed)
    assert SECRET not in str(raised.value.to_dict())
    with pytest.raises(TraceValidationError, match=TRACE_LIMIT_EXCEEDED):
        await port.invoke(make_request(), scope=scope())
    assert not adapter.received and not session.read_trace().events


@pytest.mark.parametrize("cancelled", [False, True])
async def test_downstream_failure_keeps_actual_observation_and_original(
    cancelled: bool,
) -> None:
    original = asyncio.CancelledError(SECRET) if cancelled else RuntimeError(SECRET)

    class Recorder:
        def record(self, result: InferenceResult) -> None:
            object.__setattr__(result.context, "run_id", "mutated-after-observation")
            raise original

    session = new_session()
    with pytest.raises(type(original)) as raised:
        await traced(session, FakeInferenceAdapter([FakeReply()]), Recorder()).invoke(
            make_request(), scope=scope()
        )
    assert raised.value is original
    saved_trace = session.seal()
    assert saved_trace.events[1].details.status == TRACE_ACTION_SUCCEEDED
    assert SECRET not in basic_run_trace_json_bytes(saved_trace).decode()


@pytest.mark.parametrize("cancelled", [False, True])
async def test_finish_failure_never_replaces_original_or_cancellation(cancelled: bool) -> None:
    original = RuntimeError(SECRET)

    class Recorder:
        def record(self, result: InferenceResult) -> None:
            raise original

    session = new_session(ticks=iter([1.0, float("nan")]))
    adapter = FakeInferenceAdapter([FakeReply(hang=cancelled)])
    task = asyncio.create_task(
        traced(session, adapter, Recorder()).invoke(make_request(), scope=scope())
    )
    if cancelled:
        await adapter.call_started(0).wait()
        task.cancel("original-cancel")
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError) as raised:
        await task
    if not cancelled:
        assert raised.value is original
    assert "trace finish recording failed; action remains open" in raised.value.__notes__
    assert all(SECRET not in note for note in raised.value.__notes__)
    assert len(session.read_trace().events) == 1
    with pytest.raises(TraceValidationError, match=TRACE_UNFINISHED_ACTION):
        session.seal()


async def test_successful_operation_with_failed_finish_propagates_and_leaves_open() -> None:
    session = new_session(ticks=iter([1.0, float("nan")]))
    adapter = FakeInferenceAdapter([FakeReply()])
    with pytest.raises(TraceValidationError, match=TRACE_CLOCK_INVALID):
        await traced(session, adapter).invoke(make_request(), scope=scope())
    assert len(adapter.received) == len(session.read_trace().events) == 1


async def test_port_clock_failure_remains_unknown_not_false_dispatch() -> None:
    session = new_session()
    adapter = FakeInferenceAdapter([])
    original = ValueError(SECRET)

    def fail_clock() -> datetime:
        raise original

    with pytest.raises(ValueError) as raised:
        await traced(session, adapter, clock=fail_clock).invoke(make_request(), scope=scope())
    assert raised.value is original and not adapter.received
    saved_trace = session.seal()
    assert saved_trace.events[1].details.result.observation == "unavailable"
    assert SECRET not in basic_run_trace_json_bytes(saved_trace).decode()


async def test_result_adapter_rejects_changed_context_without_fabricating_ending() -> None:
    class MutatingAdapter(FakeInferenceAdapter):
        async def generate(self, request: InferenceRequest) -> AdapterResponse:
            response = await super().generate(request)
            object.__setattr__(request.context, "run_id", "wrong-run")
            return response

    session = new_session()
    recorder = InMemoryCallRecorder()
    with pytest.raises(TraceValidationError, match=TRACE_CALL_MISMATCH):
        await traced(session, MutatingAdapter([FakeReply()]), recorder).invoke(
            make_request(), scope=scope()
        )
    assert not recorder.results
    assert len(session.read_trace().events) == 1


async def test_safe_result_adapter_uses_original_attributes_not_subclass_serializer() -> None:
    request = make_request()
    result = await InferencePort(
        FakeInferenceAdapter([FakeReply(completion_text=SECRET)]), limits=LIMITS
    ).invoke(request)

    class AliasModel(ModelIdentity):
        model_id: str = Field(alias="injected-model")

        @model_serializer
        def hide(self) -> dict[str, object]:
            return request.model.model_dump()

    forged = result.model_copy(
        update={
            "requested_model": AliasModel.model_construct(
                provider="fake",
                model_id="changed-model",
                revision=None,
                revision_status="provider_managed",
            )
        }
    )
    observation = events()[0]["details"]["operation"]["request"]
    from incident_platform.tracing.model import AvailableRequest

    with pytest.raises(TraceValidationError, match=TRACE_CALL_MISMATCH):
        _observation(forged, request, AvailableRequest.model_validate(observation))
    result.__dict__[SECRET] = SECRET
    with pytest.raises(TraceValidationError) as raised:
        _observation(result, request, AvailableRequest.model_validate(observation))
    assert SECRET not in str(raised.value.to_dict())


async def test_state_basis_reuses_shared_binding_and_role_identity() -> None:
    session = new_session()
    request = make_request()
    request = request.model_copy(
        update={
            "context": request.context.model_copy(update={"state_version": 0, "role": ROLE_PLANNING})
        }
    )
    saved = scope(
        actor={
            "kind": "agent",
            "agent_id": "agent-1",
            "role": {"role_id": ROLE_PLANNING, "role_version": "plan_from_state"},
        },
        basis={"kind": "incident_state", "state": state_binding()},
    )
    await traced(session, FakeInferenceAdapter([FakeReply()])).invoke(request, scope=saved)
    assert session.seal().events[0].basis.state == saved.basis.state


def test_event_budget_reserves_exact_future_seal_overhead() -> None:
    import json

    initial = new_session()
    handle = begin(initial)
    finish(initial, handle)
    finish_bytes = len(
        json.dumps(
            initial.seal().events[1].model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )
    document = trace_doc(sealed=False)
    document["limits"].update(max_actions=1, max_events=2, max_event_bytes=finish_bytes)
    cap = document["limits"]["max_total_bytes"]
    for _ in range(4):
        document["limits"]["max_total_bytes"] = cap
        session = new_session(document)
        begin(session)
        required = len(basic_run_trace_json_bytes(session.read_trace())) + finish_bytes + 1 + 2
        if required == cap:
            break
        cap = required
    document["limits"]["max_total_bytes"] = cap
    session = new_session(document)
    handle = begin(session)
    finish(session, handle)
    assert len(basic_run_trace_json_bytes(session.seal())) == cap
    document["limits"]["max_total_bytes"] = cap - 1
    interrupted = new_session(document)
    with pytest.raises(TraceValidationError, match=TRACE_LIMIT_EXCEEDED):
        begin(interrupted)
    assert not interrupted.read_trace().events


def test_empty_open_header_remains_readable_when_seal_would_exceed_budget() -> None:
    document = trace_doc(sealed=False)
    for _ in range(4):
        size = len(basic_run_trace_json_bytes(parse_basic_run_trace(document)))
        document["limits"]["max_total_bytes"] = size
    session = new_session(document)
    assert len(basic_run_trace_json_bytes(session.read_trace())) == size
    with pytest.raises(TraceValidationError, match=TRACE_LIMIT_EXCEEDED):
        session.seal()
    assert session.read_trace().trace_status == "open"


def test_malformed_handle_and_unrepresentable_utc_or_tick_are_safe() -> None:
    session = new_session()
    with pytest.raises(TraceValidationError, match=TRACE_ACTION_LIFECYCLE_INVALID):
        finish(session, SECRET)
    session = new_session(ticks=iter([10**10000]))
    with pytest.raises(TraceValidationError, match=TRACE_CLOCK_INVALID):
        begin(session)
    impossible = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
    session = new_session(moments=iter([impossible]))
    with pytest.raises(TraceValidationError, match=TRACE_CLOCK_INVALID):
        begin(session)


async def test_invalid_request_and_recording_failures_keep_original_safe_rejection() -> None:
    for bad_clock in (False, True):
        document = trace_doc(sealed=False)
        if not bad_clock:
            document["limits"]["max_total_bytes"] = 1000
        session = new_session(document, ticks=iter([1.0, float("nan")]) if bad_clock else None)
        request = make_request().model_copy(update={SECRET: SECRET})
        adapter = FakeInferenceAdapter([])
        with pytest.raises(TraceValidationError) as raised:
            await traced(session, adapter).invoke(request, scope=scope())
        assert raised.value.code == TRACE_RESULT_MISMATCH
        expected = (
            "trace finish recording failed; action remains open"
            if bad_clock
            else "trace start recording failed; dispatch was not attempted"
        )
        assert raised.value.__notes__ == [expected]
        assert SECRET not in str(raised.value.to_dict()) and not adapter.received
        assert len(session.read_trace().events) == int(bad_clock)


@pytest.mark.parametrize("finish_fails", [False, True])
async def test_cancellation_before_saving_the_result_leaves_call_status_unknown(finish_fails: bool) -> None:
    original = asyncio.CancelledError("clock-cancel")

    def cancel_clock() -> datetime:
        raise original

    session = new_session(ticks=iter([1.0, float("nan")]) if finish_fails else None)
    adapter = FakeInferenceAdapter([])
    with pytest.raises(asyncio.CancelledError) as raised:
        await traced(session, adapter, clock=cancel_clock).invoke(make_request(), scope=scope())
    assert raised.value is original and not adapter.received
    if finish_fails:
        assert raised.value.__notes__ == ["trace finish recording failed; action remains open"]
        assert len(session.read_trace().events) == 1
    else:
        ended = session.seal().events[1]
        assert ended.details.status == TRACE_ACTION_CANCELLED
        assert ended.details.result.observation == "unavailable"


@pytest.mark.parametrize(
    "mutation",
    ["extra", "private", "fields_set", "missing_metadata", "custom_metadata", "nan", "nested"],
)
async def test_trace_rejects_unsafe_metadata_without_exposing_it(mutation: str) -> None:
    request = make_request()
    result = await InferencePort(FakeInferenceAdapter([FakeReply()]), limits=LIMITS).invoke(request)
    if mutation == "extra":
        object.__setattr__(result, "__pydantic_extra__", {SECRET: SECRET})
    elif mutation == "private":
        object.__setattr__(result, "__pydantic_private__", {SECRET: SECRET})
    elif mutation == "fields_set":
        object.__setattr__(result, "__pydantic_fields_set__", {SECRET})
    elif mutation == "missing_metadata":
        object.__delattr__(result, "__pydantic_private__")
    elif mutation == "custom_metadata":

        class Poison(dict[str, object]):
            def items(self) -> Any:
                pytest.fail("custom metadata must never execute")

        object.__setattr__(result, "__pydantic_extra__", Poison())
    elif mutation == "nan":
        object.__setattr__(result.usage.input_tokens, "value", float("nan"))
    else:
        object.__setattr__(result.requested_model, "__pydantic_private__", {SECRET: SECRET})
    from incident_platform.tracing.model import UnavailableRequest

    with pytest.raises(TraceValidationError) as raised:
        _observation(
            result, request, UnavailableRequest(status="unavailable", reason="not_saved")
        )
    assert SECRET not in str(raised.value.to_dict())


async def test_trace_hides_unexpected_provider_error_details() -> None:
    exception_type = type(SECRET, (RuntimeError,), {})
    for error in (exception_type(SECRET), ProviderError(provider_code=SECRET)):
        session = new_session()
        adapter = FakeInferenceAdapter([FakeReply(error=error)])
        result = await traced(session, adapter).invoke(make_request(), scope=scope())
        assert result.error is not None
        assert SECRET not in basic_run_trace_json_bytes(session.seal()).decode()


def test_failed_oversized_finish_keeps_reserved_capacity_for_valid_finish() -> None:
    session = new_session()
    handle = begin(session)
    issues = tuple(
        {"code": OPERATION_ERROR, "location": [], "exception_kind": None} for _ in range(9)
    )
    with pytest.raises(TraceValidationError, match=TRACE_LIMIT_EXCEEDED):
        finish(session, handle, issues=issues)
    finish(session, handle)
    assert len(session.seal().events) == 2


@pytest.mark.parametrize("source", ["id", "wall", "monotonic"])
def test_injected_source_exception_is_a_closed_recording_failure(source: str) -> None:
    def fail() -> Any:
        raise RuntimeError(SECRET)

    session = TraceSession(
        parse_basic_run_trace(trace_doc(sealed=False)),
        new_id=fail if source == "id" else lambda: "id-1",
        clock=fail if source == "wall" else lambda: START,
        monotonic=fail if source == "monotonic" else lambda: 1.0,
    )
    # Non-ID sources must be reached after two distinct generated IDs.
    if source != "id":
        ids = (f"id-{i}" for i in count())
        session = TraceSession(
            parse_basic_run_trace(trace_doc(sealed=False)),
            new_id=lambda: next(ids),
            clock=fail if source == "wall" else lambda: START,
            monotonic=fail if source == "monotonic" else lambda: 1.0,
        )
    with pytest.raises(TraceValidationError) as raised:
        begin(session)
    assert SECRET not in str(raised.value.to_dict())
    assert raised.value.code == (
        TRACE_ACTION_LIFECYCLE_INVALID if source == "id" else TRACE_CLOCK_INVALID
    )
    assert not session.read_trace().events
