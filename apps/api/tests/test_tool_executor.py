"""Actual bounded dispatch and read-only SOP/DT integration; no live provider or domain approval."""

import asyncio
import json
from dataclasses import asdict, replace
from typing import Any  # Adversarial models and existing heterogeneous source fixtures.

import pytest
from pydantic import BaseModel, ConfigDict, StrictStr, field_validator
from sop_engine_fixtures import definition
from test_action_trace_runtime import new_session, scope, traced
from test_digital_twin_context import _environment
from test_inference_port import make_request
from trace_fixtures import events

from incident_platform.contracts.artifact_references import ArtifactHash, SopSourceRef
from incident_platform.digital_twin.query_model import GraphScope
from incident_platform.inference import FakeInferenceAdapter, FakeReply, InMemoryCallRecorder
from incident_platform.inference.model import ToolDeclaration, ToolRequest
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.loader import parse_sop_definition
from incident_platform.tools.builtins import read_only_registry
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import ToolDefinition, ToolLimits, ToolScope
from incident_platform.tracing.model import ToolContract

SECRET = "do-not-retain-credential"


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    value: StrictStr


async def echo(context: Any, arguments: BaseModel) -> object:
    return arguments


def spec(handler: Any = echo) -> ToolDefinition:
    return ToolDefinition(
        ToolDeclaration(name="test.read", version="1.0.0"),
        ToolContract(schema_id="test_arguments", schema_version="1.0.0"),
        ToolContract(schema_id="test_result", schema_version="1.0.0"),
        Payload,
        Payload,
        handler,
    )


class Permissions:
    def __init__(self) -> None:
        self.allowed: bool = True
        self.error: BaseException | None = None
        self.calls: list[Any] = []

    def authorize(self, context: Any, tool: Any, arguments: Any) -> bool:
        self.calls.append((context, tool, arguments))
        if self.error is not None:
            raise self.error
        return self.allowed


def executor(
    *,
    handler: Any = echo,
    registry: ToolRegistry | None = None,
    allowed_tools: tuple[ToolDeclaration, ...] | None = None,
    **limits: int,
) -> tuple[ToolExecutor, Any, Permissions]:
    session = new_session()
    start = events("tool_call")[0]
    actor, basis = start["actor"], start["basis"]
    scope = ToolScope.model_validate(
        {
            "context": {
                "run_id": "run-1",
                "trace_id": "trace-1",
                "incident_id": "incident-1",
                "state_version": basis["state"]["state_version"]
                if basis["kind"] == "incident_state"
                else None,
                "role": actor.get("role", {}).get("role_id") if actor.get("role") else None,
            },
            "actor": actor,
            "basis": basis,
            "policy": start["details"]["operation"]["policy"],
            "allowed_tools": allowed_tools if allowed_tools is not None else (spec().declaration,),
        }
    )
    permission = Permissions()
    port = ToolExecutor(
        registry if registry is not None else ToolRegistry((spec(handler),)),
        scope=scope,
        permissions=permission,
        session=session,
        limits=ToolLimits(
            **{
                "max_input_chars": 10000,
                "max_output_bytes": 100000,
                "max_timeout_ms": 5000,
                "max_attempts": 10,
                **limits,
            }
        ),
    )
    return port, session, permission


def request(raw: str = '{"value":"test"}', **changes: Any) -> ToolRequest:
    return ToolRequest(
        name=changes.get("name", "test.read"),
        version=changes.get("version", "1.0.0"),
        arguments_json=raw,
    )


@pytest.mark.asyncio
async def test_dispatch_retains_actual_output_and_same_run_permission() -> None:
    port, session, policy = executor()
    result = await port.execute(request(), timeout_ms=1000)
    assert result.status == "succeeded" and result.result == Payload(value="test")
    assert result.handler_invoked and policy.calls[0][0].run_id == "run-1"
    trace = session.seal()
    reference = trace.events[1].details.result.output.reference
    assert json.loads(port.retained_input(reference)) == {"value": "test"}
    assert port.retained_input(reference.model_copy(update={"input_id": "foreign"})) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw", "changes", "limit", "code"),
    [
        ("{}", {}, {}, "INVALID_ARGUMENTS"),
        ('{"value":false}', {}, {}, "INVALID_ARGUMENTS"),
        ('{"value":"a","value":"b"}', {}, {}, "INVALID_ARGUMENTS"),
        ('{"value":NaN}', {}, {}, "INVALID_ARGUMENTS"),
        ('{"value":"a","secret":"x"}', {}, {}, "INVALID_ARGUMENTS"),
        ('{"value":"x"}', {"name": "actuate"}, {}, "UNREGISTERED_OPERATION"),
        ('{"value":"x"}', {"version": "2.0.0"}, {}, "UNREGISTERED_OPERATION"),
        ('{"value":"long"}', {}, {"max_input_chars": 1}, "INPUT_TOO_LARGE"),
    ],
)
async def test_untrusted_requests_do_not_dispatch(
    raw: str, changes: Any, limit: Any, code: str
) -> None:
    calls = []

    async def handler(context: Any, arguments: Any) -> object:
        calls.append(arguments)
        return arguments

    port, session, policy = executor(handler=handler, **limit)
    result = await port.execute(request(raw, **changes), timeout_ms=1000)
    assert result.status == "rejected" and result.error_code == code
    assert not result.handler_invoked and not calls and not policy.calls
    assert len(session.seal().events) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_argument_validator_failure_finishes_without_dispatch(cancelled: bool) -> None:
    class FaultyPayload(Payload):
        @field_validator("value")
        @classmethod
        def reject(cls, value: str) -> str:
            if cancelled:
                raise asyncio.CancelledError()
            raise RuntimeError(SECRET)

    registry = ToolRegistry((replace(spec(), input_type=FaultyPayload),))
    port, session, policy = executor(registry=registry)
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await port.execute(request(), timeout_ms=1000)
        observation = port.cancelled_execution
        assert observation is not None and not observation.handler_invoked
    else:
        result = await port.execute(request(), timeout_ms=1000)
        assert result.status == "error" and result.error_code == "OPERATION_ERROR"
        assert not result.handler_invoked
    assert not policy.calls
    trace = session.seal()
    assert len(trace.events) == 2
    assert trace.events[1].details.status == ("cancelled" if cancelled else "error")
    assert SECRET not in trace.model_dump_json()


@pytest.mark.asyncio
async def test_disallowed_permission_and_attempt_bounds_are_traced() -> None:
    port, session, policy = executor(allowed_tools=())
    assert (await port.execute(request(), timeout_ms=1000)).error_code == "DISALLOWED_OPERATION"
    assert not policy.calls
    session.seal()
    port, session, policy = executor(max_attempts=1)
    policy.allowed = False
    assert (await port.execute(request(), timeout_ms=1000)).error_code == "PERMISSION_DENIED"
    policy.allowed = True
    assert (await port.execute(request(), timeout_ms=1000)).error_code == "POLICY_REJECTED"
    assert len(policy.calls) == 1
    session.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -1, True, 5001])
async def test_timeout_bounds_are_validated_before_dispatch(value: Any) -> None:
    port, session, policy = executor()
    assert (await port.execute(request(), timeout_ms=value)).error_code == "TIMEOUT_TOO_LONG"
    assert not policy.calls
    session.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["error", "timeout", "invalid", "oversize", "inner-timeout"])
async def test_failure_diagnostics_are_safe_and_retained(kind: str) -> None:
    async def handler(context: Any, arguments: Any) -> object:
        if kind == "error":
            raise RuntimeError(SECRET)
        if kind == "inner-timeout":
            raise TimeoutError(SECRET)
        if kind == "timeout":
            await asyncio.Event().wait()
        return {"value": False} if kind == "invalid" else {"value": "long"}

    port, session, _ = executor(handler=handler, max_output_bytes=1)
    result = await port.execute(request(), timeout_ms=20 if kind == "timeout" else 1000)
    assert result.status == ("timeout" if kind == "timeout" else "error")
    assert result.handler_invoked and result.result is None
    assert SECRET not in repr(result) + session.seal().model_dump_json()


@pytest.mark.asyncio
async def test_cancel_reaches_caller_and_is_traced() -> None:
    started = asyncio.Event()

    async def handler(context: Any, arguments: Any) -> object:
        started.set()
        await asyncio.Event().wait()

    port, session, _ = executor(handler=handler)
    task = asyncio.create_task(port.execute(request(), timeout_ms=1000))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    trace = session.seal()
    assert trace.events[1].details.status == "cancelled"


@pytest.mark.asyncio
async def test_policy_failure_has_no_handler_or_secret_leak() -> None:
    port, session, policy = executor()
    policy.error = RuntimeError(SECRET)
    result = await port.execute(request(), timeout_ms=1000)
    assert result.error_code == "OPERATION_ERROR" and not result.handler_invoked
    assert SECRET not in session.seal().model_dump_json()


def test_registry_rejects_duplicates_and_actuating_handlers() -> None:
    with pytest.raises(ValueError):
        ToolRegistry((spec(), spec()))
    with pytest.raises(ValueError):
        ToolRegistry((replace(spec(), effects="actuation"),))


class Sources:
    def __init__(self, sop: Any, snapshot: Any) -> None:
        self.sop, self.snapshot = sop, snapshot
        self.calls: list[tuple[str, str]] = []

    async def sop_json(self, context: Any, reference: Any) -> bytes | None:
        self.calls.append(("sop", context.run_id))
        return self.sop

    async def snapshot_json(self, context: Any, identity: Any) -> bytes | None:
        self.calls.append(("snapshot", context.run_id))
        return self.snapshot


class GraphPolicy:
    def __init__(self, scope: Any) -> None:
        self.scope = scope

    async def scope_for(self, context: Any, query: Any) -> Any:
        return self.scope


def builtin_environment() -> tuple[Any, Any, Any, Any]:
    environment = _environment()
    query = environment.query.to_graph_query()
    access = environment.policy.access
    scope = GraphScope.model_validate(
        {
            "bound_query": query,
            **{
                name: getattr(access, name)
                for name in GraphScope.model_fields
                if name != "bound_query"
            },
        }
    )
    sop = parse_sop_definition(definition())
    reference = SopSourceRef(
        schema_id="sop_definition",
        schema_version="1.0.0",
        sop_id=sop.sop_id,
        sop_data_version=sop.sop_data_version,
        artifact_hash=ArtifactHash(**asdict(hash_sop_definition(sop))),
    )
    sources = Sources(
        sop.model_dump_json().encode(), environment.snapshot.model_dump_json().encode()
    )
    policy = GraphPolicy(scope)
    registry = read_only_registry(sources=sources, graph_policy=policy)
    port, session, _ = executor(
        registry=registry,
        allowed_tools=(
            ToolDeclaration(name="sop.read", version="1.0.0"),
            ToolDeclaration(name="dt.graph.read", version="1.0.0"),
        ),
    )
    return port, session, sources, (policy, query, reference)


@pytest.mark.asyncio
async def test_real_read_tools_return_exact_sop_and_bounded_graph_without_state_mutation() -> None:
    port, session, sources, (_, query, reference) = builtin_environment()
    sop = await port.execute(request(reference.model_dump_json(), name="sop.read"), timeout_ms=1000)
    graph = await port.execute(
        request(query.model_dump_json(), name="dt.graph.read"), timeout_ms=1000
    )
    assert sop.status == graph.status == "succeeded"
    assert sop.result.sop_id == reference.sop_id
    assert graph.result.query == query and graph.result.resolution_status == "resolved"
    assert sources.calls == [("sop", "run-1"), ("snapshot", "run-1")]
    assert len(session.seal().events) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [
        "missing-sop",
        "wrong-sop",
        "bad-sop",
        "missing-dt",
        "wrong-dt",
        "denied-graph",
        "wrong-scope",
    ],
)
async def test_builtin_sources_and_scope_fail_closed(kind: str) -> None:
    port, session, sources, (policy, query, reference) = builtin_environment()
    name, arguments = "dt.graph.read", query
    if kind.endswith("sop"):
        name, arguments = "sop.read", reference
        sources.sop = None if kind == "missing-sop" else b"{}"
        if kind == "wrong-sop":
            document = json.loads(parse_sop_definition(definition()).model_dump_json())
            document["sop_data_version"] = "other-version"
            sources.sop = json.dumps(document).encode()
    elif kind == "missing-dt":
        sources.snapshot = None
    elif kind == "wrong-dt":
        sources.snapshot = b"{}"
    elif kind == "denied-graph":
        policy.scope = None
    else:
        policy.scope = policy.scope.model_copy(
            update={"bound_query": query.model_copy(update={"query_id": "other"})}
        )
    result = await port.execute(request(arguments.model_dump_json(), name=name), timeout_ms=1000)
    assert result.status == "error" and result.result is None
    if kind in ("denied-graph", "wrong-scope"):
        assert sources.calls == []
    session.seal()


@pytest.mark.asyncio
async def test_policy_cancellation_is_preserved_and_traced() -> None:
    port, session, policy = executor()
    policy.error = asyncio.CancelledError(SECRET)
    with pytest.raises(asyncio.CancelledError):
        await port.execute(request(), timeout_ms=1000)
    assert session.seal().events[1].details.status == "cancelled"


@pytest.mark.asyncio
async def test_trace_start_failure_prevents_dispatch() -> None:
    port, session, policy = executor()
    session.seal()
    with pytest.raises(Exception, match="TRACE_ACTION_LIFECYCLE_INVALID"):
        await port.execute(request(), timeout_ms=1000)
    assert not policy.calls


@pytest.mark.asyncio
async def test_explicit_retry_is_separate_attempt_without_hidden_dispatch() -> None:
    port, session, policy = executor()
    policy.allowed = False
    first = await port.execute(request(), timeout_ms=1000)
    policy.allowed = True
    second = await port.execute(request(), timeout_ms=1000, retry_of_action_id=first.action_id)
    assert first.action_id != second.action_id and len(policy.calls) == 2
    assert session.seal().events[2].retry_of_action_id == first.action_id


@pytest.mark.parametrize("change", ["run", "version", "role", "duplicates"])
def test_scope_mismatch_is_rejected_before_any_trace_or_dispatch(change: str) -> None:
    port, session, policy = executor()
    raw = port._scope.model_dump(mode="python")
    if change == "run":
        raw["context"]["run_id"] = "other"
    elif change == "version":
        raw["context"]["state_version"] = 100
    elif change == "role":
        raw["context"]["role"] = "other"
    else:
        raw["allowed_tools"] = (*raw["allowed_tools"], *raw["allowed_tools"])
    with pytest.raises(ValueError):
        ToolExecutor(
            ToolRegistry((spec(),)),
            scope=ToolScope.model_validate(raw),
            permissions=policy,
            limits=port._limits,
            session=session,
        )
    assert not session.seal().events


@pytest.mark.asyncio
async def test_cancellation_finish_failure_keeps_original_cancellation(monkeypatch: Any) -> None:
    port, session, policy = executor()
    original = asyncio.CancelledError("caller-cancelled")
    policy.error = original

    def broken_finish(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(SECRET)

    monkeypatch.setattr(session, "finish", broken_finish)
    with pytest.raises(asyncio.CancelledError) as caught:
        await port.execute(request(), timeout_ms=1000)
    assert caught.value is original
    assert caught.value.__notes__ == ["tool finish recording failed; action remains open"]
    assert session.snapshot().events[0].phase == "started"


@pytest.mark.asyncio
async def test_success_finish_failure_does_not_report_success(monkeypatch: Any) -> None:
    port, session, _ = executor()

    def broken_finish(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("recorder-unavailable")

    monkeypatch.setattr(session, "finish", broken_finish)
    with pytest.raises(RuntimeError, match="recorder-unavailable"):
        await port.execute(request(), timeout_ms=1000)
    assert len(session.snapshot().events) == 1


class ResultSource:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.failure: BaseException | None = None

    def result_for(self, call_id: str) -> object | None:
        if self.failure is not None:
            raise self.failure
        return self.result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "no-reader",
        "missing",
        "ordinal",
        "arguments",
        "call",
        "run",
        "trace",
        "incident",
        "version",
        "role",
        "status",
        "error",
        "cancel",
    ],
)
async def test_linked_dispatch_requires_exact_actual_provider_request(fault: str) -> None:
    port, session, policy = executor()
    proposed = request()
    recorder = InMemoryCallRecorder()
    adapter = FakeInferenceAdapter([FakeReply(tool_requests=(proposed,))])
    llm_request = make_request(tools=(spec().declaration,)).model_copy(
        update={"context": port._scope.context}
    )
    llm = traced(session, adapter, recorder)
    actual = await llm.invoke(llm_request, scope=scope())
    source = ResultSource(actual)
    port._inference_results = source if fault != "no-reader" else None
    ordinal = 1 if fault == "ordinal" else 0
    invocation = request('{"value":"changed"}') if fault == "arguments" else proposed
    if fault == "missing":
        source.result = None
    elif fault == "call":
        source.result = actual.model_copy(update={"call_id": "other"})
    elif fault in ("run", "trace", "incident", "version", "role"):
        key = {
            "run": "run_id",
            "trace": "trace_id",
            "incident": "incident_id",
            "version": "state_version",
            "role": "role",
        }[fault]
        value = 999 if fault == "version" else "foreign"
        source.result = actual.model_copy(
            update={"context": actual.context.model_copy(update={key: value})}
        )
    elif fault == "status":
        source.result = actual.model_copy(update={"status": "cancelled"})
    elif fault in ("error", "cancel"):
        source.failure = (
            asyncio.CancelledError(SECRET) if fault == "cancel" else RuntimeError(SECRET)
        )
    if fault == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await port.execute(
                invocation,
                timeout_ms=1000,
                requesting_call_id=actual.call_id,
                request_ordinal=ordinal,
            )
    else:
        result = await port.execute(
            invocation, timeout_ms=1000, requesting_call_id=actual.call_id, request_ordinal=ordinal
        )
        assert result.status == (
            "succeeded"
            if fault == "none"
            else "error"
            if fault in ("status", "error")
            else "rejected"
        )
        assert result.handler_invoked == (fault == "none")
    assert len(policy.calls) == (1 if fault == "none" else 0)
    assert SECRET not in session.seal().model_dump_json()


@pytest.mark.parametrize("invoked", [False, True])
async def test_cancelled_execution_observation_is_owned_detached_and_entry_bound(invoked):
    cancellation = asyncio.CancelledError("original cancellation")
    async def handler(context: Any, arguments: Any) -> object:
        raise cancellation
    port, session, policy = executor(handler=handler)
    if not invoked:
        policy.error = cancellation
    with pytest.raises(asyncio.CancelledError):
        await port.execute(request(), timeout_ms=1000)
    observed = port.cancelled_execution
    assert observed is not None and observed.handler_invoked is invoked
    assert observed.action_id == session.snapshot().events[0].action_id
    object.__setattr__(observed, "handler_invoked", not invoked)
    assert port.cancelled_execution.handler_invoked is invoked
    object.__setattr__(observed, "action_id", "other")
    assert port.cancelled_execution.action_id != "other"


@pytest.mark.parametrize("handler_error", [False, True])
async def test_cancelled_result_capture_keeps_actual_handler_entry(handler_error, monkeypatch):
    entered = []
    async def handler(context: Any, arguments: Any) -> object:
        entered.append(True)
        if handler_error:
            raise ValueError("synthetic source error")
        return arguments
    port, session, _ = executor(handler=handler)
    cancellation = asyncio.CancelledError("cancelled during result capture")
    def fail(*args, **kwargs):
        raise cancellation
    monkeypatch.setattr(session, "finish", fail)
    with pytest.raises(asyncio.CancelledError) as caught:
        await port.execute(request(), timeout_ms=1000)
    assert caught.value is cancellation and entered == [True]
    assert port.cancelled_execution.handler_invoked
    assert port.cancelled_execution.action_id == session.snapshot().events[0].action_id
