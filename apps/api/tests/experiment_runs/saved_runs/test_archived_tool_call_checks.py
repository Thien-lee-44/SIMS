"""Original executed fake tools versus trace/payload tampering, without inference service I/O."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_workflow_model_calls import installed, tool_reply

from incident_platform.experiments.storage.archive import _check_tools
from incident_platform.tracing.model import _TraceRecord


async def run_tool_and_read_trace() -> tuple[SimpleNamespace, tuple[_TraceRecord, ...]]:
    bridge, _sources, _adapter, request, trace_scope, *_ = installed([tool_reply()])
    await bridge.invoke(request, scope=trace_scope)
    await bridge.consume_tools(call_id=request.call_id)
    return SimpleNamespace(calls=bridge.prefix, tools=bridge.tools, inputs=bridge.saved_inputs), (bridge._trace.read_trace(),)


async def test_tool_count_cannot_drop_an_original_traced_dispatch() -> None:
    attempt, traces = await run_tool_and_read_trace()
    _check_tools(attempt, traces)
    attempt.tools = ()
    with pytest.raises(ValueError, match="exact original execution inventory"):
        _check_tools(attempt, traces)


async def test_changed_tool_result_fails_with_original_trace_bytes() -> None:
    attempt, traces = await run_tool_and_read_trace()
    original = attempt.tools[0]
    attempt.tools = (replace(original, result=original.result.model_copy(update={"resource_id": "different"})),)
    with pytest.raises(ValueError, match="output bytes differ"):
        _check_tools(attempt, traces)


async def test_successful_tool_cannot_claim_its_handler_was_not_invoked() -> None:
    attempt, traces = await run_tool_and_read_trace()
    attempt.tools = (replace(attempt.tools[0], handler_invoked=False),)
    with pytest.raises(ValueError, match="original invocation"):
        _check_tools(attempt, traces)


async def test_tool_cannot_be_detached_from_its_original_requesting_call() -> None:
    attempt, traces = await run_tool_and_read_trace()
    attempt.calls = ()
    with pytest.raises(ValueError, match="requesting inference result"):
        _check_tools(attempt, traces)
