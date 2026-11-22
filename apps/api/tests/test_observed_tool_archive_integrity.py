"""Original executed fake tools versus trace/payload tampering, without inference service I/O."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_observed_call_integration import installed, tool_reply

from incident_platform.experiments.observed_native_archive import _check_tools


async def original_capture():
    bridge, _sources, _adapter, request, trace_scope, *_ = installed([tool_reply()])
    await bridge.invoke(request, scope=trace_scope)
    await bridge.consume_tools(call_id=request.call_id)
    # The checker consumes the common actual ToolOperation lifecycle; exact
    # trace8 registration and complete native archives are tested separately.
    return SimpleNamespace(calls=bridge.prefix, tools=bridge.tools, inputs=bridge.retained_inputs), (bridge._trace.snapshot(),)


async def test_tool_count_cannot_drop_an_original_traced_dispatch():
    attempt, traces = await original_capture()
    _check_tools(attempt, traces)
    attempt.tools = ()
    with pytest.raises(ValueError, match="exact original execution inventory"):
        _check_tools(attempt, traces)


async def test_tool_result_cannot_change_while_preserving_original_trace_bytes():
    attempt, traces = await original_capture()
    original = attempt.tools[0]
    attempt.tools = (replace(original, result=original.result.model_copy(update={"resource_id": "different"})),)
    with pytest.raises(ValueError, match="output bytes differ"):
        _check_tools(attempt, traces)


async def test_successful_tool_cannot_claim_its_handler_was_not_invoked():
    attempt, traces = await original_capture()
    attempt.tools = (replace(attempt.tools[0], handler_invoked=False),)
    with pytest.raises(ValueError, match="original invocation"):
        _check_tools(attempt, traces)


async def test_tool_cannot_be_detached_from_its_original_requesting_call():
    attempt, traces = await original_capture()
    attempt.calls = ()
    with pytest.raises(ValueError, match="requesting inference result"):
        _check_tools(attempt, traces)
