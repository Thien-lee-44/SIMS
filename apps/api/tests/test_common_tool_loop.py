"""Actual fake-provider/tool/source/acceptance composition; not a quality campaign."""

import json
from itertools import count

import pytest
from pydantic import BaseModel
from semantic_payload_fixtures import payload_from_fixture
from state_fixtures import initial_state
from test_common_output3 import Recorder, raw_setup
from test_inference_port import LIMITS, fixed_clock, fixed_monotonic, make_request
from trace_fixtures import trace_doc

from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.experiments.tool_loop import CommonToolLoop, ToolTurn
from incident_platform.experiments.tool_resources import SingleAgentResources
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import RunContext, ToolDeclaration, ToolRequest
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.full_validator import ExecutionCounts
from incident_platform.sop.raw_sources import RawSopEvaluation, RawSourceSelection
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition, ToolExecution, ToolLimits
from incident_platform.tracing.model import ToolContract, ToolPolicy, TraceRecordV5
from incident_platform.tracing.session import TraceSession


@pytest.mark.parametrize("fault", [None, "counts", "policy", "duplicate_call", "foreign_run", "hidden_state"])
async def test_raw_source_tool_then_common_acceptance_retains_actual_calls_and_inputs(fault) -> None:
    env, output, ctx, binding, assessor = raw_setup()
    assessor.status = "uncertain"
    declaration = ToolDeclaration(name="source.sop.evaluate", version="1.0.0")
    selected = env.selection
    calls = []

    async def evaluate(context: RunContext, arguments: BaseModel) -> RawSopEvaluation:
        assert context.state_version is None
        assert arguments == selected
        calls.append(context)
        return env.service.evaluate("raw-evaluation", selected)

    definition = ToolDefinition(
        declaration, ToolContract(schema_id="raw_source_selection", schema_version="1.0.0"),
        ToolContract(schema_id="raw_sop_evaluation", schema_version="1.0.0"),
        RawSourceSelection, RawSopEvaluation, evaluate,
    )
    registry = ToolRegistry((definition,))

    class Permissions:
        def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool:
            return tool == declaration and arguments == selected

    class Application:
        async def prepare(self, counts: ExecutionCounts) -> ToolTurn:
            document = ctx.model_dump(mode="json")
            document["counts"] = counts.model_dump(mode="json")
            if fault == "counts":
                document["counts"]["agent_call_count"] += 1
            elif fault == "policy":
                document["bundle"]["assessor_timeout_ms"] += 1
            return ToolTurn(
                {"normalized_records": [json.loads(raw) for raw in env.evidence.records]},
                CommonOutputContext.model_validate(document), registry, Permissions(), binding, initial_state() if fault == "hidden_state" else None, SourceToolProfile(sop=(), digital_twin=()),
            )

        async def consume(self, execution: ToolExecution) -> None:
            assert isinstance(execution.result, RawSopEvaluation)
            env.sources.evaluations[execution.result.evaluation_id] = execution.result.model_dump_json().encode()

    template = trace_doc(sealed=False)
    template.update(schema_version="5.0.0", run_id=ctx.run_id, incident_id=ctx.incident_id)
    template["config"].update(schema_version="5.0.0", config_hash={
        "status": "computed", "value": "a" * 64, "hash_algorithm": "sha-256",
        "canonicalization_id": "plan04-jcs-rfc8785-v1", "projection_id": "experiment-config-r5",
    })
    trace_record = TraceRecordV5.model_validate(template)
    ticks, moments, identifiers = fixed_monotonic(), fixed_clock(), count()
    trace = TraceSession(trace_record, new_id=lambda: f"event-{next(identifiers)}",
                         clock=lambda: next(moments), monotonic=lambda: next(ticks))
    request = make_request()
    resources = SingleAgentResources(
        source_transition_policy="owned-source-count-refresh-r1",
        source_profile=SourceToolProfile(sop=(), digital_twin=()),
        response_contract="incident-semantic-payload-r1", response_adapter="semantic-payload-output3-r1",
        prompt=request.prompt, instructions="Use the available sources; disclose uncertainty.",
        tools=(FrozenTool(declaration=declaration, input_contract=definition.input_contract,
                          output_contract=definition.output_contract, effects="read-only"),),
        inference_limits=LIMITS, max_calls=3, max_tools_per_call=1,
        tool_limits=ToolLimits(max_input_chars=100000, max_output_bytes=100000,
                               max_timeout_ms=1000, max_attempts=2),
        tool_policy=ToolPolicy(allowlist_id="source-read", allowlist_version="r1",
                               permission_policy_id="source-read", permission_policy_version="r1"),
        tool_timeout_ms=1000, trace_limits=trace_record.limits,
    )
    adapter = FakeInferenceAdapter([
        FakeReply(tool_requests=(ToolRequest(name=declaration.name, version=declaration.version,
                                            arguments_json=selected.model_dump_json()),)),
        FakeReply(completion_text=json.dumps(payload_from_fixture(output))),
    ])
    recorder = Recorder()
    loop = CommonToolLoop(
        configuration="B1", context=RunContext(run_id="other-run" if fault == "foreign_run" else ctx.run_id, incident_id=ctx.incident_id,
            trace_id=trace_record.trace_id, state_version=None, role=None),
        resources=resources, model=request.model, settings=request.settings,
        acceptance_policy=ctx.bundle, timeout_ms=1000, adapter=adapter,
        application=Application(), trace=trace, recorder=recorder,
        new_id=lambda: "repeated-call" if fault == "duplicate_call" else f"call-{next(identifiers)}", clock=lambda: next(moments),
        monotonic=lambda: next(ticks),
    )
    if fault is not None:
        expected = {"counts": "actual execution counts", "policy": "frozen policy", "duplicate_call": "duplicate call identity", "foreign_run": "another run or incident", "hidden_state": "no State"}[fault]
        with pytest.raises(ValueError, match=expected):
            await loop.run()
        assert len(adapter.received) == (1 if fault == "duplicate_call" else 0)
        assert assessor.calls == 0
        return
    result = await loop.run()
    assert result.status == "completed"
    assert result.acceptance is not None and not result.acceptance.is_accepted
    assert result.acceptance.outcome == "human_handoff"
    assert len(adapter.received) == len(loop.results) == 2
    assert len(calls) == len(loop.tools) == 1
    assert all(request.context.state_version is None for request in loop.requests)
    assert len(loop.retained_inputs) == 4
    assert "within_run_tool_transcript" in adapter.received[1].messages[1].content
    assert assessor.calls == 1

    with pytest.raises(ValueError, match="one-use"):
        await loop.run()
    assert len(adapter.received) == 2
