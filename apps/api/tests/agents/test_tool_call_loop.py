"""Check that the agent uses tool results before checking its reply."""

import json
from itertools import count

import pytest
from incident_state_test_data import initial_state
from model_reply_test_data import make_model_reply
from pydantic import BaseModel, ValidationError
from test_inference_port import LIMITS, fixed_clock, fixed_monotonic, make_request
from test_shared_output_acceptance import Recorder, raw_setup
from trace_test_data import trace_doc

from incident_platform.agents.role_settings import SavedToolDefinition
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785
from incident_platform.contracts.baselines import B1
from incident_platform.contracts.experiment_hashes import TOOL_RUN_HASH_RULE
from incident_platform.contracts.incident_reply import (
    ADD_INCIDENT_DETAILS_TO_REPLY,
    HUMAN_HANDOFF,
    INCIDENT_ANSWER_FIELDS,
)
from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.experiments.inputs.tool_execution_settings import SingleAgentResources
from incident_platform.experiments.runs.tool_loop import TOOL_LOOP_COMPLETED, CommonToolLoop
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import (
    RunContext,
    SourceToolKind,
    ToolDeclaration,
    ToolRequest,
)
from incident_platform.output.policy import ExecutionCounts
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.sop.raw_evaluation import RawSopEvaluation, RawSourceSelection, SopCheckKind
from incident_platform.tools.application import ToolTurn
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition, ToolExecution, ToolLimits
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.model import (
    TOOL_RUN_TRACE_KIND,
    SourceToolTrace,
    ToolContract,
    ToolPolicy,
)
from incident_platform.tracing.session import TraceSession


@pytest.mark.parametrize("fault", [None, "counts", "policy", "duplicate_call", "foreign_run", "hidden_state"])
async def test_raw_source_tool_then_common_acceptance_keeps_actual_calls_and_inputs(fault) -> None:
    env, output, ctx, binding, assessor = raw_setup()
    assessor.status = "uncertain"
    declaration = ToolDeclaration(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT)
    selected = env.selection
    calls = []

    async def evaluate(context: RunContext, arguments: BaseModel) -> RawSopEvaluation:
        assert context.state_version is None
        assert arguments == selected
        calls.append(context)
        return env.service.evaluate("raw-evaluation", selected)

    definition = ToolDefinition(
        declaration, ToolContract(schema_id="raw_source_selection"),
        ToolContract(schema_id=SopCheckKind.EVIDENCE),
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
    template.update(schema_id=TOOL_RUN_TRACE_KIND, run_id=ctx.run_id, incident_id=ctx.incident_id)
    template["config"].update(config_hash={
        "status": "computed", "value": "a" * 64, "hash_algorithm": "sha-256",
        "json_format": JSON_FORMAT_RFC8785, "hash_fields": TOOL_RUN_HASH_RULE,
    })
    trace_record = SourceToolTrace.model_validate(template)
    ticks, moments, identifiers = fixed_monotonic(), fixed_clock(), count()
    trace = TraceSession(trace_record, new_id=lambda: f"event-{next(identifiers)}",
                         clock=lambda: next(moments), monotonic=lambda: next(ticks))
    request = make_request()
    resources = SingleAgentResources(
        source_transition_policy="refresh-source-check-counts",
        source_profile=SourceToolProfile(sop=(), digital_twin=()),
        response_contract=INCIDENT_ANSWER_FIELDS, response_adapter=ADD_INCIDENT_DETAILS_TO_REPLY,
        prompt=request.prompt, instructions="Use the available sources; disclose uncertainty.",
        tools=(SavedToolDefinition(declaration=declaration, input_contract=definition.input_contract,
                          output_contract=definition.output_contract, effects="read-only"),),
        inference_limits=LIMITS, max_calls=3, max_tools_per_call=1,
        tool_limits=ToolLimits(max_input_chars=100000, max_output_bytes=100000,
                               max_timeout_ms=1000, max_attempts=2),
        tool_policy=ToolPolicy(allowlist_id="source-read", allowlist_version="listed_tools",
                               permission_policy_id="source-read", permission_policy_version="check_tool_access"),
        tool_timeout_ms=1000, trace_limits=trace_record.limits,
    )
    adapter = FakeInferenceAdapter([
        FakeReply(tool_requests=(ToolRequest(name=declaration.name, source_kind=declaration.source_kind,
                                            arguments_json=selected.model_dump_json()),)),
        FakeReply(completion_text=json.dumps(make_model_reply(output))),
    ])
    recorder = Recorder()
    loop = CommonToolLoop(
        configuration=B1, context=RunContext(run_id="other-run" if fault == "foreign_run" else ctx.run_id, incident_id=ctx.incident_id,
            trace_id=trace_record.trace_id, state_version=None, role=None),
        resources=resources, model=request.model, settings=request.settings,
        acceptance_policy=ctx.bundle, timeout_ms=1000, adapter=adapter,
        application=Application(), trace=trace, recorder=recorder,
        new_id=lambda: "repeated-call" if fault == "duplicate_call" else f"call-{next(identifiers)}", clock=lambda: next(moments),
        monotonic=lambda: next(ticks),
    )
    if fault is not None:
        expected = {"counts": "actual execution counts", "policy": "differs from the saved policy", "duplicate_call": "duplicate call identity", "foreign_run": "another run or incident", "hidden_state": "Use the evidence reader alone"}[fault]
        with pytest.raises(ValueError, match=expected):
            await loop.run()
        assert len(adapter.received) == (1 if fault == "duplicate_call" else 0)
        assert assessor.calls == 0
        return
    result = await loop.run()
    assert result.status == TOOL_LOOP_COMPLETED
    assert loop.payload_adaptation is not None
    assert loop.payload_adaptation.reply_rule == ADD_INCIDENT_DETAILS_TO_REPLY
    previous = resources.model_dump(mode="json")
    previous["response_contract"] = "unknown-reply-fields"
    with pytest.raises(ValidationError, match="response_contract"):
        SingleAgentResources.model_validate(previous)
    previous = resources.model_dump(mode="json")
    previous["response_adapter"] = "unknown-reply-adapter"
    with pytest.raises(ValidationError, match="response_adapter"):
        SingleAgentResources.model_validate(previous)
    assert result.acceptance is not None and not result.acceptance.is_accepted
    assert result.acceptance.outcome == HUMAN_HANDOFF
    assert len(adapter.received) == len(loop.results) == 2
    assert len(calls) == len(loop.tools) == 1
    assert all(request.context.state_version is None for request in loop.requests)
    assert len(loop.saved_inputs) == 4
    assert "within_run_tool_transcript" in adapter.received[1].messages[1].content
    assert assessor.calls == 1

    with pytest.raises(ValueError, match="one-use"):
        await loop.run()
    assert len(adapter.received) == 2
