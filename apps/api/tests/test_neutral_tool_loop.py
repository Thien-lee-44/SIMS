"""Actual shared-loop invocation and neutral tail; source fixtures are not campaigns."""

import json
from itertools import count

import pytest
from semantic_payload_fixtures import payload_from_fixture
from test_common_output3 import Recorder, raw_setup
from test_inference_port import fixed_clock, fixed_monotonic
from test_neutral_verifier import installed
from tool_execution_fixtures import resources
from trace_fixtures import trace_doc

from incident_platform.experiments.neutral_tool_loop import NeutralToolLoop
from incident_platform.experiments.owned_common_calls import OwnedCommonCalls
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.experiments.tool_loop import ToolTurn
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import RunContext
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.neutral_verifier import verifier_identity
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tracing.model import TraceRecordV6
from incident_platform.tracing.session import TraceSession


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("uncertain_phase", [None, 3, 4])
async def test_existing_loop_has_one_original_neutral_tail_without_recounting_entry(raw, uncertain_phase):
    verifier, context, runtime, checked, _request, response, sources, state = installed(raw)
    source_profile = SourceToolProfile(sop=(), digital_twin=())
    resource = resources().model_copy(update={"tools": (), "source_profile": source_profile,
        "inference_limits": verifier.limits})
    template = trace_doc(sealed=False)
    template.update(schema_version="6.0.0", run_id=context.run_id, incident_id=context.incident_id,
                    trace_id=runtime.trace_id)
    template["config"].update(schema_version="6.0.0", config_hash={
        "status": "computed", "value": "a" * 64, "hash_algorithm": "sha-256",
        "canonicalization_id": "plan04-jcs-rfc8785-v1", "projection_id": "experiment-config-r6"})
    template["limits"] = resource.trace_limits.model_dump(mode="json")
    ids, ticks, moments = count(), fixed_monotonic(), fixed_clock()
    trace = TraceSession(TraceRecordV6.model_validate(template), new_id=lambda: f"event-{next(ids)}",
        clock=lambda: next(moments), monotonic=lambda: next(ticks))
    adapter = FakeInferenceAdapter([FakeReply(completion_text=json.dumps(payload_from_fixture(checked.output.model_dump(mode="json")))),
                                   FakeReply(completion_text=response.model_dump_json())])
    retained = []

    async def publish(prefix):
        retained.append(prefix)
        if len(retained) == uncertain_phase:
            raise RuntimeError("checkpoint acknowledgement unknown")

    class UnusedAssessor:
        async def assess(self, claims):
            raise AssertionError("legacy assessor must not be executed")

    class Permissions:
        def authorize(self, *args):
            return False

    class Application:
        async def prepare(self, counts):
            ctx = context.model_copy(update={"counts": counts})
            env, *_ = raw_setup()
            reasoning = {"normalized_records": [json.loads(value) for value in env.evidence.records]} if raw else {
                "current_state": state}
            return ToolTurn(reasoning, ctx, ToolRegistry(()), Permissions(),
                CommonAcceptanceBinding(ctx.bundle, verifier_identity(verifier), UnusedAssessor(), sources),
                state, source_profile)

        async def consume(self, result):
            raise AssertionError("no tool requested in this verifier-only mechanics fixture")

    owner = OwnedCommonCalls(adapter=adapter, limits=verifier.limits, max_calls=resource.max_calls,
        trace=trace, publish=publish, clock=lambda: next(moments), monotonic=lambda: next(ticks))
    loop = NeutralToolLoop(configuration="B1" if raw else "B2", context=RunContext(
        run_id=context.run_id, trace_id=runtime.trace_id, incident_id=context.incident_id,
        state_version=None if raw else context.basis.state.state_version, role=None),
        resources=resource, model=verifier.model, settings=verifier.settings,
        acceptance_policy=context.bundle, timeout_ms=verifier.timeout_ms, adapter=adapter,
        application=Application(), trace=trace, recorder=Recorder(), new_id=lambda: f"call-{next(ids)}",
        clock=lambda: next(moments), monotonic=lambda: next(ticks), owned_calls=owner, verifier=verifier)
    if uncertain_phase is not None:
        with pytest.raises(ValueError, match="unresolved"):
            await loop.run()
        assert loop.acceptance_record is None
        assert len(adapter.received) == (1 if uncertain_phase == 3 else 2)
        assert len(owner.prefix) == 2
        assert (owner.prefix[-1].result is not None) == (uncertain_phase == 4)
        with pytest.raises(ValueError, match="unresolved"):
            owner.require_settled()
        return
    result = await loop.run()
    assert result.acceptance.outcome == "human_handoff"
    assert len(adapter.received) == 2 and len(retained) == 4
    assert len(loop.results) == 1 and loop.verifier_result.adapter_invoked
    assert loop.acceptance_record.context.counts.agent_call_count == 1
    assert all(value.request.context.state_version is None for value in owner.prefix) if raw else True
    assert all(value.result is not None for value in owner.prefix)
