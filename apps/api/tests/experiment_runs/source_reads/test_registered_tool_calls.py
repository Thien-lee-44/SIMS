"""Check model calls and the verifier reply in the tool loop."""

import json
from itertools import count
from typing import Never

import pytest
from model_reply_test_data import make_model_reply
from test_inference_port import fixed_clock, fixed_monotonic
from test_provider_independent_verifier import installed
from test_shared_output_acceptance import Recorder, raw_setup
from tool_call_test_setup import resources
from trace_test_data import trace_doc

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.experiments.runs.call_history import ModelCallRunner
from incident_platform.experiments.runs.role_tool_loop import NeutralToolLoop
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import RunContext
from incident_platform.output.check_output_references import CommonVerificationClaim
from incident_platform.output.reference_acceptance import CommonAcceptanceBinding
from incident_platform.output.shared_verifier import verifier_identity
from incident_platform.tools.application import ToolTurn
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.source_settings import SourceToolProfile
from incident_platform.tracing.model import ModelBenchmarkTrace
from incident_platform.tracing.session import TraceSession


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("uncertain_phase", [None, 3, 4])
async def test_existing_loop_has_one_original_neutral_tail_without_recounting_entry(raw, uncertain_phase):
    verifier, context, runtime, checked, _request, response, sources, state = installed(raw)
    source_profile = SourceToolProfile(sop=(), digital_twin=())
    resource = resources().model_copy(update={"tools": (), "source_profile": source_profile,
        "inference_limits": verifier.limits})
    template = trace_doc(sealed=False)
    template.update(schema_id="model_test_trace", run_id=context.run_id, incident_id=context.incident_id,
                    trace_id=runtime.trace_id)
    template["config"].update(config_hash={
        "status": "computed", "value": "a" * 64, "hash_algorithm": "sha-256",
        "json_format": "rfc8785", "hash_fields": "benchmark-run-settings"})
    template["limits"] = resource.trace_limits.model_dump(mode="json")
    ids, ticks, moments = count(), fixed_monotonic(), fixed_clock()
    trace = TraceSession(ModelBenchmarkTrace.model_validate(template), new_id=lambda: f"event-{next(ids)}",
        clock=lambda: next(moments), monotonic=lambda: next(ticks))
    adapter = FakeInferenceAdapter([FakeReply(completion_text=json.dumps(make_model_reply(checked.output.model_dump(mode="json")))),
                                   FakeReply(completion_text=response.model_dump_json())])
    saved = []

    async def publish(prefix):
        saved.append(prefix)
        if len(saved) == uncertain_phase:
            raise RuntimeError("checkpoint acknowledgement unknown")

    class UnusedAssessor:
        async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> Never:
            raise AssertionError("the unused assessor was called")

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

    call_runner = ModelCallRunner(adapter=adapter, limits=verifier.limits, max_calls=resource.max_calls,
        trace=trace, publish=publish, clock=lambda: next(moments), monotonic=lambda: next(ticks))
    loop = NeutralToolLoop(configuration=B1 if raw else B2, context=RunContext(
        run_id=context.run_id, trace_id=runtime.trace_id, incident_id=context.incident_id,
        state_version=None if raw else context.basis.state.state_version, role=None),
        resources=resource, model=verifier.model, settings=verifier.settings,
        acceptance_policy=context.bundle, timeout_ms=verifier.timeout_ms, adapter=adapter,
        application=Application(), trace=trace, recorder=Recorder(), new_id=lambda: f"call-{next(ids)}",
        clock=lambda: next(moments), monotonic=lambda: next(ticks), call_runner=call_runner, verifier=verifier)
    if uncertain_phase is not None:
        with pytest.raises(ValueError, match="The model call outcome or the save step is still unconfirmed"):
            await loop.run()
        assert loop.acceptance_record is None
        assert len(adapter.received) == (1 if uncertain_phase == 3 else 2)
        assert len(call_runner.prefix) == 2
        assert (call_runner.prefix[-1].result is not None) == (uncertain_phase == 4)
        with pytest.raises(ValueError, match="The model call outcome or the save step is still unconfirmed"):
            call_runner.require_settled()
        return
    result = await loop.run()
    assert result.acceptance.outcome == HUMAN_HANDOFF
    assert len(adapter.received) == 2 and len(saved) == 4
    assert len(loop.results) == 1 and loop.verifier_result.adapter_invoked
    assert loop.acceptance_record.context.counts.agent_call_count == 1
    assert all(value.request.context.state_version is None for value in call_runner.prefix) if raw else True
    assert all(value.result is not None for value in call_runner.prefix)
