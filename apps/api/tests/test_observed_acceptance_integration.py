"""Original owned call tail with synthetic independently checked SOP2 source fixtures."""

import pytest
from test_action_trace_runtime import new_session
from test_inference_port import LIMITS, fixed_clock, fixed_monotonic, make_request
from test_observed_output import Recorder, setup
from trace_fixtures import trace_doc

from incident_platform.experiments.observed_acceptance_integration import OwnedObservedAcceptance
from incident_platform.experiments.observed_call_integration import ObservedCallResources, OwnedObservedCalls
from incident_platform.experiments.owned_common_calls import OwnedCommonCalls
from incident_platform.experiments.source_tool_profile import SourceToolProfileV2
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import RunContext
from incident_platform.output.observed_model import parse_observed_output
from incident_platform.output.observed_verifier import (
    VERIFIER_VERSION, ObservedVerifierProfile, ObservedVerifierResponse, observed_verifier_identity,
)
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import AgentActor, AvailableInput, InputRef, RawEvidenceBasis, ToolPolicy


def installed(*, missing_source_finding=False):
    candidate, context, source, _ = setup()
    if missing_source_finding:
        candidate["source_findings"] = candidate["source_findings"][:-1]
    parsed = parse_observed_output(candidate)
    request = make_request(seed=None)
    runtime = RunContext(run_id=context.run_id, incident_id=context.incident_id,
                         trace_id="observed-trace", state_version=None, role=None)
    request = request.model_copy(update={"context": runtime})
    limit = LIMITS.model_copy(update={"max_input_chars": 500000})
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile", schema_version="1.0.0",
        implementation=VERIFIER_VERSION, transport_version="shared-observed-projections-r1",
        model=request.model, settings=request.settings, limits=limit, timeout_ms=request.timeout_ms,
    )
    policy = context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
        "policy": context.bundle.policy.model_copy(update={"max_agent_calls": 2}),
    })
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", schema_version="1.0.0", basis=context.basis,
        judgments=({"claim_id": "needs", "status": "uncertain", "reason": "Synthetic uncertainty.",
                    "evidence_refs": (), "sop_refs": (), "digital_twin_refs": ()},),
    )
    adapter = FakeInferenceAdapter([FakeReply(completion_text=parsed.model_dump_json()),
                                    FakeReply(completion_text=response.model_dump_json())])
    source.context = runtime
    source.basis = context.basis
    source.evidence_sources = context.evidence_sources
    source.evaluations = context.sop_evaluations
    source.context_references = context.dt_contexts
    source.delivered_receipt_ids = context.source_receipt_ids
    source.source_profile = SourceToolProfileV2(sop=(), digital_twin=())
    source.registry = ToolRegistry(())
    document = trace_doc(sealed=False)
    document.update(run_id=runtime.run_id, incident_id=runtime.incident_id, trace_id=runtime.trace_id)
    trace = new_session(document)
    saved = []

    async def publish(prefix):
        saved.append(prefix)

    async def source_publisher():
        pytest.fail("acceptance must not create source observations")

    times, ticks = fixed_clock(), fixed_monotonic()
    calls = OwnedCommonCalls(adapter=adapter, limits=limit, max_calls=2, trace=trace,
                             publish=publish, clock=lambda: next(times), monotonic=lambda: next(ticks))
    bridge = OwnedObservedCalls(
        calls=calls, sources=source, trace=trace, publish_sources=source_publisher,
        resources=ObservedCallResources(
            model=request.model, settings=request.settings, limits=limit, timeout_ms=request.timeout_ms,
            max_calls=2, source_profile=source.source_profile, tools=(),
            tool_limits=ToolLimits(max_input_chars=1000, max_output_bytes=10000,
                                   max_timeout_ms=1000, max_attempts=1),
            tool_policy=ToolPolicy(allowlist_id="synthetic", allowlist_version="r1",
                                   permission_policy_id="synthetic", permission_policy_version="r1"),
            tool_timeout_ms=1000,
        ),
    )
    reference = AvailableInput(status="available", reference=InputRef(input_id=request.call_id,
                                                                       representation="inference_request"))
    scope = InferenceTraceScope(actor=AgentActor(kind="agent", agent_id="synthetic-planning", role=None),
                                basis=RawEvidenceBasis(kind="raw_evidence", state_version=None, input=reference),
                                request_input=reference, parent_action_id=None, retry_of_action_id=None)
    return bridge, source, policy, profile, adapter, request, scope, saved


async def test_original_planning_and_one_fresh_verifier_stay_owned():
    bridge, source, policy, profile, adapter, request, scope, saved = installed()
    await bridge.invoke(request, scope=scope)
    tail = OwnedObservedAcceptance(calls=bridge, sources=source, policy=policy, verifier=profile)
    recorder = Recorder()
    result = await tail.accept(planning_call_id=request.call_id, verifier_call_id="verification-1",
                               replan_count=0, recorder=recorder)
    assert result.outcome == "human_handoff" and result.output is None
    assert len(adapter.received) == 2
    assert len(saved) == 4 and saved[2][-1].result is None
    assert tail.observation.verifier_call_id == "verification-1"
    assert recorder.results == [result] and bridge.settled
    with pytest.raises(ValueError, match="cannot be repeated"):
        await tail.accept(planning_call_id=request.call_id, verifier_call_id="verification-2",
                           replan_count=0, recorder=recorder)
    assert len(adapter.received) == 2


async def test_imported_call_identity_cannot_create_acceptance():
    bridge, source, policy, profile, adapter, *_ = installed()
    tail = OwnedObservedAcceptance(calls=bridge, sources=source, policy=policy, verifier=profile)
    with pytest.raises(ValueError, match="unavailable"):
        await tail.accept(planning_call_id="imported", verifier_call_id="verification-1",
                           replan_count=0, recorder=Recorder())
    assert adapter.received == []


def test_changed_verifier_settings_reject_before_dispatch():
    bridge, source, policy, profile, adapter, *_ = installed()
    changed = profile.model_copy(update={"settings": profile.settings.model_copy(update={"temperature": 0.4})})
    changed_policy = policy.model_copy(update={"assessor": observed_verifier_identity(changed)})
    with pytest.raises(ValueError, match="reasoning resources"):
        OwnedObservedAcceptance(calls=bridge, sources=source, policy=changed_policy, verifier=changed)
    assert adapter.received == []


async def test_deterministically_rejected_candidate_never_calls_verifier():
    bridge, source, policy, profile, adapter, request, scope, saved = installed(missing_source_finding=True)
    await bridge.invoke(request, scope=scope)
    tail = OwnedObservedAcceptance(calls=bridge, sources=source, policy=policy, verifier=profile)
    result = await tail.accept(planning_call_id=request.call_id, verifier_call_id="unused-verifier",
                               replan_count=0, recorder=Recorder())
    assert result.outcome == "rejected"
    assert result.violations[0].code == "SOURCE_FINDING_SCOPE_MISMATCH"
    assert tail.observation.verifier_call_id is None
    assert len(adapter.received) == 1 and len(saved) == 2
