"""Check a plan and its verifier against the saved SOP sources."""

import json

import pytest
from test_action_trace_runtime import new_session
from test_inference_port import LIMITS, fixed_clock, fixed_monotonic, make_request
from test_run_output_source_checks import Recorder, setup
from trace_test_data import trace_doc

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.contracts.reply_check_codes import SOURCE_FINDING_SCOPE_MISMATCH
from incident_platform.experiments.runs.call_history import ModelCallRunner
from incident_platform.experiments.runs.check_attempt_output import CaseOutputCheck
from incident_platform.experiments.runs.model_calls import CaseModelCalls, ObservedCallResources
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import AdapterResponse, InferenceRequest, RunContext
from incident_platform.output.check_source_claims import (
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    observed_verifier_identity,
)
from incident_platform.output.output_with_source_findings import parse_observed_output
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_settings import SourceToolSettings
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import (
    RAW_EVIDENCE_TRACE_BASIS,
    AgentActor,
    AvailableInput,
    InputRef,
    RawEvidenceBasis,
    ToolPolicy,
)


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
        schema_id="observed_verifier_profile",
        implementation=VERIFIER_VERSION, model=request.model, settings=request.settings, limits=limit, timeout_ms=request.timeout_ms,
    )
    policy = context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
        "policy": context.bundle.policy.model_copy(update={"max_agent_calls": 2}),
    })
    class UncertainVerifier(FakeInferenceAdapter):
        async def generate(self, request: InferenceRequest) -> AdapterResponse:
            if request.context.role == ROLE_VERIFICATION:
                inputs = json.loads(request.messages[-1].content)
                claims = json.loads(inputs["claim_material_json"])
                response = ObservedVerifierResponse(
                    schema_id="observed_verifier_response", basis=context.basis,
                    claim_checks=tuple({
                        "claim_id": claim["claim_id"], "status": CLAIM_UNCERTAIN,
                        "reason": "Review the claim.", "evidence_refs": (), "sop_refs": (),
                        "digital_twin_refs": (),
                    } for claim in claims),
                )
                self._replies.append(FakeReply(completion_text=response.model_dump_json()))
            return await super().generate(request)

    adapter = UncertainVerifier([FakeReply(completion_text=parsed.model_dump_json())])
    source.context = runtime
    source.basis = context.basis
    source.evidence_sources = context.evidence_sources
    source.evaluations = context.sop_evaluations
    source.context_references = context.dt_contexts
    source.delivered_receipt_ids = context.source_receipt_ids
    source.source_profile = SourceToolSettings(sop=(), digital_twin=())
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
    calls = ModelCallRunner(adapter=adapter, limits=limit, max_calls=2, trace=trace,
                             publish=publish, clock=lambda: next(times), monotonic=lambda: next(ticks))
    bridge = CaseModelCalls(
        calls=calls, sources=source, trace=trace, publish_sources=source_publisher,
        resources=ObservedCallResources(
            model=request.model, settings=request.settings, limits=limit, timeout_ms=request.timeout_ms,
            max_calls=2, source_profile=source.source_profile, tools=(),
            tool_limits=ToolLimits(max_input_chars=1000, max_output_bytes=10000,
                                   max_timeout_ms=1000, max_attempts=1),
            tool_policy=ToolPolicy(allowlist_id="synthetic", allowlist_version="listed_tools",
                                   permission_policy_id="synthetic", permission_policy_version="check_tool_access"),
            tool_timeout_ms=1000,
        ),
    )
    reference = AvailableInput(status="available", reference=InputRef(input_id=request.call_id,
                                                                       representation="inference_request"))
    scope = InferenceTraceScope(actor=AgentActor(kind="agent", agent_id="synthetic-planning", role=None),
                                basis=RawEvidenceBasis(kind=RAW_EVIDENCE_TRACE_BASIS, state_version=None, input=reference),
                                request_input=reference, parent_action_id=None, retry_of_action_id=None)
    return bridge, source, policy, profile, adapter, request, scope, saved


async def test_plan_and_verifier_calls_keep_their_saved_records():
    bridge, source, policy, profile, adapter, request, scope, saved = installed()
    await bridge.invoke(request, scope=scope)
    tail = CaseOutputCheck(calls=bridge, sources=source, policy=policy, verifier=profile)
    recorder = Recorder()
    result = await tail.accept(planning_call_id=request.call_id, verifier_call_id="verification-1",
                               replan_count=0, recorder=recorder)
    assert result.outcome == HUMAN_HANDOFF and result.output is None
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
    tail = CaseOutputCheck(calls=bridge, sources=source, policy=policy, verifier=profile)
    with pytest.raises(ValueError, match="unavailable"):
        await tail.accept(planning_call_id="imported", verifier_call_id="verification-1",
                           replan_count=0, recorder=Recorder())
    assert adapter.received == []


def test_changed_verifier_settings_reject_before_dispatch():
    bridge, source, policy, profile, adapter, *_ = installed()
    changed = profile.model_copy(update={"settings": profile.settings.model_copy(update={"temperature": 0.4})})
    changed_policy = policy.model_copy(update={"assessor": observed_verifier_identity(changed)})
    with pytest.raises(ValueError, match="reasoning resources"):
        CaseOutputCheck(calls=bridge, sources=source, policy=changed_policy, verifier=changed)
    assert adapter.received == []


async def test_reply_that_fails_output_rules_skips_verifier():
    bridge, source, policy, profile, adapter, request, scope, saved = installed(missing_source_finding=True)
    await bridge.invoke(request, scope=scope)
    tail = CaseOutputCheck(calls=bridge, sources=source, policy=policy, verifier=profile)
    result = await tail.accept(planning_call_id=request.call_id, verifier_call_id="unused-verifier",
                               replan_count=0, recorder=Recorder())
    assert result.outcome == "rejected"
    assert result.violations[0].code == SOURCE_FINDING_SCOPE_MISMATCH
    assert tail.observation.verifier_call_id is None
    assert len(adapter.received) == 1 and len(saved) == 2
