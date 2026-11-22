"""Exercise original observed State verifier with a real DT-bearing claim and fake inference."""

import json
from dataclasses import replace
from types import MappingProxyType

from test_dev30_source_binding import CASE, ROOT
from test_inference_port import LIMITS, make_port, make_request
from test_observed_output import setup

from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.observed_acceptance import _claim_material
from incident_platform.output.observed_validator import validate_observed_output
from incident_platform.output.observed_verifier import (
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    OwnedObservedAssessor,
    observed_verifier_identity,
)
from incident_platform.state.canonical import canonical_incident_state_bytes


async def test_observed_state_verifier_dispatches_once_with_read_only_dt_claim() -> None:
    candidate, context, owner, state = setup(raw=False)
    assert state is not None and isinstance(context.basis, StateOutputBasis)
    prepared = bind_dev30_sources(ROOT, CASE, "on").prepare_state(
        state=context.basis.state, state_bytes=canonical_incident_state_bytes(state),
        evidence={}, new_context_id=lambda: "observed-dt-verification-context",
    )
    assert prepared.contexts is not None
    dt = prepared.contexts.retrieve(prepared.queries[0])
    assert dt.entities and isinstance(dt.entities[0].attributes, MappingProxyType)

    request_sample = make_request(seed=None)
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile", schema_version="1.0.0",
        implementation=VERIFIER_VERSION, transport_version="shared-observed-projections-r1",
        model=request_sample.model, settings=request_sample.settings,
        limits=LIMITS.model_copy(update={"max_input_chars": 500000}), timeout_ms=5000,
    )
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    checked = await validate_observed_output(candidate, context, sources=owner)
    assert checked.output is not None and checked.claims
    # The assessor receives the application's independently resolved contexts;
    # this checked-in fixture adds the real State-bound DT artifact to one claim.
    material = (replace(checked.claims[0], contexts=(dt,)), *checked.claims[1:])
    exact_before = _claim_material(material)
    runtime = RunContext(run_id=context.run_id, incident_id=context.incident_id,
                         trace_id="verification-trace", state_version=state.state_version, role="verification")
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", schema_version="1.0.0", basis=context.basis,
        judgments=tuple({
            "claim_id": claim.claim_id, "status": "uncertain", "reason": "Offline fixture.",
            "evidence_refs": (), "sop_refs": (), "digital_twin_refs": (),
        } for claim in material),
    )
    adapter = FakeInferenceAdapter([FakeReply(completion_text=response.model_dump_json())])
    port = make_port(adapter, limits=profile.limits)

    async def invoke(request: InferenceRequest) -> InferenceResult:
        body = json.loads(request.messages[1].content)
        assert body["claim_material_json"].encode() == exact_before
        return await port.invoke(request)

    assessor = OwnedObservedAssessor(
        profile=profile, call_id="dt-claim-verification-call", run_context=runtime,
        candidate=checked.output, context=context, invoke_owned_verifier=invoke,
    )
    assert await assessor.assess(material) == response.judgments
    assert len(adapter.received) == 1
    assert _claim_material(material) == exact_before
