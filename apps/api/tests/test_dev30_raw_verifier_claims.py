"""Real raw-bound DEV30 SOP, DT and evidence claim material with offline verification."""

import json
from types import MappingProxyType

import pytest
import rfc8785
from evidence_fixtures import FIXTURE_ORIGIN, evidence_v2_document
from pydantic import ValidationError
from test_dev30_source_binding import CASE, ROOT, raw_input
from test_inference_port import LIMITS, make_port, make_request
from test_observed_output import setup

from incident_platform.contracts.raw_evidence import bind_raw_evidence
from incident_platform.digital_twin.raw_context import raw_context_reference
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.evidence.model import EvidenceRecordV2
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext
from incident_platform.output.common_model import BoundRawBasis, CommonDtCitation
from incident_platform.output.observed_acceptance import _claim_material
from incident_platform.output.observed_model import (
    ObservedSopCitation,
    ObservedUnresolvedFinding,
    parse_observed_output,
)
from incident_platform.output.observed_validator import ObservedVerificationClaim
from incident_platform.output.observed_verifier import (
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    OwnedObservedAssessor,
    _copy_observed_claims,
    observed_verifier_identity,
)
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.sop.development_owners import ReplayEvidenceOwner
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import load_sop_definition_v2
from incident_platform.sop.location_io import evaluation_reference_v2
from incident_platform.sop.location_models import RawContextClaimV2


async def test_raw_verifier_dispatches_with_omitted_v2_quality_and_real_dt_sop() -> None:
    candidate_document, context, _, _ = setup(raw=True)
    _, empty_scope = raw_input()
    key = empty_scope.selection
    loaded = load_scenario_run(ROOT / "scenarios", "fire-corridor-smoke-01", "r1", "clean")
    submissions = build_submissions(loaded, ReplayConfig(FIXTURE_ORIGIN, "unpaced"), key.run_id)
    documents = tuple(evidence_v2_document(submission) for submission in submissions)
    document = next(value for value in documents if "quality" not in value)
    evidence = parse_evidence(document)
    assert isinstance(evidence, EvidenceRecordV2)
    assert evidence.quality is None and "quality" not in evidence.model_fields_set
    owner = ReplayEvidenceOwner(key, (rfc8785.dumps(dump_evidence(evidence)),))
    raw_scope = bind_raw_evidence(key, owner)
    basis = BoundRawBasis(kind="raw_evidence", scope=raw_scope)

    binding = bind_dev30_sources(ROOT, CASE, "on")
    prepared = binding.prepare_raw(evidence=owner, scope=raw_scope, new_context_id=lambda: "raw-verifier-dt")
    assert prepared.contexts is not None
    dt = prepared.contexts.retrieve(prepared.queries[0])
    assert dt.result.entities and isinstance(dt.result.entities[0].attributes, MappingProxyType)
    dt_reference = prepared.sources.retain_raw(dt)
    assert dt_reference == raw_context_reference(dt)
    selection = prepared.selection.model_copy(update={
        "contexts": (RawContextClaimV2(context=dt_reference, query=prepared.queries[0].query),),
    })
    evaluation = prepared.service.evaluate("raw-verifier-sop", selection)
    sop_ref = evaluation_reference_v2(evaluation)
    evidence_ref = EvidenceSourceRef(schema_id=evidence.schema_id, schema_version=evidence.schema_version,
                                     run_id=key.run_id, evidence_id=evidence.evidence_id)
    original = candidate_document["assessment"]["claims"][0]
    original["evidence_refs"] = (evidence_ref,)
    original["digital_twin_refs"] = (CommonDtCitation(
        context=dt_reference, entity_ids=(dt.result.entities[0].entity_id,), relation_ids=(),
    ),)
    original["sop_refs"] = (ObservedSopCitation.model_validate({
        "evaluation": sop_ref, "step_ref": original["sop_refs"][0]["step_ref"],
    }),)
    candidate_document["basis"] = basis
    candidate_document["source_findings"] = tuple(
        ObservedUnresolvedFinding(evaluation=sop_ref, step_id=step.step_id, finding=finding)
        for step in evaluation.steps for finding in step.requirements
        if finding.requirement_id in step.mandatory_unknown or finding.status == "conflicted"
    )
    candidate = parse_observed_output(candidate_document)

    request_sample = make_request(seed=None)
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile", schema_version="1.0.0", implementation=VERIFIER_VERSION,
        transport_version="shared-observed-projections-r1", model=request_sample.model,
        settings=request_sample.settings, limits=LIMITS.model_copy(update={"max_input_chars": 500000}),
        timeout_ms=5000,
    )
    context = context.model_copy(update={
        "basis": basis, "evidence_sources": (evidence_ref,), "sop_evaluations": (sop_ref,),
        "dt_contexts": (dt_reference,),
        "bundle": context.bundle.model_copy(update={"assessor": observed_verifier_identity(profile)}),
    })
    claim = candidate.assessment.claims[0]
    material = (ObservedVerificationClaim(
        claim.claim_id, claim.statement, claim, (evidence,), (load_sop_definition_v2(binding.sop_bytes),), (dt,),
    ),)
    canonical = _claim_material(material)
    runtime = RunContext(run_id=key.run_id, incident_id=key.incident_id,
                         trace_id="raw-verification-trace", state_version=None, role="verification")
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", schema_version="1.0.0", basis=basis, judgments=({
            "claim_id": claim.claim_id, "status": "uncertain", "reason": "Offline fixture.",
            "evidence_refs": (), "sop_refs": (), "digital_twin_refs": (),
        },),
    )
    adapter = FakeInferenceAdapter([FakeReply(completion_text=response.model_dump_json())])
    port = make_port(adapter, limits=profile.limits)

    async def invoke(request: InferenceRequest) -> InferenceResult:
        value = json.loads(request.messages[1].content)
        assert value["claim_material_json"].encode() == canonical
        return await port.invoke(request)

    assessor = OwnedObservedAssessor(
        profile=profile, call_id="raw-verification-call", run_context=runtime, candidate=candidate,
        context=context, invoke_owned_verifier=invoke,
    )
    assert await assessor.assess(material) == response.judgments
    assert len(adapter.received) == 1 and _claim_material(material) == canonical
    explicit_null = evidence.model_copy(update={"quality": None})
    with pytest.raises(ValidationError) as rejected:
        _copy_observed_claims((ObservedVerificationClaim(
            claim.claim_id, claim.statement, claim, (explicit_null,), material[0].sops, material[0].contexts,
        ),))
    assert any(
        violation["code"] == "NULL_NOT_ALLOWED"
        for error in rejected.value.errors()
        for violation in error.get("ctx", {}).get("violations", ())
    )
