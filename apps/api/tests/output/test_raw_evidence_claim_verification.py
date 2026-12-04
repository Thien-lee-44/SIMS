"""Check how raw evidence, operating procedures and Digital Twin facts support claims."""

import json
from types import MappingProxyType

import pytest
import rfc8785
from pydantic import ValidationError
from scenario_evidence_test_data import CASE_START_TIME, evidence_document_with_source
from test_case_source_selection import CASE, ROOT, raw_input
from test_inference_port import LIMITS, make_port, make_request
from test_run_output_source_checks import setup

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.errors import NULL_NOT_ALLOWED
from incident_platform.contracts.raw_evidence import bind_raw_evidence
from incident_platform.digital_twin.raw_context import raw_context_reference
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_ON
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext
from incident_platform.output.check_source_claims import (
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    RunClaimVerifier,
    _copy_observed_claims,
    observed_verifier_identity,
)
from incident_platform.output.check_source_read_proofs import ObservedVerificationClaim
from incident_platform.output.output_with_source_findings import (
    ObservedSopCitation,
    ObservedUnresolvedFinding,
    parse_observed_output,
)
from incident_platform.output.reference_output import (
    RAW_EVIDENCE_SCOPE_BASIS,
    CommonDtCitation,
    RawEvidenceScopeBasis,
)
from incident_platform.output.source_output_checks import _claim_material
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import load_case_source_procedure
from incident_platform.sop.location_evaluation_io import case_evaluation_reference
from incident_platform.sop.location_models import RawCaseContextClaim
from incident_platform.sop.source_check_inputs import ScenarioEvidenceReader


async def test_raw_verifier_runs_with_source_reads_and_no_evidence_quality() -> None:
    candidate_document, context, _, _ = setup(raw=True)
    _, empty_scope = raw_input()
    key = empty_scope.selection
    loaded = load_scenario_run(ROOT / "scenarios", "smoke_in_corridor", REPORTS_WITH_COPIES, BASE_REPORTS)
    submissions = build_submissions(loaded, ReplayConfig(CASE_START_TIME, "unpaced"), key.run_id)
    documents = tuple(evidence_document_with_source(submission) for submission in submissions)
    document = next(value for value in documents if "quality" not in value)
    evidence = parse_evidence(document)
    assert isinstance(evidence, EvidenceWithSource)
    assert evidence.quality is None and "quality" not in evidence.model_fields_set
    evidence_reader = ScenarioEvidenceReader(key, (rfc8785.dumps(dump_evidence(evidence)),))
    raw_scope = bind_raw_evidence(key, evidence_reader)
    basis = RawEvidenceScopeBasis(kind=RAW_EVIDENCE_SCOPE_BASIS, scope=raw_scope)

    binding = load_case_sources(ROOT, CASE, DIGITAL_TWIN_ON)
    prepared = binding.prepare_raw(evidence=evidence_reader, scope=raw_scope, new_context_id=lambda: "raw-verifier-dt")
    assert prepared.contexts is not None
    dt = prepared.contexts.retrieve(prepared.queries[0])
    assert dt.result.entities and isinstance(dt.result.entities[0].attributes, MappingProxyType)
    dt_reference = prepared.sources.save_raw_context(dt)
    assert dt_reference == raw_context_reference(dt)
    selection = prepared.selection.model_copy(update={
        "contexts": (RawCaseContextClaim(context=dt_reference, query=prepared.queries[0].query),),
    })
    evaluation = prepared.service.evaluate("raw-verifier-sop", selection)
    sop_ref = case_evaluation_reference(evaluation)
    evidence_ref = EvidenceSourceRef(schema_id=evidence.schema_id,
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
        schema_id="observed_verifier_profile", implementation=VERIFIER_VERSION,
        model=request_sample.model,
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
        claim.claim_id, claim.statement, claim, (evidence,), (load_case_source_procedure(binding.sop_bytes),), (dt,),
    ),)
    expected_bytes = _claim_material(material)
    runtime = RunContext(run_id=key.run_id, incident_id=key.incident_id,
                         trace_id="raw-verification-trace", state_version=None, role=ROLE_VERIFICATION)
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", basis=basis, claim_checks=({
            "claim_id": claim.claim_id, "status": CLAIM_UNCERTAIN, "reason": "The sample reply gives no supporting evidence.",
            "evidence_refs": (), "sop_refs": (), "digital_twin_refs": (),
        },),
    )
    adapter = FakeInferenceAdapter([FakeReply(completion_text=response.model_dump_json())])
    port = make_port(adapter, limits=profile.limits)

    async def invoke(request: InferenceRequest) -> InferenceResult:
        value = json.loads(request.messages[1].content)
        assert value["claim_material_json"].encode() == expected_bytes
        return await port.invoke(request)

    assessor = RunClaimVerifier(
        profile=profile, call_id="raw-verification-call", run_context=runtime, candidate=candidate,
        context=context, call_installed_verifier=invoke,
    )
    assert await assessor.assess(material) == response.claim_checks
    assert len(adapter.received) == 1 and _claim_material(material) == expected_bytes
    explicit_null = evidence.model_copy(update={"quality": None})
    with pytest.raises(ValidationError) as rejected:
        _copy_observed_claims((ObservedVerificationClaim(
            claim.claim_id, claim.statement, claim, (explicit_null,), material[0].sops, material[0].contexts,
        ),))
    assert any(
        violation["code"] == NULL_NOT_ALLOWED
        for error in rejected.value.errors()
        for violation in error.get("ctx", {}).get("violations", ())
    )
