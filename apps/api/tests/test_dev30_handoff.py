"""The separate handoff view does not export rejected proposal prose."""

import json
from types import SimpleNamespace as Object

from incident_platform.experiments.dev30_handoff import render_human_handoff
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


def test_handoff_exports_only_independently_supported_claims_with_matched_evidence() -> None:
    evidence = EvidenceSourceRef(
        schema_id="evidence_record", schema_version="1.0.0", run_id="run", evidence_id="ev-1",
    )
    undelivered = evidence.model_copy(update={"evidence_id": "ev-2"})
    claims = tuple(
        Object(claim_id=key, statement=statement, evidence_refs=(evidence,))
        for key, statement in (("yes", "Supported observation"), ("no", "Do-not-export"))
    )
    candidate = Object(assessment=Object(claims=claims), proposed_actions=("Do-not-export",))
    result = Object(outcome="human_handoff", output=None, violations=(), verification=Object(
        violations=(),
        judgments=(
            Object(claim_id="yes", status="supported", evidence_refs=(evidence,)),
            Object(claim_id="no", status="unsupported", evidence_refs=(evidence,)),
        ),
    ))
    attempt = Object(record=Object(terminal_outcome="human_handoff"), acceptance=Object(
        result=result, candidate=candidate, context=Object(evidence_sources=(evidence,)),
    ))
    rendered = render_human_handoff(attempt)
    assert rendered["source"] == "application_fallback"
    assert rendered["findings"] == [{
        "statement": "Supported observation", "evidence_refs": [evidence.model_dump(mode="json")],
    }]
    assert "Do-not-export" not in json.dumps(rendered)
    result.verification.judgments[0].evidence_refs = (undelivered,)
    assert render_human_handoff(attempt)["no_verified_findings"]
    result.verification.judgments[0].evidence_refs = (evidence,)
    result.verification.violations = (object(),)
    assert render_human_handoff(attempt)["findings"] == []
    attempt.record.terminal_outcome = "final_recommendation"
    assert render_human_handoff(attempt) is None



async def test_owned_handoff_observations_require_exact_current_receipts() -> None:
    from test_observed_output import setup

    from incident_platform.experiments.dev30_handoff import render_owned_handoff_observations

    _, context, owner, _ = setup(raw=False)
    original = await owner.verify_receipt("read-receipt")
    receipt = Object(
        receipt_id="read-receipt", basis=context.basis, context=original.context,
        scenario_dependent_decoy="no-copy", case_id="synthetic-case", dt_mode="off",
        observation=original.observation,
    )
    record = Object(
        execution_status="completed", terminal_outcome="human_handoff", final_basis=context.basis,
        run_id=context.run_id, incident_id=context.incident_id, scenario_instance_id="synthetic-case",
        dt_condition="off",
    )
    attempt = Object(record=record, acceptance=Object(
        context=context, result=Object(outcome="human_handoff", output=None),
    ), source_receipts=(receipt,))
    summary = render_owned_handoff_observations(attempt)
    assert summary is not None
    assert summary["sop_evaluation_count"] == 1
    assert summary["evidence_record_count"] == 0
    assert summary["mandatory_unresolved_occurrences"] > 0
    assert summary["unresolved_items"] == [
        {"label": "Responsible operator authority", "status": "unknown"},
        {"label": "Incident-related location", "status": "unknown"},
        {"label": "Smoke report", "status": "missing"},
    ]
    assert "does not mean denied" in summary["unresolved_status_note"]
    attempt.source_receipts = (Object(receipt_id="stale-other-basis"), receipt)
    assert render_owned_handoff_observations(attempt) == summary
    record.terminal_outcome = "information_required"
    assert render_owned_handoff_observations(attempt) is None
    record.terminal_outcome = "human_handoff"
    assert "synthetic-case" not in json.dumps(summary)
    assert "no-copy" not in json.dumps(summary)

    attempt.source_receipts = (receipt, receipt)
    assert render_owned_handoff_observations(attempt) is None
    attempt.source_receipts = (receipt,)
    receipt.dt_mode = "on"
    assert render_owned_handoff_observations(attempt) is None
    receipt.dt_mode = "off"
    reference, = context.sop_evaluations
    attempt.acceptance.context = context.model_copy(update={
        "sop_evaluations": (reference.model_copy(update={"artifact_sha256": "1" * 64}),),
    })
    assert render_owned_handoff_observations(attempt) is None



def test_handoff_allows_individually_supported_sop_only_claim_with_exact_scope() -> None:
    from test_observed_output import setup

    from incident_platform.output.observed_model import parse_observed_output

    wire, context, _, _ = setup(raw=False)
    candidate = parse_observed_output(wire)
    claim, = candidate.assessment.claims
    judgment = Object(
        claim_id=claim.claim_id, status="supported", evidence_refs=(), sop_refs=claim.sop_refs,
    )
    attempt = Object(
        record=Object(terminal_outcome="human_handoff"),
        acceptance=Object(
            context=context, candidate=candidate,
            result=Object(outcome="human_handoff", output=None, violations=(),
                          verification=Object(violations=(), judgments=(judgment,))),
        ),
    )
    summary = render_human_handoff(attempt)
    assert summary["findings"] == [{
        "statement": claim.statement,
        "sop_refs": [ref.model_dump(mode="json") for ref in claim.sop_refs],
    }]
    ref, = claim.sop_refs
    judgment.sop_refs = (ref.model_copy(update={
        "step_ref": ref.step_ref.model_copy(update={"step_id": "unmatched-step"}),
    }),)
    assert render_human_handoff(attempt)["no_verified_findings"]
    judgment.sop_refs = claim.sop_refs
    attempt.acceptance.context = context.model_copy(update={"sop_evaluations": ()})
    assert render_human_handoff(attempt)["no_verified_findings"]
    attempt.acceptance.context = context
    judgment.status = "uncertain"
    assert render_human_handoff(attempt)["no_verified_findings"]
