"""Fallback usefulness must not change acceptance or promote unverified output."""

from json import dumps
from types import SimpleNamespace as Object

from incident_platform.contracts.baselines import B2
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED, CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.evidence.model import EvidenceKind
from incident_platform.experiments.runs.handoff_summary import render_human_handoff
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


def test_fallback_keeps_all_supported_facts_and_verified_state_questions() -> None:
    refs = tuple(
        EvidenceSourceRef(schema_id=EvidenceKind.RECORD,
                          run_id="run", evidence_id=f"evidence-{i}")
        for i in range(5)
    )
    basis = Object(kind="state")
    statements = (
        "Report A says the equipment is running.", "Report B says the equipment has stopped.",
        "Authorized source records cooling loss.", "Confirmed site observation.",
        "DO NOT EXPORT unverified recommendation.",
    )
    claims = tuple(Object(claim_id=f"c{i}", statement=text, evidence_refs=(refs[i],))
                   for i, text in enumerate(statements))
    claim_checks = tuple(Object(
        claim_id=claim.claim_id, evidence_refs=claim.evidence_refs,
        status=CLAIM_UNCERTAIN if i == 4 else CLAIM_SUPPORTED,
    ) for i, claim in enumerate(claims))
    candidate = Object(
        basis=basis, assessment=Object(claims=claims),
        proposed_actions=("DO NOT EXPORT",),
        unresolved_conflicts=(
            Object(propositions=("running", "stopped"), evidence_refs=refs[:2]),
        ),
        mandatory_missing_information=(
            Object(question="What is the confirmed operating condition?", required_by="operator review"),
        ),
    )
    context = Object(run_id="run", incident_id="incident", basis=basis, evidence_sources=refs)
    result = Object(outcome="human_handoff", output=None, violations=(), verification=Object(
        violations=(), claim_checks=claim_checks,
    ))
    attempt = Object(
        record=Object(execution_status=RUN_COMPLETED, final_outcome="human_handoff", final_basis=basis,
                      run_id="run", incident_id="incident", configuration=B2),
        acceptance=Object(result=result, candidate=candidate, context=context),
    )
    view = render_human_handoff(attempt)
    assert view is not None and view["source"] == "application_fallback"
    assert [row["statement"] for row in view["findings"]] == list(statements[:4])
    assert [row["status"] for row in view["unresolved_conflicts"]] == ["unresolved"]
    assert len(view["unresolved_conflicts"][0]["group_evidence_refs"]) == 2
    assert view["operator_follow_up"][0]["question"] == "What is the confirmed operating condition?"
    assert "DO NOT EXPORT" not in dumps(view)
    assert result.output is None and result.outcome == HUMAN_HANDOFF

    result.verification.violations = (object(),)
    rejected = render_human_handoff(attempt)
    assert rejected is not None and rejected["findings"] == []
    assert "operator_follow_up" not in rejected and "unresolved_conflicts" not in rejected
