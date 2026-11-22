from json import dumps

from incident_platform.experiments.dev30_verdict_review import private_claim_review, verification_summary
from incident_platform.output.observed_acceptance import ObservedJudgment, ObservedVerification
from incident_platform.output.observed_model import ObservedAssessment, ObservedClaim, ObservedStructuredOutput


def test_verdict_review_exposes_counts_and_private_non_support_signature_without_raw_data() -> None:
    secret = "NEVER_PRINT_PRIVATE_CASE_PAYLOAD"
    candidate = ObservedStructuredOutput.model_construct(
        assessment=ObservedAssessment.model_construct(claims=(
            ObservedClaim.model_construct(
                claim_id=secret, statement=secret, evidence_refs=(secret,), sop_refs=(), digital_twin_refs=(),
            ),
        )),
        proposed_actions=(),
    )
    verification = ObservedVerification(
        (
            ObservedJudgment.model_construct(
                claim_id="assessment-summary", status="supported", reason=secret,
                evidence_refs=(secret,), sop_refs=(), digital_twin_refs=(),
            ),
            ObservedJudgment.model_construct(
                claim_id=secret, status="uncertain", reason=secret,
                evidence_refs=(secret, secret), sop_refs=(), digital_twin_refs=(),
            ),
        ),
        (),
    )
    public = verification_summary(verification)
    private = private_claim_review(candidate, verification)
    assert public["all_supported"] is False and "claims" not in public
    assert public["judgment_counts"] == {"supported": 1, "unsupported": 0, "uncertain": 1}
    assert private["first_non_supported_signature"] == {
        "ordinal": 1, "claim_kind": "assessment_claim", "candidate_provenance": ["evidence_refs"],
        "verdict": "uncertain", "rationale_code": "assessor_marked_uncertain",
    }
    rows = private["claims"]
    assert isinstance(rows, list)
    assert rows[1]["judgment_reference_proof"]["evidence_refs"] == {
        "count": 2, "unique_count": 1, "duplicate_count": 1,
    }
    assert secret not in dumps(public) and secret not in dumps(private)
    assert verification_summary(None)["status"] == "not_retained"
