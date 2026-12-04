from json import dumps

from incident_platform.contracts.claim_verdicts import (
    CLAIM_SUPPORTED,
    CLAIM_UNCERTAIN,
    CLAIM_UNSUPPORTED,
)
from incident_platform.evaluation.review_claim_checks import (
    private_claim_review,
    verification_summary,
)
from incident_platform.output.output_with_source_findings import (
    ObservedAssessment,
    ObservedClaim,
    ObservedStructuredOutput,
)
from incident_platform.output.source_output_checks import ObservedClaimCheck, ObservedVerification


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
            ObservedClaimCheck.model_construct(
                claim_id="assessment-summary", status="supported", reason=secret,
                evidence_refs=(secret,), sop_refs=(), digital_twin_refs=(),
            ),
            ObservedClaimCheck.model_construct(
                claim_id=secret, status="uncertain", reason=secret,
                evidence_refs=(secret, secret), sop_refs=(), digital_twin_refs=(),
            ),
        ),
        (),
    )
    public = verification_summary(verification)
    private = private_claim_review(candidate, verification)
    assert public["all_supported"] is False and "claims" not in public
    assert public["claim_check_counts"] == {CLAIM_SUPPORTED: 1, CLAIM_UNSUPPORTED: 0, CLAIM_UNCERTAIN: 1}
    assert private["first_non_supported_signature"] == {
        "position": 1, "claim_kind": "assessment_claim", "candidate_source_types": ["evidence_refs"],
        "verdict": "uncertain", "rationale_code": "assessor_marked_uncertain",
    }
    rows = private["claims"]
    assert isinstance(rows, list)
    assert rows[1]["checked_source_refs"]["evidence_refs"] == {
        "count": 2, "unique_count": 1, "duplicate_count": 1,
    }
    assert secret not in dumps(public) and secret not in dumps(private)
    assert verification_summary(None)["status"] == "not_saved"
