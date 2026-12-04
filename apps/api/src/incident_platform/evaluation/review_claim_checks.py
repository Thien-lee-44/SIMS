"""Show claim checks without including the model reply."""

from collections import Counter
from collections.abc import Hashable, Iterable
from typing import Literal

from incident_platform.contracts.claim_verdicts import (
    CLAIM_SUPPORTED,
    CLAIM_UNCERTAIN,
    CLAIM_UNSUPPORTED,
)
from incident_platform.output.output_with_source_findings import (
    ObservedAction,
    ObservedClaim,
    ObservedStructuredOutput,
)
from incident_platform.output.source_output_checks import ObservedClaimCheck, ObservedVerification

ClaimKind = Literal["assessment_claim", "proposed_action", "assessment_summary"]
_FAMILIES = ("evidence_refs", "sop_refs", "digital_twin_refs")


def verification_summary(verification: ObservedVerification | None) -> dict[str, object]:
    if verification is None:
        return {"status": "not_saved"}
    counts: Counter[str] = Counter(check.status for check in verification.claim_checks)
    return {
        "status": "saved",
        "all_supported": verification.all_supported,
        "claim_check_counts": {label: counts[label] for label in (CLAIM_SUPPORTED, CLAIM_UNSUPPORTED, CLAIM_UNCERTAIN)},
        "contract_violation_count": len(verification.violations),
    }


def _proof(values: Iterable[Hashable]) -> dict[str, int]:
    rows = tuple(values)
    unique = len(set(rows))
    return {"count": len(rows), "unique_count": unique, "duplicate_count": len(rows) - unique}


def _checked_source_refs(check: ObservedClaimCheck) -> dict[str, dict[str, int]]:
    return {
        "evidence_refs": _proof(check.evidence_refs),
        "sop_refs": _proof(check.sop_refs),
        "digital_twin_refs": _proof(check.digital_twin_refs),
    }


def _rationale_code(check: ObservedClaimCheck) -> str:
    # Model reasons are unconstrained text. A verdict-class code is not a claim
    # about why the underlying assessor decided that verdict.
    return {
        CLAIM_SUPPORTED: "assessor_marked_supported",
        CLAIM_UNSUPPORTED: "assessor_marked_unsupported",
        CLAIM_UNCERTAIN: "assessor_marked_uncertain",
    }[check.status]


def private_claim_review(
    candidate: ObservedStructuredOutput, verification: ObservedVerification | None,
) -> dict[str, object]:
    result = verification_summary(verification)
    if verification is None:
        return result
    claims = candidate.assessment.claims
    components: tuple[ObservedClaim | ObservedAction, ...] = (*claims, *candidate.proposed_actions)
    labels: dict[str, tuple[int, ClaimKind, list[str]]] = {}
    for position, component in enumerate(components, start=1):
        kind: ClaimKind = "assessment_claim" if position <= len(claims) else "proposed_action"
        labels[component.claim_id] = (
            position, kind, [family for family in _FAMILIES if getattr(component, family)],
        )
    labels["assessment-summary"] = (
        len(components) + 1, "assessment_summary",
        [family for family in _FAMILIES if any(getattr(claim, family) for claim in claims)],
    )
    rows = []
    for check in verification.claim_checks:
        mapped_position, kind_label, source_types = labels.get(check.claim_id, (None, "unmapped", []))
        rows.append({
            "position": mapped_position,
            "claim_kind": kind_label,
            "candidate_source_types": source_types,
            "verdict": check.status,
            "rationale_code": _rationale_code(check),
            "checked_source_refs": _checked_source_refs(check),
        })
    first = min(
        (row for row in rows if row["verdict"] != CLAIM_SUPPORTED and isinstance(row["position"], int)),
        key=lambda row: int(str(row["position"])), default=None,
    )
    return {
        **result,
        "claims": rows,
        "first_non_supported_signature": (
            {key: first[key] for key in ("position", "claim_kind", "candidate_source_types", "verdict", "rationale_code")}
            if first is not None else None
        ),
    }
