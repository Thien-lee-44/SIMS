"""Sanitized semantic-verification visibility from an already retained result."""

from collections import Counter
from collections.abc import Hashable, Iterable
from typing import Literal

from incident_platform.output.observed_acceptance import ObservedJudgment, ObservedVerification
from incident_platform.output.observed_model import ObservedStructuredOutput

ClaimKind = Literal["assessment_claim", "proposed_action", "assessment_summary"]
_FAMILIES = ("evidence_refs", "sop_refs", "digital_twin_refs")


def verification_summary(verification: ObservedVerification | None) -> dict[str, object]:
    if verification is None:
        return {"schema_version": "1.0.0", "status": "not_retained"}
    counts = Counter(judgment.status for judgment in verification.judgments)
    return {
        "schema_version": "1.0.0",
        "status": "retained",
        "all_supported": verification.all_supported,
        "judgment_counts": {label: counts[label] for label in ("supported", "unsupported", "uncertain")},
        "contract_violation_count": len(verification.violations),
    }


def _proof(values: Iterable[Hashable]) -> dict[str, int]:
    rows = tuple(values)
    unique = len(set(rows))
    return {"count": len(rows), "unique_count": unique, "duplicate_count": len(rows) - unique}


def _judgment_proof(judgment: ObservedJudgment) -> dict[str, dict[str, int]]:
    return {
        "evidence_refs": _proof(judgment.evidence_refs),
        "sop_refs": _proof(judgment.sop_refs),
        "digital_twin_refs": _proof(judgment.digital_twin_refs),
    }


def _rationale_code(judgment: ObservedJudgment) -> str:
    # Model reasons are unconstrained text. A verdict-class code is not a claim
    # about why the underlying assessor decided that verdict.
    return {
        "supported": "assessor_marked_supported",
        "unsupported": "assessor_marked_unsupported",
        "uncertain": "assessor_marked_uncertain",
    }[judgment.status]


def private_claim_review(
    candidate: ObservedStructuredOutput, verification: ObservedVerification | None,
) -> dict[str, object]:
    result = verification_summary(verification)
    if verification is None:
        return result
    claims = candidate.assessment.claims
    components = (*claims, *candidate.proposed_actions)
    labels: dict[str, tuple[int, ClaimKind, list[str]]] = {}
    for ordinal, component in enumerate(components, start=1):
        kind: ClaimKind = "assessment_claim" if ordinal <= len(claims) else "proposed_action"
        labels[component.claim_id] = (
            ordinal, kind, [family for family in _FAMILIES if getattr(component, family)],
        )
    labels["assessment-summary"] = (
        len(components) + 1, "assessment_summary",
        [family for family in _FAMILIES if any(getattr(claim, family) for claim in claims)],
    )
    rows = []
    for judgment in verification.judgments:
        ordinal, kind_label, provenance = labels.get(judgment.claim_id, (None, "unmapped", []))
        rows.append({
            "ordinal": ordinal,
            "claim_kind": kind_label,
            "candidate_provenance": provenance,
            "verdict": judgment.status,
            "rationale_code": _rationale_code(judgment),
            "judgment_reference_proof": _judgment_proof(judgment),
        })
    first = min(
        (row for row in rows if row["verdict"] != "supported" and isinstance(row["ordinal"], int)),
        key=lambda row: int(str(row["ordinal"])), default=None,
    )
    return {
        **result,
        "claims": rows,
        "first_non_supported_signature": (
            {key: first[key] for key in ("ordinal", "claim_kind", "candidate_provenance", "verdict", "rationale_code")}
            if first is not None else None
        ),
    }
