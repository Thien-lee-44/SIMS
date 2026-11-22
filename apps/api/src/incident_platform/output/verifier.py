"""Execute an independent application assessor over every source-backed claim.

An assessor is selected by the application, never by output fields. Its result
is a semantic judgment, not SOP/operator authority or an execution permission.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.full_model import (
    EvidenceRefs,
    FullDtCitation,
    FullRecord,
    FullSopCitation,
)
from incident_platform.output.full_validator import VerificationClaim

if TYPE_CHECKING:
    from incident_platform.output.common_acceptance import CommonJudgment
    from incident_platform.output.common_validator import CommonVerificationClaim
    from incident_platform.output.observed_acceptance import ObservedJudgment
    from incident_platform.output.observed_validator import ObservedVerificationClaim


class ClaimJudgment(FullRecord):
    claim_id: StableId
    status: Literal["supported", "unsupported", "uncertain"]
    reason: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: tuple[FullSopCitation, ...]
    digital_twin_refs: tuple[FullDtCitation, ...]


class ClaimAssessor(Protocol):
    """Application-injected independent semantic assessment, with explicit sources."""

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object: ...


@dataclass(frozen=True)
class ClaimVerificationResult:
    judgments: tuple[ClaimJudgment, ...]
    violations: tuple[ContractViolation, ...]

    @property
    def all_supported(self) -> bool:
        return (
            bool(self.judgments)
            and not self.violations
            and all(j.status == "supported" for j in self.judgments)
        )


async def verify_claims(
    claims: tuple[VerificationClaim, ...], *, assessor: ClaimAssessor
) -> ClaimVerificationResult:
    """Invoke the assessor freshly; imported status fields cannot pass this gate.

    Provider exceptions/cancellation propagate to the common acceptance driver.
    Every material claim must be assessed exactly once, including each action.
    """
    raw = await assessor.assess(claims)
    try:
        judgments = TypeAdapter(tuple[ClaimJudgment, ...]).validate_python(source_snapshot(raw))
    except SourceSnapshotError as exc:
        return ClaimVerificationResult((), exc.violations)
    except AttributeError:
        return ClaimVerificationResult(
            (),
            (
                ContractViolation(
                    "INVALID_VERIFIER_RESULT", (), "verifier result metadata is unreadable"
                ),
            ),
        )
    except ValidationError as exc:
        return ClaimVerificationResult((), tuple(violations_from_pydantic(exc)))
    return ClaimVerificationResult(judgments, judgment_scope_violations(claims, judgments))


def judgment_scope_violations(
    claims: tuple["VerificationClaim | CommonVerificationClaim | ObservedVerificationClaim", ...],
    judgments: tuple["ClaimJudgment | CommonJudgment | ObservedJudgment", ...],
) -> tuple[ContractViolation, ...]:
    """The same completeness/support rules for independently versioned citation families."""
    expected = {c.claim_id: c for c in claims}
    actual = [j.claim_id for j in judgments]
    errors = []
    if (
        not expected
        or len(expected) != len(claims)
        or len(set(actual)) != len(actual)
        or set(actual) != set(expected)
    ):
        errors.append(
            ContractViolation(
                "VERIFIER_CLAIM_SCOPE_MISMATCH",
                (),
                "all material claims require exactly one independent judgment",
            )
        )
    for index, judgment in enumerate(judgments):
        claim = expected.get(judgment.claim_id)
        if claim is None:
            continue
        for field in ("evidence_refs", "sop_refs", "digital_twin_refs"):
            selected = getattr(judgment, field)
            allowed = getattr(claim.original, field)
            if len(set(selected)) != len(selected) or not set(selected).issubset(allowed):
                errors.append(
                    ContractViolation(
                        "VERIFIER_REFERENCE_MISMATCH",
                        (index, field),
                        "judgment cites a duplicated or undelivered reference",
                    )
                )
        if judgment.status == "supported" and not (
            judgment.evidence_refs or judgment.sop_refs or judgment.digital_twin_refs
        ):
            errors.append(
                ContractViolation(
                    "UNSOURCED_SUPPORTED_CLAIM",
                    (index,),
                    "supported requires at least one supplied source reference",
                )
            )
    return tuple(errors)
