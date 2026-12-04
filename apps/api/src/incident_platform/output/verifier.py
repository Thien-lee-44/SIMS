"""Ask a separate assessor whether the sources support each claim.

The application chooses the assessor. The SOP and human approval still control actions.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED
from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.reply_check_codes import (
    UNSOURCED_SUPPORTED_CLAIM,
    VERIFIER_CLAIM_SCOPE_MISMATCH,
    VERIFIER_REFERENCE_MISMATCH,
)
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.full_model import (
    EvidenceRefs,
    FullDtCitation,
    FullRecord,
    FullSopCitation,
)
from incident_platform.output.full_validator import VerificationClaim

if TYPE_CHECKING:
    from incident_platform.output.check_output_references import CommonVerificationClaim
    from incident_platform.output.check_source_read_proofs import ObservedVerificationClaim
    from incident_platform.output.reference_acceptance import CommonClaimCheck
    from incident_platform.output.source_output_checks import ObservedClaimCheck


class ClaimCheck(FullRecord):
    claim_id: StableId
    status: Literal["supported", "unsupported", "uncertain"]
    reason: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: tuple[FullSopCitation, ...]
    digital_twin_refs: tuple[FullDtCitation, ...]


class ClaimAssessor(Protocol):
    """Check each claim against the sources supplied by the app."""

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object: ...


@dataclass(frozen=True)
class ClaimVerificationResult:
    claim_checks: tuple[ClaimCheck, ...]
    violations: tuple[ContractViolation, ...]

    @property
    def all_supported(self) -> bool:
        return (
            bool(self.claim_checks)
            and not self.violations
            and all(j.status == CLAIM_SUPPORTED for j in self.claim_checks)
        )


async def verify_claims(
    claims: tuple[VerificationClaim, ...], *, assessor: ClaimAssessor
) -> ClaimVerificationResult:
    """Ask the verifier to check the claims using the current inputs.

    Provider exceptions/cancellation propagate to the common acceptance driver.
    Every material claim must be assessed exactly once, including each action.
    """
    raw = await assessor.assess(claims)
    try:
        claim_checks = TypeAdapter(tuple[ClaimCheck, ...]).validate_python(copy_source_values(raw))
    except SourceCopyError as exc:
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
    return ClaimVerificationResult(claim_checks, claim_check_scope_violations(claims, claim_checks))


def claim_check_scope_violations(
    claims: tuple["VerificationClaim | CommonVerificationClaim | ObservedVerificationClaim", ...],
    claim_checks: tuple["ClaimCheck | CommonClaimCheck | ObservedClaimCheck", ...],
) -> tuple[ContractViolation, ...]:
    """Check each claim once, using only its supplied sources."""
    expected = {c.claim_id: c for c in claims}
    actual = [j.claim_id for j in claim_checks]
    errors = []
    if (
        not expected
        or len(expected) != len(claims)
        or len(set(actual)) != len(actual)
        or set(actual) != set(expected)
    ):
        errors.append(
            ContractViolation(
                VERIFIER_CLAIM_SCOPE_MISMATCH,
                (),
                "each claim that matters needs one independent check",
            )
        )
    for index, claim_check in enumerate(claim_checks):
        claim = expected.get(claim_check.claim_id)
        if claim is None:
            continue
        for field in ("evidence_refs", "sop_refs", "digital_twin_refs"):
            selected = getattr(claim_check, field)
            allowed = getattr(claim.original, field)
            if len(set(selected)) != len(selected) or not set(selected).issubset(allowed):
                errors.append(
                    ContractViolation(
                        VERIFIER_REFERENCE_MISMATCH,
                        (index, field),
                        "claim check cites a duplicate or a source it did not receive",
                    )
                )
        if claim_check.status == CLAIM_SUPPORTED and not (
            claim_check.evidence_refs or claim_check.sop_refs or claim_check.digital_twin_refs
        ):
            errors.append(
                ContractViolation(
                    UNSOURCED_SUPPORTED_CLAIM,
                    (index,),
                    "supported requires at least one supplied source reference",
                )
            )
    return tuple(errors)
