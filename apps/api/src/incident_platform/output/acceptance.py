"""Require both output checks and independent support for each claim.

Record cancellation and raise it again so the caller can stop the run.
"""

import asyncio
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.reply_check_codes import ACCEPTANCE_DEPENDENCY_FAILURE
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.output.full_model import FullStructuredOutput, OutputBasis
from incident_platform.output.full_validator import FullOutputContext, validate_full_output
from incident_platform.output.verifier import ClaimAssessor, ClaimVerificationResult, verify_claims
from incident_platform.sop.source_interfaces import SopEvaluationReader, SopSourceReader

ACCEPTANCE_FAILED: Final = "failed"
ACCEPTANCE_CANCELLED: Final = "cancelled"
ACCEPTANCE_REJECTED: Final = "rejected"


AcceptanceOutcome = Literal[
    "accepted_recommendation",
    "information_required",
    "human_handoff",
    "rejected",
    "failed",
    "cancelled",
]


@dataclass(frozen=True)
class AcceptanceResult:
    outcome: AcceptanceOutcome
    basis: OutputBasis
    output: FullStructuredOutput | None
    violations: tuple[ContractViolation, ...]
    verification: ClaimVerificationResult | None
    operator_decision_requested: str | None

    @property
    def is_accepted(self) -> bool:
        return self.outcome == ACCEPTED_RECOMMENDATION


class AcceptanceRecorder(Protocol):
    """Save the result through the app's recorder."""

    def record(self, result: AcceptanceResult) -> None: ...


async def assess_full_output(
    candidate: object,
    context: FullOutputContext,
    *,
    saved_state: object | None,
    source_reader: SopSourceReader,
    assessor: ClaimAssessor,
    recorder: AcceptanceRecorder,
    context_service: ContextService | None = None,
    evaluation_reader: SopEvaluationReader | None = None,
) -> AcceptanceResult:
    """Recompute both gates; no caller-supplied validation result can authorize output.

    On dependency failure keep a sanitized failed outcome. Recorder failures
    propagate: an unsaved result is never returned as accepted.
    """
    try:
        checked_reply = validate_full_output(
            candidate,
            context,
            saved_state=saved_state,
            source_reader=source_reader,
            context_service=context_service,
            evaluation_reader=evaluation_reader,
        )
        if not checked_reply.is_valid:
            result = AcceptanceResult(
                ACCEPTANCE_REJECTED,
                context.basis,
                None,
                checked_reply.violations,
                None,
                context.handoff_decision_requested,
            )
        else:
            assert checked_reply.output is not None
            verification = await verify_claims(checked_reply.claims, assessor=assessor)
            if not verification.all_supported:
                result = AcceptanceResult(
                    HUMAN_HANDOFF,
                    context.basis,
                    None,
                    verification.violations,
                    verification,
                    context.handoff_decision_requested,
                )
            else:
                output = checked_reply.output
                outcome: AcceptanceOutcome
                if output.recommended_decision == "recommend_action":
                    outcome = ACCEPTED_RECOMMENDATION
                elif output.recommended_decision == "request_information":
                    outcome = INFORMATION_REQUIRED
                else:
                    outcome = HUMAN_HANDOFF
                decision = output.outcome.operator_decision_requested
                result = AcceptanceResult(
                    outcome, context.basis, output, (), verification, decision
                )
    except asyncio.CancelledError as cancelled:
        try:
            recorder.record(
                AcceptanceResult(
                    ACCEPTANCE_CANCELLED, context.basis, None, (), None, context.handoff_decision_requested
                )
            )
        # Let the cancellation reach the caller if recording it fails.
        except (Exception, asyncio.CancelledError):  # noqa: BLE001
            cancelled.add_note("acceptance cancellation recording failed")
        raise
    # Fail the output check without exposing details from the installed service.
    except Exception:  # noqa: BLE001
        result = AcceptanceResult(
            ACCEPTANCE_FAILED,
            context.basis,
            None,
            (
                ContractViolation(
                    ACCEPTANCE_DEPENDENCY_FAILURE,
                    (),
                    "application source or independent assessor failed",
                ),
            ),
            None,
            context.handoff_decision_requested,
        )
    recorder.record(result)
    return result
