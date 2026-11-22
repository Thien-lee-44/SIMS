"""Common B1–B4 acceptance: deterministic pass AND independent claim support.

Results are application outcomes, never State mutations or actuator permissions.
Cancellation is recorded and reraised so callers cannot mistake it for success.
"""

import asyncio
from dataclasses import dataclass
from typing import Literal, Protocol

from incident_platform.contracts.errors import ContractViolation
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.output.full_model import FullStructuredOutput, OutputBasis
from incident_platform.output.full_validator import FullOutputContext, validate_full_output
from incident_platform.output.verifier import ClaimAssessor, ClaimVerificationResult, verify_claims
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader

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
        return self.outcome == "accepted_recommendation"


class AcceptanceRecorder(Protocol):
    """Application-owned retention; production durability is outside this module."""

    def record(self, result: AcceptanceResult) -> None: ...


async def assess_full_output(
    candidate: object,
    context: FullOutputContext,
    *,
    retained_state: object | None,
    source_reader: SopSourceReader,
    assessor: ClaimAssessor,
    recorder: AcceptanceRecorder,
    context_service: ContextService | None = None,
    evaluation_owner: EvaluationOwner | None = None,
) -> AcceptanceResult:
    """Recompute both gates; no caller-supplied validation result can authorize output.

    On dependency failure retain a sanitized failed outcome. Recorder failures
    propagate: an unretained result is never returned as accepted.
    """
    try:
        deterministic = validate_full_output(
            candidate,
            context,
            retained_state=retained_state,
            source_reader=source_reader,
            context_service=context_service,
            evaluation_owner=evaluation_owner,
        )
        if not deterministic.is_valid:
            result = AcceptanceResult(
                "rejected",
                context.basis,
                None,
                deterministic.violations,
                None,
                context.handoff_decision_requested,
            )
        else:
            assert deterministic.output is not None
            verification = await verify_claims(deterministic.claims, assessor=assessor)
            if not verification.all_supported:
                result = AcceptanceResult(
                    "human_handoff",
                    context.basis,
                    None,
                    verification.violations,
                    verification,
                    context.handoff_decision_requested,
                )
            else:
                output = deterministic.output
                outcome: AcceptanceOutcome
                if output.recommended_decision == "recommend_action":
                    outcome = "accepted_recommendation"
                elif output.recommended_decision == "request_information":
                    outcome = "information_required"
                else:
                    outcome = "human_handoff"
                decision = output.terminal.operator_decision_requested
                result = AcceptanceResult(
                    outcome, context.basis, output, (), verification, decision
                )
    except asyncio.CancelledError as cancelled:
        try:
            recorder.record(
                AcceptanceResult(
                    "cancelled", context.basis, None, (), None, context.handoff_decision_requested
                )
            )
        except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve the original cancellation
            cancelled.add_note("acceptance cancellation recording failed")
        raise
    except Exception:  # noqa: BLE001  # This application boundary sanitizes arbitrary injected-port failures.
        # Application source/assessor failures must neither leak content nor pass.
        result = AcceptanceResult(
            "failed",
            context.basis,
            None,
            (
                ContractViolation(
                    "ACCEPTANCE_DEPENDENCY_FAILURE",
                    (),
                    "application source or independent assessor failed",
                ),
            ),
            None,
            context.handoff_decision_requested,
        )
    recorder.record(result)
    return result
