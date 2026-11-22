"""Actual common-output acceptance stage capture over the existing domain service."""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Literal

from incident_platform.output.common_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonRecorder,
    assess_common_output,
)
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_validator import CommonVerificationClaim
from incident_platform.state.model import IncidentState
from incident_platform.tracing.model import (
    ComponentActor,
    Diagnostic,
    ExecutionBasis,
    InputRef,
    TerminalOperation,
    TerminalResult,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)
from incident_platform.tracing.session import ActionHandle, TraceSession


class _Capture:
    def __init__(
        self, trace: TraceSession, basis: ExecutionBasis, candidate: InputRef,
        binding: CommonAcceptanceBinding, downstream: CommonRecorder,
    ) -> None:
        self.trace, self.basis, self.candidate = trace, basis, candidate
        self.binding, self.downstream = binding, downstream
        self.actor = ComponentActor(kind="component", component_id="common-output-acceptance")
        self.validation = trace.begin(
            actor=self.actor, basis=basis, operation=ValidationOperation(
                kind="validation", validator_id="common-output-validator",
                validator_version=binding.bundle.validator_version, candidate=candidate,
            ),
        )
        self.verification: ActionHandle | None = None
        self.recorded = False

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        # The domain service invokes this only after actual deterministic validation.
        self.trace.finish(self.validation, status="succeeded", result=ValidationResult(
            kind="validation", observation="available", verdict="valid", finding_action_ids=(),
        ))
        self.verification = self.trace.begin(
            actor=self.actor, basis=self.basis, operation=VerificationOperation(
                kind="verification", verifier_id=self.binding.assessor_identity.implementation_id,
                verifier_version=self.binding.assessor_identity.implementation_version,
                candidate=self.candidate,
            ),
        )
        return await self.binding.assessor.assess(claims)

    def record(self, result: CommonAcceptanceResult) -> None:
        if self.recorded:
            raise ValueError("one acceptance capture cannot publish twice")
        self.recorded = True
        if self.verification is None:
            if result.outcome == "rejected":
                self.trace.finish(self.validation, status="succeeded", result=ValidationResult(
                    kind="validation", observation="available", verdict="invalid", finding_action_ids=(),
                ))
            else:
                self._unavailable(self.validation, "validation", result)
        elif result.verification is None:
            self._unavailable(self.verification, "verification", result)
        else:
            verification = result.verification
            verdict: Literal["supported", "unsupported", "uncertain"] = (
                "supported" if verification.all_supported
                else "unsupported" if any(j.status == "unsupported" for j in verification.judgments)
                else "uncertain"
            )
            self.trace.finish(self.verification, status="succeeded", result=VerificationResult(
                kind="verification", observation="available", verdict=verdict, finding_action_ids=(),
            ))
        self.downstream.record(result)

    def terminal(self, result: CommonAcceptanceResult) -> None:
        if self.verification is None:
            return
        if result.outcome not in ("failed", "cancelled", "rejected"):
            terminal = self.trace.begin(
                actor=self.actor, basis=self.basis, operation=TerminalOperation(
                    kind="terminal_decision", candidate=self.candidate,
                    validation_action_id=self.validation.action_id,
                    verification_action_id=self.verification.action_id,
                ),
            )
            self.trace.finish(terminal, status="succeeded", result=TerminalResult(
                kind="terminal_decision", observation="available", disposition="proposal",
                terminal_status="final_recommendation" if result.is_accepted else "handoff",
                acceptance_action_id=None,
            ))

    def _unavailable(
        self, handle: ActionHandle, kind: Literal["validation", "verification"],
        result: CommonAcceptanceResult,
    ) -> None:
        cancelled = result.outcome == "cancelled"
        self.trace.finish(handle, status="cancelled" if cancelled else "error",
                          result=UnavailableResult(kind=kind, observation="unavailable",
                              reason="cancelled" if cancelled else "operation-error"),
                          diagnostics=(Diagnostic(code="CANCELLED" if cancelled else "OPERATION_ERROR",
                                                  location=(), exception_kind=None),))


async def observe_common_acceptance(
    candidate_text: str | None, context: CommonOutputContext, *,
    binding: CommonAcceptanceBinding, recorder: CommonRecorder, trace: TraceSession,
    basis: ExecutionBasis, candidate: InputRef, retained_state: IncidentState | None,
    verify_current: Callable[[], Awaitable[None]],
) -> CommonAcceptanceResult:
    capture = _Capture(trace, basis, candidate, binding.checked(), recorder)
    result = await assess_common_output(
        candidate_text, context, binding=replace(binding, assessor=capture),
        recorder=capture, retained_state=retained_state,
    )
    await verify_current()
    capture.terminal(result)
    # Trace clock/ID callbacks are external code too; proposal capture cannot
    # reopen the source-freshness window before the runner publishes its outcome.
    await verify_current()
    return result
