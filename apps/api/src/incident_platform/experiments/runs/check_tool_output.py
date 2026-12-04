"""Check an output and record the acceptance steps."""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Literal

from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.output.check_output_references import CommonVerificationClaim
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonRecorder,
    assess_common_output,
)
from incident_platform.output.reference_output_context import (
    CommonOutputContext,
    common_policy_hash,
)
from incident_platform.state.model import IncidentState
from incident_platform.tracing.errors import ACTION_CANCELLED_CODE, OPERATION_ERROR
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    TRACE_DECISION_HANDOFF,
    TRACE_DECISION_PROPOSED,
    TRACE_DECISION_RECOMMENDATION,
    TRACE_ERROR_REASON,
    TRACE_VERDICT_SUPPORTED,
    TRACE_VERDICT_UNCERTAIN,
    TRACE_VERDICT_UNSUPPORTED,
    ActionIssue,
    ComponentActor,
    DecisionOperation,
    DecisionResult,
    ExecutionBasis,
    InputRef,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)
from incident_platform.tracing.session import ActionHandle, TraceSession


class _AcceptanceTrace:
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
                validator_settings_hash=common_policy_hash(binding.bundle), candidate=candidate,
            ),
        )
        self.verification: ActionHandle | None = None
        self.recorded = False

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        # The service calls this mock after the reply passes the output rules.
        self.trace.finish(self.validation, status=TRACE_ACTION_SUCCEEDED, result=ValidationResult(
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
            raise ValueError("this acceptance result was already recorded")
        self.recorded = True
        if self.verification is None:
            if result.outcome == ACCEPTANCE_REJECTED:
                self.trace.finish(self.validation, status=TRACE_ACTION_SUCCEEDED, result=ValidationResult(
                    kind="validation", observation="available", verdict="invalid", finding_action_ids=(),
                ))
            else:
                self._unavailable(self.validation, "validation", result)
        elif result.verification is None:
            self._unavailable(self.verification, "verification", result)
        else:
            verification = result.verification
            verdict: Literal["supported", "unsupported", "uncertain"] = (
                TRACE_VERDICT_SUPPORTED if verification.all_supported
                else TRACE_VERDICT_UNSUPPORTED if any(j.status == TRACE_VERDICT_UNSUPPORTED for j in verification.claim_checks)
                else TRACE_VERDICT_UNCERTAIN
            )
            self.trace.finish(self.verification, status=TRACE_ACTION_SUCCEEDED, result=VerificationResult(
                kind="verification", observation="available", verdict=verdict, finding_action_ids=(),
            ))
        self.downstream.record(result)

    def record_output_decision(self, result: CommonAcceptanceResult) -> None:
        if self.verification is None:
            return
        if result.outcome not in (ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED, ACCEPTANCE_REJECTED):
            decision_action = self.trace.begin(
                actor=self.actor, basis=self.basis, operation=DecisionOperation(
                    kind="output_decision", candidate=self.candidate,
                    validation_action_id=self.validation.action_id,
                    verification_action_id=self.verification.action_id,
                ),
            )
            self.trace.finish(decision_action, status=TRACE_ACTION_SUCCEEDED, result=DecisionResult(
                kind="output_decision", observation="available", disposition=TRACE_DECISION_PROPOSED,
                decision_status=TRACE_DECISION_RECOMMENDATION if result.is_accepted else TRACE_DECISION_HANDOFF,
                acceptance_action_id=None,
            ))

    def _unavailable(
        self, handle: ActionHandle, kind: Literal["validation", "verification"],
        result: CommonAcceptanceResult,
    ) -> None:
        cancelled = result.outcome == ACCEPTANCE_CANCELLED
        self.trace.finish(handle, status=TRACE_ACTION_CANCELLED if cancelled else TRACE_ACTION_ERROR,
                          result=UnavailableResult(kind=kind, observation="unavailable",
                              reason=TRACE_CANCELLED_REASON if cancelled else TRACE_ERROR_REASON),
                          issues=(ActionIssue(code=ACTION_CANCELLED_CODE if cancelled else OPERATION_ERROR,
                                                  location=(), exception_kind=None),))


async def observe_common_acceptance(
    candidate_text: str | None, context: CommonOutputContext, *,
    binding: CommonAcceptanceBinding, recorder: CommonRecorder, trace: TraceSession,
    basis: ExecutionBasis, candidate: InputRef, saved_state: IncidentState | None,
    verify_current: Callable[[], Awaitable[None]],
) -> CommonAcceptanceResult:
    acceptance_trace = _AcceptanceTrace(trace, basis, candidate, binding.checked(), recorder)
    result = await assess_common_output(
        candidate_text, context, binding=replace(binding, assessor=acceptance_trace),
        recorder=acceptance_trace, saved_state=saved_state,
    )
    await verify_current()
    acceptance_trace.record_output_decision(result)
    # Trace clock/ID callbacks are external code too; recording the proposal cannot
    # check the source again before the runner publishes its outcome.
    await verify_current()
    return result
