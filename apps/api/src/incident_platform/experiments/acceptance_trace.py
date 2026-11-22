"""Reconcile the retained common acceptance observation with its actual trace."""

from hashlib import sha256
from typing import Literal

from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.full_acceptance import FullAttemptAcceptance
from incident_platform.experiments.paired_records import RunRecordV3
from incident_platform.experiments.records import TraceRecord
from incident_platform.tracing.model import (
    ComponentActor,
    FinishedEvent,
    InputRef,
    LlmOperation,
    StartedEvent,
    TraceRecordV3,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)


def check_acceptance_trace(
    record: RunRecordV3, execution: TraceRecord, trace: TraceRecordV3,
    observed: FullAttemptAcceptance,
) -> None:
    def reject() -> None:
        raise ExportIntegrityError("acceptance observation differs from actual action lifecycle")

    events = [e for e in trace.events if isinstance(
        e.details.operation, ValidationOperation | VerificationOperation,
    )]
    starts = [e for e in events if isinstance(e, StartedEvent)]
    finishes = [e for e in events if isinstance(e, FinishedEvent)]
    result, request = observed.result, execution.reasoning_input
    if result is None:
        # Completion status always requires an actual acceptance observation.
        # Present empty text still enters validation; only None skips that gate.
        if record.execution_status == "completed":
            reject()
        if record.failure_class == "invalid_output" and (
            execution.calls and execution.calls[0].completion_text is not None
        ):
            reject()
        if events and record.failure_class not in ("runner_error", "cancelled"):
            reject()
    elif result.outcome == "rejected":
        if record.failure_class != "invalid_output" or len(starts) != 1:
            reject()
    elif result.outcome in ("failed", "cancelled"):
        if record.failure_class != ("runner_error" if result.outcome == "failed" else "cancelled"):
            reject()
    else:
        expected = {
            "accepted_recommendation": "final_recommendation",
            "information_required": "information_required", "human_handoff": "human_handoff",
        }[result.outcome]
        if record.execution_status != "completed" or record.terminal_outcome != expected:
            reject()
    if not events:
        if result is not None:
            reject()
        return
    llm = [e for e in trace.events if isinstance(e, FinishedEvent)
           and isinstance(e.details.operation, LlmOperation)]
    if request is None or len(llm) != 1 or len(starts) not in (1, 2):
        reject()
    assert request is not None
    candidate = InputRef(input_id="output-" + sha256(request.call_id.encode()).hexdigest(),
                         representation="structured_output")
    expected_operations = [ValidationOperation(
        kind="validation", validator_id="full-output-validator",
        validator_version=observed.bundle.validator_version, candidate=candidate,
    ), VerificationOperation(
        kind="verification", verifier_id=observed.bundle.assessor.implementation_id,
        verifier_version=observed.bundle.assessor.implementation_version, candidate=candidate,
    )]
    if [e.details.operation for e in starts] != expected_operations[:len(starts)]:
        reject()
    for event in events:
        if (event.actor != ComponentActor(kind="component", component_id="full-output-acceptance")
            or event.basis != llm[0].basis or event.parent_action_id is not None
            or event.retry_of_action_id is not None or event.sequence <= llm[0].sequence):
            reject()
    if any(e.details.source_links for e in starts):
        reject()
    if result is None:
        return  # Incomplete capture remains a failed observation, never acceptance.
    if len(finishes) != len(starts):
        reject()
    if len(starts) == 2 and finishes[0].sequence >= starts[1].sequence:
        reject()
    expected_results: list[ValidationResult | VerificationResult]
    if result.outcome == "rejected":
        expected_results = [ValidationResult(kind="validation", observation="available",
                                            verdict="invalid", finding_action_ids=())]
    else:
        expected_results = [ValidationResult(kind="validation", observation="available",
                                            verdict="valid", finding_action_ids=())]
        if result.verification is not None:
            verdict: Literal["supported", "unsupported", "uncertain"] = ("supported" if result.verification.all_supported else "unsupported"
                       if any(j.status == "unsupported" for j in result.verification.judgments)
                       else "uncertain")
            expected_results.append(VerificationResult(
                kind="verification", observation="available", verdict=verdict,
                finding_action_ids=(),
            ))
        else:
            if result.outcome not in ("failed", "cancelled"):
                reject()
            last = finishes[-1]
            cancelled = result.outcome == "cancelled"
            if (last.details.status != ("cancelled" if cancelled else "error")
                or not isinstance(last.details.result, UnavailableResult)
                or last.details.result.reason != ("cancelled" if cancelled else "operation-error")):
                reject()
            finishes = finishes[:-1]
            expected_results = expected_results[:len(finishes)]
    if [e.details.result for e in finishes] != expected_results or any(
        e.details.status != "succeeded" for e in finishes
    ):
        reject()
