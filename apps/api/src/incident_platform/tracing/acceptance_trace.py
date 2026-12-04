"""Check that the saved acceptance result matches the trace."""

from typing import Literal

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_records import RawAndStateRunRecord
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    RUN_FAILURE_CANCELLED,
    TraceRecord,
)
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.output.full_acceptance import FullAttemptAcceptance
from incident_platform.output.policy import acceptance_policy_hash
from incident_platform.output.validator import INVALID_OUTPUT_FAILURE_CLASS
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    TRACE_VERDICT_SUPPORTED,
    TRACE_VERDICT_UNCERTAIN,
    TRACE_VERDICT_UNSUPPORTED,
    ComponentActor,
    FinishedEvent,
    InputRef,
    LlmOperation,
    RawAndStateTrace,
    StartedEvent,
    UnavailableResult,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)


def check_acceptance_trace(
    record: RawAndStateRunRecord, execution: TraceRecord, trace: RawAndStateTrace,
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
        if record.execution_status == RUN_COMPLETED:
            reject()
        if record.failure_class == INVALID_OUTPUT_FAILURE_CLASS and (
            execution.calls and execution.calls[0].completion_text is not None
        ):
            reject()
        if events and record.failure_class not in ("runner_error", RUN_FAILURE_CANCELLED):
            reject()
    elif result.outcome == ACCEPTANCE_REJECTED:
        if record.failure_class != INVALID_OUTPUT_FAILURE_CLASS or len(starts) != 1:
            reject()
    elif result.outcome in (ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED):
        if record.failure_class != ("runner_error" if result.outcome == ACCEPTANCE_FAILED else RUN_FAILURE_CANCELLED):
            reject()
    else:
        expected = {
            ACCEPTED_RECOMMENDATION: FINAL_RECOMMENDATION,
            INFORMATION_REQUIRED: INFORMATION_REQUIRED, HUMAN_HANDOFF: HUMAN_HANDOFF,
        }[result.outcome]
        if record.execution_status != RUN_COMPLETED or record.final_outcome != expected:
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
    candidate = InputRef(input_id="output-" + hash_bytes(request.call_id.encode()),
                         representation="structured_output")
    expected_operations = [ValidationOperation(
        kind="validation", validator_id="full-output-validator",
        validator_settings_hash=acceptance_policy_hash(observed.bundle), candidate=candidate,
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
        return  # Keep the failed result when the check did not finish.
    if len(finishes) != len(starts):
        reject()
    if len(starts) == 2 and finishes[0].sequence >= starts[1].sequence:
        reject()
    expected_results: list[ValidationResult | VerificationResult]
    if result.outcome == ACCEPTANCE_REJECTED:
        expected_results = [ValidationResult(kind="validation", observation="available",
                                            verdict="invalid", finding_action_ids=())]
    else:
        expected_results = [ValidationResult(kind="validation", observation="available",
                                            verdict="valid", finding_action_ids=())]
        if result.verification is not None:
            verdict: Literal["supported", "unsupported", "uncertain"] = (TRACE_VERDICT_SUPPORTED if result.verification.all_supported else TRACE_VERDICT_UNSUPPORTED
                       if any(j.status == TRACE_VERDICT_UNSUPPORTED for j in result.verification.claim_checks)
                       else TRACE_VERDICT_UNCERTAIN)
            expected_results.append(VerificationResult(
                kind="verification", observation="available", verdict=verdict,
                finding_action_ids=(),
            ))
        else:
            if result.outcome not in (ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED):
                reject()
            last = finishes[-1]
            cancelled = result.outcome == ACCEPTANCE_CANCELLED
            if (last.details.status != (TRACE_ACTION_CANCELLED if cancelled else TRACE_ACTION_ERROR)
                or not isinstance(last.details.result, UnavailableResult)
                or last.details.result.reason != (TRACE_CANCELLED_REASON if cancelled else "operation-error")):
                reject()
            finishes = finishes[:-1]
            expected_results = expected_results[:len(finishes)]
    if [e.details.result for e in finishes] != expected_results or any(
        e.details.status != TRACE_ACTION_SUCCEEDED for e in finishes
    ):
        reject()
