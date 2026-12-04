"""Check the saved source reads and ask a separate verifier about the claims."""

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, Literal, Never, Protocol, get_args

from pydantic import TypeAdapter, ValidationError

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.reply_check_codes import (
    ACCEPTANCE_DEPENDENCY_FAILURE,
    ASSESSMENT_SOURCE_DRIFT,
)
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
    AcceptanceOutcome,
)
from incident_platform.output.check_source_read_proofs import (
    ObservedSources,
    ObservedVerificationClaim,
    validate_observed_output,
)
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.output_with_source_findings import (
    ObservedSopCitation,
    ObservedStructuredOutput,
)
from incident_platform.output.policy import AssessorIdentity
from incident_platform.output.reference_output import (
    CommonBasis,
    CommonDtCitation,
)
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    ObservedOutputContext,
    observed_policy_version,
)
from incident_platform.output.verifier import claim_check_scope_violations
from incident_platform.output.verifier_timing import deadline_remaining_ms, verifier_budget
from incident_platform.persistence.errors import PersistenceError
from incident_platform.tracing.run_logs import (
    LOG_CODE_CHECK_FAILED,
    LOG_EVENT_OUTPUT_REJECTED,
    LOG_FAILED,
    write_run_log,
)

AcceptanceFailurePhase = Literal[
    "source-validation", "claim-material", "assessor", "claim_check-validation", "source-revalidation",
]
VerifierValueReason = Literal[
    "verifier-input-mismatch", "verifier-call-scope", "verifier-claim-material",
    "verifier-model-identity", "verifier-settings", "verifier-response-basis",
    "verifier-settings-temperature-unreported", "verifier-settings-temperature-echo-mismatch",
    "verifier-settings-top-p-unreported", "verifier-settings-top-p-echo-mismatch",
    "verifier-settings-max-output-tokens-unreported", "verifier-settings-max-output-tokens-echo-mismatch",
    "verifier-settings-seed-unreported", "verifier-settings-seed-echo-mismatch",
    "verifier_claim_scope_mismatch", "verifier_reference_scope_mismatch",
    "verifier-supported-without-source",
]
_VERIFIER_VALUE_REASONS = frozenset(get_args(VerifierValueReason))


class ObservedVerifierValueError(ValueError):
    """A verifier ValueError with an optional, fixed operational reason."""

    def __init__(self, reason: VerifierValueReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


OUTPUT_CHECK_TIMED_OUT: Final = "timeout"


AcceptanceFailureKind = Literal[
    "timeout", "assessor-supervisor-timeout", "persistence", "json", "artifact",
    "validation", "value", "type", "unclassified",
] | VerifierValueReason
AcceptanceFailureObserver = Callable[[AcceptanceFailurePhase, AcceptanceFailureKind], None]
_failure_observer: ContextVar[AcceptanceFailureObserver | None] = ContextVar(
    "observed_acceptance_failure_observer", default=None,
)


@contextmanager
def observe_acceptance_failures(observer: AcceptanceFailureObserver) -> Iterator[None]:
    """Limit operational logs to the checked fields for this run."""
    token = _failure_observer.set(observer)
    try:
        yield
    finally:
        _failure_observer.reset(token)


def _failure_kind(error: Exception) -> AcceptanceFailureKind:
    if isinstance(error, TimeoutError):
        return OUTPUT_CHECK_TIMED_OUT
    if isinstance(error, PersistenceError):
        return "persistence"
    if isinstance(error, InvalidJsonError):
        return "json"
    if isinstance(error, ArtifactRejectedError):
        return "artifact"
    if isinstance(error, ValidationError):
        return "validation"
    if isinstance(error, TypeError):
        return "type"
    if isinstance(error, ObservedVerifierValueError) and error.reason in _VERIFIER_VALUE_REASONS:
        return error.reason
    if isinstance(error, ValueError):
        return "value"
    return "unclassified"


class ObservedClaimCheck(FullRecord):
    claim_id: StableId
    status: Literal["supported", "unsupported", "uncertain"]
    reason: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: tuple[ObservedSopCitation, ...]
    digital_twin_refs: tuple[CommonDtCitation, ...]


class ObservedAssessor(Protocol):
    async def assess(self, claims: tuple[ObservedVerificationClaim, ...]) -> object: ...


@dataclass(frozen=True)
class ObservedVerification:
    claim_checks: tuple[ObservedClaimCheck, ...]
    violations: tuple[ContractViolation, ...]

    @property
    def all_supported(self) -> bool:
        return (
            bool(self.claim_checks)
            and not self.violations
            and all(j.status == CLAIM_SUPPORTED for j in self.claim_checks)
        )


@dataclass(frozen=True)
class ObservedAcceptanceResult:
    outcome: AcceptanceOutcome
    basis: CommonBasis
    output: ObservedStructuredOutput | None
    violations: tuple[ContractViolation, ...]
    verification: ObservedVerification | None
    operator_decision_requested: str | None

    @property
    def is_accepted(self) -> bool:
        return self.outcome == ACCEPTED_RECOMMENDATION


class ObservedRecorder(Protocol):
    def record(self, result: ObservedAcceptanceResult) -> None: ...


@dataclass(frozen=True)
class ObservedAcceptanceBinding:
    bundle: ObservedAcceptancePolicy
    assessor_identity: AssessorIdentity
    assessor: ObservedAssessor
    sources: ObservedSources

    def checked(self) -> "ObservedAcceptanceBinding":
        bundle = ObservedAcceptancePolicy.model_validate(self.bundle)
        identity = AssessorIdentity.model_validate(self.assessor_identity)
        if write_stable_json(bundle.assessor.model_dump(mode="json")) != write_stable_json(
            identity.model_dump(mode="json")
        ):
            raise ValueError("The installed verifier does not match the output check rules for this run.")
        return ObservedAcceptanceBinding(bundle, identity, self.assessor, self.sources)


def _claim_material(claims: tuple[ObservedVerificationClaim, ...]) -> bytes:
    """Write each checked claim and its sources as stable JSON."""
    return write_stable_json(
        [
            {
                "claim_id": claim.claim_id,
                "statement": claim.statement,
                "original": claim.original.model_dump(mode="json"),
                "evidence": [record.model_dump(mode="json") for record in claim.evidence],
                "sops": [record.model_dump(mode="json") for record in claim.sops],
                "contexts": [record.model_dump(mode="json") for record in claim.contexts],
            }
            for claim in claims
        ]
    )


async def assess_observed_output(
    candidate: object,
    context: ObservedOutputContext,
    *,
    binding: ObservedAcceptanceBinding,
    recorder: ObservedRecorder,
    on_assessor_timeout: Callable[[asyncio.Future[object]], Awaitable[Never]] | None = None,
) -> ObservedAcceptanceResult:
    """Check the reply with the installed policy and the recorded source reads.

    Record the result through the supplied recorder. Let a recording failure
    reach the caller.
    """
    installed = binding.checked()
    ctx = ObservedOutputContext.model_validate(context)
    if observed_policy_version(ctx.bundle) != observed_policy_version(installed.bundle):
        raise ValueError("application context differs from installed policy")
    decision = ctx.bundle.handoff_decision_requested
    phase: AcceptanceFailurePhase = "source-validation"
    assessor_deadline: asyncio.Timeout | None = None
    assessor_task: asyncio.Future[object] | None = None
    try:
        checked = await validate_observed_output(
            candidate, ctx, sources=installed.sources
        )
        if checked.output is None:
            result = ObservedAcceptanceResult(
                ACCEPTANCE_REJECTED, ctx.basis, None, checked.violations, None, decision
            )
        else:
            phase = "claim-material"
            material = _claim_material(checked.claims)
            candidate_wire = write_stable_json(checked.output.model_dump(mode="json"))
            # Keep the assessor separate from the caller. A reply after a timeout or cancellation is too late.
            phase = "assessor"
            assessor_task = asyncio.ensure_future(installed.assessor.assess(checked.claims))
            try:
                assessor_deadline = asyncio.timeout(ctx.bundle.assessor_timeout_ms / 1000)
                async with assessor_deadline:
                    verifier_budget("assessor_supervisor_armed", remaining_ms=deadline_remaining_ms(assessor_deadline))
                    raw = await asyncio.shield(assessor_task)
            finally:
                task_done = assessor_task.done()
                _abandon(assessor_task)
                verifier_budget(
                    "assessor_supervisor_exited",
                    deadline_expired=assessor_deadline is not None and assessor_deadline.expired(),
                    remaining_ms=deadline_remaining_ms(assessor_deadline),
                    task_done_before_cleanup=task_done,
                    cancellation_requested=not task_done,
                )
            phase = "claim_check-validation"
            try:
                claim_checks = TypeAdapter(tuple[ObservedClaimCheck, ...]).validate_python(
                    copy_source_values(raw)
                )
                verification = ObservedVerification(
                    claim_checks, claim_check_scope_violations(checked.claims, claim_checks)
                )
            except ValidationError as exc:
                verification = ObservedVerification((), tuple(violations_from_pydantic(exc)))
            # Re-read current independent source authority after awaited assessment.
            # This is validation work, never a second semantic/model call.
            phase = "source-revalidation"
            current = await validate_observed_output(
                checked.output, ctx, sources=installed.sources
            )
            if current.output is None:
                result = ObservedAcceptanceResult(
                    ACCEPTANCE_REJECTED, ctx.basis, None, current.violations, verification, decision
                )
            elif (
                _claim_material(current.claims) != material
                or _claim_material(checked.claims) != material
                or write_stable_json(current.output.model_dump(mode="json")) != candidate_wire
            ):
                result = ObservedAcceptanceResult(
                    ACCEPTANCE_REJECTED,
                    ctx.basis,
                    None,
                    (
                        ContractViolation(
                            ASSESSMENT_SOURCE_DRIFT,
                            (),
                            "source material changed during independent assessment",
                        ),
                    ),
                    verification,
                    decision,
                )
            elif not verification.all_supported:
                result = ObservedAcceptanceResult(
                    HUMAN_HANDOFF,
                    ctx.basis,
                    None,
                    verification.violations,
                    verification,
                    decision,
                )
            else:
                outcomes: dict[str, AcceptanceOutcome] = {
                    "recommend_action": ACCEPTED_RECOMMENDATION,
                    "request_information": INFORMATION_REQUIRED,
                    HUMAN_HANDOFF: HUMAN_HANDOFF,
                }
                outcome = outcomes[checked.output.recommended_decision]
                result = ObservedAcceptanceResult(
                    outcome,
                    ctx.basis,
                    checked.output,
                    (),
                    verification,
                    checked.output.outcome.operator_decision_requested,
                )
    except asyncio.CancelledError as cancelled:
        try:
            recorder.record(
                ObservedAcceptanceResult(ACCEPTANCE_CANCELLED, ctx.basis, None, (), None, decision)
            )
        # Let the cancellation reach the caller if recording it fails.
        except (Exception, asyncio.CancelledError):  # noqa: BLE001
            cancelled.add_note("common acceptance cancellation recording failed")
        raise
    # Fail the output check without exposing details from the installed service.
    except Exception as error:  # noqa: BLE001
        supervisor_timeout = (phase == "assessor" and isinstance(error, TimeoutError)
                              and assessor_deadline is not None and assessor_deadline.expired())
        observer = _failure_observer.get()
        if observer is not None:
            # A log failure must leave the output check result intact.
            with suppress(Exception):
                reason = _failure_kind(error)
                if supervisor_timeout:
                    reason = "assessor-supervisor-timeout"
                observer(phase, reason)
        if supervisor_timeout and on_assessor_timeout is not None:
            assert assessor_task is not None
            # The callback receives the exact assessment task that timed out.
            await on_assessor_timeout(assessor_task)
        result = ObservedAcceptanceResult(
            ACCEPTANCE_FAILED,
            ctx.basis,
            None,
            (
                ContractViolation(
                    ACCEPTANCE_DEPENDENCY_FAILURE,
                    (),
                    "application source or independent assessor failed",
                ),
            ),
            None,
            decision,
        )
    recorder.record(result)
    if result.outcome == ACCEPTANCE_REJECTED:
        write_run_log(
            LOG_EVENT_OUTPUT_REJECTED, code=LOG_CODE_CHECK_FAILED, result=LOG_FAILED,
            item_count=len(result.violations),
            state_version=ctx.basis.state.state_version if ctx.basis.kind == "state" else None,
        )
    return result
