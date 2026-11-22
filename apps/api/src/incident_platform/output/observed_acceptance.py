"""Observation-only output4 acceptance with fresh supervised semantic assessment.

This callable is not a State commit or a native runner receipt. It preserves the
existing reject/uncertain/cancellation gates and exact old output3 readers.
"""

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal, Never, Protocol, get_args

import rfc8785
from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.port import _abandon
from incident_platform.output.observed_deadline_diagnostics import deadline_remaining_ms, verifier_budget
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.common_model import (
    CommonBasis,
    CommonDtCitation,
)
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.observed_context import (
    ObservedAcceptancePolicy,
    ObservedOutputContext,
    observed_policy_version,
)
from incident_platform.output.observed_model import ObservedSopCitation, ObservedStructuredOutput
from incident_platform.output.observed_validator import (
    ObservedSources,
    ObservedVerificationClaim,
    validate_observed_output,
)
from incident_platform.output.policy import AssessorIdentity
from incident_platform.output.verifier import judgment_scope_violations
from incident_platform.persistence.errors import PersistenceError

AcceptanceFailurePhase = Literal[
    "source-validation", "claim-material", "assessor", "judgment-validation", "source-revalidation",
]
VerifierValueReason = Literal[
    "verifier-request-projection", "verifier-call-scope", "verifier-claim-material",
    "verifier-model-identity", "verifier-settings", "verifier-response-basis",
    "verifier-settings-temperature-unreported", "verifier-settings-temperature-echo-mismatch",
    "verifier-settings-top-p-unreported", "verifier-settings-top-p-echo-mismatch",
    "verifier-settings-max-output-tokens-unreported", "verifier-settings-max-output-tokens-echo-mismatch",
    "verifier-settings-seed-unreported", "verifier-settings-seed-echo-mismatch",
    "verifier-judgment-claim-scope", "verifier-judgment-reference-scope",
    "verifier-supported-without-source",
]
_VERIFIER_VALUE_REASONS = frozenset(get_args(VerifierValueReason))


class ObservedVerifierValueError(ValueError):
    """A verifier ValueError with an optional, fixed operational reason."""

    def __init__(self, reason: VerifierValueReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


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
    """Scope sanitized operational telemetry without modifying retained results."""
    token = _failure_observer.set(observer)
    try:
        yield
    finally:
        _failure_observer.reset(token)


def _failure_kind(error: Exception) -> AcceptanceFailureKind:
    if isinstance(error, TimeoutError):
        return "timeout"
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


class ObservedJudgment(FullRecord):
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
    judgments: tuple[ObservedJudgment, ...]
    violations: tuple[ContractViolation, ...]

    @property
    def all_supported(self) -> bool:
        return (
            bool(self.judgments)
            and not self.violations
            and all(j.status == "supported" for j in self.judgments)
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
        return self.outcome == "accepted_recommendation"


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
        if rfc8785.dumps(bundle.assessor.model_dump(mode="json")) != rfc8785.dumps(
            identity.model_dump(mode="json")
        ):
            raise ValueError("installed assessor differs from frozen effective policy")
        return ObservedAcceptanceBinding(bundle, identity, self.assessor, self.sources)


def _claim_material(claims: tuple[ObservedVerificationClaim, ...]) -> bytes:
    """Typed canonical material pin; neither digest nor stored verdict is authority."""
    return rfc8785.dumps(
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
    """No stored verdict, hash, or candidate status grants acceptance.

    In-process callable only: model-assisted call accounting and runner/archive
    wire integration remain separate. Recording failure propagates, never success.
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
                "rejected", ctx.basis, None, checked.violations, None, decision
            )
        else:
            phase = "claim-material"
            material = _claim_material(checked.claims)
            candidate_wire = rfc8785.dumps(checked.output.model_dump(mode="json"))
            # Shield the independently bounded task; late/cancellation-swallowing
            # assessor responses can never turn a cancelled supervisor into success.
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
            phase = "judgment-validation"
            try:
                judgments = TypeAdapter(tuple[ObservedJudgment, ...]).validate_python(
                    source_snapshot(raw)
                )
                verification = ObservedVerification(
                    judgments, judgment_scope_violations(checked.claims, judgments)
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
                    "rejected", ctx.basis, None, current.violations, verification, decision
                )
            elif (
                _claim_material(current.claims) != material
                or _claim_material(checked.claims) != material
                or rfc8785.dumps(current.output.model_dump(mode="json")) != candidate_wire
            ):
                result = ObservedAcceptanceResult(
                    "rejected",
                    ctx.basis,
                    None,
                    (
                        ContractViolation(
                            "ASSESSMENT_SOURCE_DRIFT",
                            (),
                            "source material changed during independent assessment",
                        ),
                    ),
                    verification,
                    decision,
                )
            elif not verification.all_supported:
                result = ObservedAcceptanceResult(
                    "human_handoff",
                    ctx.basis,
                    None,
                    verification.violations,
                    verification,
                    decision,
                )
            else:
                outcomes: dict[str, AcceptanceOutcome] = {
                    "recommend_action": "accepted_recommendation",
                    "request_information": "information_required",
                    "human_handoff": "human_handoff",
                }
                outcome = outcomes[checked.output.recommended_decision]
                result = ObservedAcceptanceResult(
                    outcome,
                    ctx.basis,
                    checked.output,
                    (),
                    verification,
                    checked.output.terminal.operator_decision_requested,
                )
    except asyncio.CancelledError as cancelled:
        try:
            recorder.record(
                ObservedAcceptanceResult("cancelled", ctx.basis, None, (), None, decision)
            )
        except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve original cancellation
            cancelled.add_note("common acceptance cancellation recording failed")
        raise
    except Exception as error:  # noqa: BLE001 - independently installed dependencies cannot leak or accept
        supervisor_timeout = (phase == "assessor" and isinstance(error, TimeoutError)
                              and assessor_deadline is not None and assessor_deadline.expired())
        observer = _failure_observer.get()
        if observer is not None:
            # A diagnostic sink cannot change the acceptance result.
            with suppress(Exception):
                reason = _failure_kind(error)
                if supervisor_timeout:
                    reason = "assessor-supervisor-timeout"
                observer(phase, reason)
        if supervisor_timeout and on_assessor_timeout is not None:
            assert assessor_task is not None
            # The installed attempt owner may classify only its own cancelled
            # dispatch. A timeout is not an acceptance observation.
            await on_assessor_timeout(assessor_task)
        result = ObservedAcceptanceResult(
            "failed",
            ctx.basis,
            None,
            (
                ContractViolation(
                    "ACCEPTANCE_DEPENDENCY_FAILURE",
                    (),
                    "application source or independent assessor failed",
                ),
            ),
            None,
            decision,
        )
    recorder.record(result)
    return result
