"""Check output references and call an independent assessor before accepting it."""

import asyncio
from dataclasses import dataclass
from typing import Protocol

from pydantic import TypeAdapter, ValidationError

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED, ClaimVerdict
from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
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
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
    AcceptanceOutcome,
)
from incident_platform.output.check_output_references import (
    CommonSources,
    CommonVerificationClaim,
    validate_common_output,
)
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.policy import AssessorIdentity
from incident_platform.output.reference_output import (
    CommonBasis,
    CommonDtCitation,
    CommonSopCitation,
    CommonStructuredOutput,
)
from incident_platform.output.reference_output_context import (
    CommonAcceptancePolicy,
    CommonOutputContext,
    common_policy_hash,
    parse_common_policy,
)
from incident_platform.output.verifier import claim_check_scope_violations


class CommonClaimCheck(FullRecord):
    claim_id: StableId
    status: ClaimVerdict
    reason: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: tuple[CommonSopCitation, ...]
    digital_twin_refs: tuple[CommonDtCitation, ...]


class CommonAssessor(Protocol):
    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object: ...


@dataclass(frozen=True)
class CommonVerification:
    claim_checks: tuple[CommonClaimCheck, ...]
    violations: tuple[ContractViolation, ...]

    @property
    def all_supported(self) -> bool:
        return (
            bool(self.claim_checks)
            and not self.violations
            and all(j.status == CLAIM_SUPPORTED for j in self.claim_checks)
        )


@dataclass(frozen=True)
class CommonAcceptanceResult:
    outcome: AcceptanceOutcome
    basis: CommonBasis
    output: CommonStructuredOutput | None
    violations: tuple[ContractViolation, ...]
    verification: CommonVerification | None
    operator_decision_requested: str | None

    @property
    def is_accepted(self) -> bool:
        return self.outcome == ACCEPTED_RECOMMENDATION


class CommonRecorder(Protocol):
    def record(self, result: CommonAcceptanceResult) -> None: ...


@dataclass(frozen=True)
class CommonAcceptanceBinding:
    bundle: CommonAcceptancePolicy
    assessor_identity: AssessorIdentity
    assessor: CommonAssessor
    sources: CommonSources

    def checked(self) -> "CommonAcceptanceBinding":
        bundle = parse_common_policy(self.bundle)
        identity = AssessorIdentity.model_validate(self.assessor_identity)
        if write_stable_json(bundle.assessor.model_dump(mode="json")) != write_stable_json(
            identity.model_dump(mode="json")
        ):
            raise ValueError("The installed verifier does not match the output check rules for this run.")
        return CommonAcceptanceBinding(bundle, identity, self.assessor, self.sources)


def _claim_material(claims: tuple[CommonVerificationClaim, ...]) -> bytes:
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


def _source_installation(sources: CommonSources) -> tuple[object, ...]:
    source_services: list[object] = [
        sources.raw_evidence,
        sources.raw_sop,
        sources.raw_context,
        sources.state_sources,
        sources.state_evaluation_reader,
        sources.state_context,
    ]
    if sources.raw_sop is not None:
        source_services.extend((sources.raw_sop.evidence, sources.raw_sop.sources, sources.raw_sop.contexts))
    contexts = [sources.raw_context]
    if sources.raw_sop is not None:
        contexts.append(sources.raw_sop.contexts)
    for context in contexts:
        if context is not None:
            source_services.extend((context.evidence, context.sources, context.policy))
    return tuple(source_services)


async def assess_common_output(
    candidate: object,
    context: CommonOutputContext,
    *,
    binding: CommonAcceptanceBinding,
    recorder: CommonRecorder,
    saved_state: object | None = None,
) -> CommonAcceptanceResult:
    """Check a reply against the app's installed policy and source records.

    Record the result through the supplied recorder. Let a recording failure
    reach the caller.
    """
    installed = binding.checked()
    ctx = CommonOutputContext.model_validate(context)
    if common_policy_hash(ctx.bundle) != common_policy_hash(installed.bundle):
        raise ValueError("application context differs from installed policy")
    source_services = _source_installation(installed.sources)

    def guard() -> None:
        current = _source_installation(installed.sources)
        if len(current) != len(source_services) or any(
            a is not b for a, b in zip(current, source_services, strict=True)
        ):
            raise ValueError("The installed source readers changed during the output check.")

    decision = ctx.bundle.handoff_decision_requested
    try:
        checked = validate_common_output(
            candidate, ctx, sources=installed.sources, saved_state=saved_state
        )
        guard()
        if checked.output is None:
            result = CommonAcceptanceResult(
                ACCEPTANCE_REJECTED, ctx.basis, None, checked.violations, None, decision
            )
        else:
            material = _claim_material(checked.claims)
            # Keep the assessor separate from the caller. A reply after a timeout or cancellation is too late.
            task = asyncio.ensure_future(installed.assessor.assess(checked.claims))
            try:
                async with asyncio.timeout(ctx.bundle.assessor_timeout_ms / 1000):
                    raw = await asyncio.shield(task)
            finally:
                _abandon(task)
            try:
                claim_checks = TypeAdapter(tuple[CommonClaimCheck, ...]).validate_python(
                    copy_source_values(raw)
                )
                verification = CommonVerification(
                    claim_checks, claim_check_scope_violations(checked.claims, claim_checks)
                )
            except ValidationError as exc:
                verification = CommonVerification((), tuple(violations_from_pydantic(exc)))
            # Re-read current independent source authority after awaited assessment.
            # This is validation work, never a second semantic/model call.
            guard()
            current = validate_common_output(
                checked.output, ctx, sources=installed.sources, saved_state=saved_state
            )
            guard()
            if current.output is None:
                result = CommonAcceptanceResult(
                    ACCEPTANCE_REJECTED, ctx.basis, None, current.violations, verification, decision
                )
            elif (
                _claim_material(current.claims) != material
                or _claim_material(checked.claims) != material
            ):
                result = CommonAcceptanceResult(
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
                result = CommonAcceptanceResult(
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
                result = CommonAcceptanceResult(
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
                CommonAcceptanceResult(ACCEPTANCE_CANCELLED, ctx.basis, None, (), None, decision)
            )
        # Let the cancellation reach the caller if recording it fails.
        except (Exception, asyncio.CancelledError):  # noqa: BLE001
            cancelled.add_note("common acceptance cancellation recording failed")
        raise
    # Fail the output check without exposing details from the installed service.
    except Exception:  # noqa: BLE001
        result = CommonAcceptanceResult(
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
    return result
