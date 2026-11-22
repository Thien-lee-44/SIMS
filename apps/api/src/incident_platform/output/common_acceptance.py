"""Callable output3 acceptance with independently supervised semantic assessment."""

import asyncio
from dataclasses import dataclass
from typing import Literal, Protocol

import rfc8785
from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.common_context import (
    CommonAcceptancePolicy,
    CommonOutputContext,
    common_policy_version,
    parse_common_policy,
)
from incident_platform.output.common_model import (
    CommonBasis,
    CommonDtCitation,
    CommonSopCitation,
    CommonStructuredOutput,
)
from incident_platform.output.common_validator import (
    CommonSources,
    CommonVerificationClaim,
    validate_common_output,
)
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.policy import AssessorIdentity
from incident_platform.output.verifier import judgment_scope_violations


class CommonJudgment(FullRecord):
    claim_id: StableId
    status: Literal["supported", "unsupported", "uncertain"]
    reason: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: tuple[CommonSopCitation, ...]
    digital_twin_refs: tuple[CommonDtCitation, ...]


class CommonAssessor(Protocol):
    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object: ...


@dataclass(frozen=True)
class CommonVerification:
    judgments: tuple[CommonJudgment, ...]
    violations: tuple[ContractViolation, ...]

    @property
    def all_supported(self) -> bool:
        return (
            bool(self.judgments)
            and not self.violations
            and all(j.status == "supported" for j in self.judgments)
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
        return self.outcome == "accepted_recommendation"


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
        if rfc8785.dumps(bundle.assessor.model_dump(mode="json")) != rfc8785.dumps(
            identity.model_dump(mode="json")
        ):
            raise ValueError("installed assessor differs from frozen effective policy")
        return CommonAcceptanceBinding(bundle, identity, self.assessor, self.sources)


def _claim_material(claims: tuple[CommonVerificationClaim, ...]) -> bytes:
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


def _source_installation(sources: CommonSources) -> tuple[object, ...]:
    owners: list[object] = [
        sources.raw_evidence,
        sources.raw_sop,
        sources.raw_context,
        sources.state_sources,
        sources.state_evaluation_owner,
        sources.state_context,
    ]
    if sources.raw_sop is not None:
        owners.extend((sources.raw_sop.evidence, sources.raw_sop.sources, sources.raw_sop.contexts))
    contexts = [sources.raw_context]
    if sources.raw_sop is not None:
        contexts.append(sources.raw_sop.contexts)
    for context in contexts:
        if context is not None:
            owners.extend((context.evidence, context.sources, context.policy))
    return tuple(owners)


async def assess_common_output(
    candidate: object,
    context: CommonOutputContext,
    *,
    binding: CommonAcceptanceBinding,
    recorder: CommonRecorder,
    retained_state: object | None = None,
) -> CommonAcceptanceResult:
    """No stored verdict, hash, or candidate status grants acceptance.

    In-process callable only: model-assisted call accounting and runner/archive
    wire integration remain separate. Recording failure propagates, never success.
    """
    installed = binding.checked()
    ctx = CommonOutputContext.model_validate(context)
    if common_policy_version(ctx.bundle) != common_policy_version(installed.bundle):
        raise ValueError("application context differs from installed policy")
    owners = _source_installation(installed.sources)

    def guard() -> None:
        current = _source_installation(installed.sources)
        if len(current) != len(owners) or any(
            a is not b for a, b in zip(current, owners, strict=True)
        ):
            raise ValueError("installed source owners changed during acceptance")

    decision = ctx.bundle.handoff_decision_requested
    try:
        checked = validate_common_output(
            candidate, ctx, sources=installed.sources, retained_state=retained_state
        )
        guard()
        if checked.output is None:
            result = CommonAcceptanceResult(
                "rejected", ctx.basis, None, checked.violations, None, decision
            )
        else:
            material = _claim_material(checked.claims)
            # Shield the independently bounded task; late/cancellation-swallowing
            # assessor responses can never turn a cancelled supervisor into success.
            task = asyncio.ensure_future(installed.assessor.assess(checked.claims))
            try:
                async with asyncio.timeout(ctx.bundle.assessor_timeout_ms / 1000):
                    raw = await asyncio.shield(task)
            finally:
                _abandon(task)
            try:
                judgments = TypeAdapter(tuple[CommonJudgment, ...]).validate_python(
                    source_snapshot(raw)
                )
                verification = CommonVerification(
                    judgments, judgment_scope_violations(checked.claims, judgments)
                )
            except ValidationError as exc:
                verification = CommonVerification((), tuple(violations_from_pydantic(exc)))
            # Re-read current independent source authority after awaited assessment.
            # This is validation work, never a second semantic/model call.
            guard()
            current = validate_common_output(
                checked.output, ctx, sources=installed.sources, retained_state=retained_state
            )
            guard()
            if current.output is None:
                result = CommonAcceptanceResult(
                    "rejected", ctx.basis, None, current.violations, verification, decision
                )
            elif (
                _claim_material(current.claims) != material
                or _claim_material(checked.claims) != material
            ):
                result = CommonAcceptanceResult(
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
                result = CommonAcceptanceResult(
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
                result = CommonAcceptanceResult(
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
                CommonAcceptanceResult("cancelled", ctx.basis, None, (), None, decision)
            )
        except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve original cancellation
            cancelled.add_note("common acceptance cancellation recording failed")
        raise
    except Exception:  # noqa: BLE001 - independently installed dependencies cannot leak or accept
        result = CommonAcceptanceResult(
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
