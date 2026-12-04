"""Check a proposed final decision before the store can save it."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, StrictStr, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import AcceptanceResult, assess_full_output
from incident_platform.output.full_io import parse_full_output
from incident_platform.output.full_model import (
    ASSESSMENT_SUMMARY_CLAIM_ID,
    FullRecord,
    FullStructuredOutput,
)
from incident_platform.output.full_validator import (
    FullOutputContext,
    VerificationClaim,
    validate_full_output,
)
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    AssessorIdentity,
    acceptance_policy_hash,
    parse_acceptance_policy,
)
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonClaimCheck,
    assess_common_output,
)
from incident_platform.output.reference_output import CommonStructuredOutput
from incident_platform.output.reference_output_context import (
    CommonOutputContext,
    parse_common_output,
)
from incident_platform.output.verifier import ClaimAssessor, ClaimCheck
from incident_platform.sop.source_interfaces import SopEvaluationReader, SopSourceReader
from incident_platform.state.binding import StateHashRef, bind_incident_state
from incident_platform.state.final_state import (
    DECISION_ASSESSMENT,
    DecisionAssessmentKind,
    DecisionAssessmentRef,
    FinalDecision,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import CONFLICT_OPEN, IncidentState


class DecisionViolation(FullRecord):
    code: StrictStr
    loc: tuple[StrictStr | StrictInt, ...]
    message: StrictStr


class StateReviewRecord(FullRecord):
    kind: Literal[OutputKind.STATE]
    policy: AcceptancePolicyBundle
    context: FullOutputContext
    candidate: FullStructuredOutput
    output: FullStructuredOutput | None
    claim_checks: tuple[ClaimCheck, ...]

    @model_validator(mode="after")
    def _binding(self) -> Self:
        if (
            self.context.policy != self.policy.policy
            or self.context.handoff_decision_requested != self.policy.handoff_decision_requested
        ):
            raise ValueError("Use the output review rules saved with the decision.")
        return self


class SharedReviewRecord(FullRecord):
    kind: Literal[OutputKind.WITH_CONTEXT]
    context: CommonOutputContext
    candidate: CommonStructuredOutput
    output: CommonStructuredOutput | None
    claim_checks: tuple[CommonClaimCheck, ...]


class DecisionAssessment(FullRecord):
    """Record the original candidate, checks and output review."""

    schema_id: DecisionAssessmentKind
    assessment_id: StableId
    outcome: Literal["accepted_recommendation", "human_handoff"]
    observation: Annotated[StateReviewRecord | SharedReviewRecord, Field(discriminator="kind")]
    violations: tuple[DecisionViolation, ...]
    operator_decision_requested: StrictStr | None

    @model_validator(mode="after")
    def _check_final_state(self) -> Self:
        observed = self.observation
        context, candidate = observed.context, observed.candidate
        if (
            context.basis.kind != "state"
            or candidate.basis != context.basis
            or (candidate.run_id, candidate.incident_id) != (context.run_id, context.incident_id)
        ):
            raise ValueError("The assessment must use the same original incident state as the candidate.")
        if observed.output is not None and observed.output != candidate:
            raise ValueError("Accepted output must match the reply that passed validation.")
        if self.outcome == ACCEPTED_RECOMMENDATION and (
            observed.output is None
            or observed.output.recommended_decision != "recommend_action"
            or self.violations
            or not observed.claim_checks
            or any(j.status != CLAIM_SUPPORTED for j in observed.claim_checks)
            or len({j.claim_id for j in observed.claim_checks}) != len(observed.claim_checks)
            or {j.claim_id for j in observed.claim_checks} != _required_claim_ids(candidate)
        ):
            raise ValueError("recommendation requires validated output and supported claim checks")
        if (
            self.outcome == HUMAN_HANDOFF
            and observed.output is not None
            and observed.output.recommended_decision != HUMAN_HANDOFF
        ):
            raise ValueError("handoff cannot label a recommendation as accepted content")
        return self


def _required_claim_ids(candidate: FullStructuredOutput | CommonStructuredOutput) -> set[str]:
    return {
        ASSESSMENT_SUMMARY_CLAIM_ID,
        *(c.claim_id for c in candidate.assessment.claims),
        *(action.claim_id for action in candidate.proposed_actions),
    }


def load_decision_assessment(raw: str | bytes) -> DecisionAssessment:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise TypeError("The decision assessment must be a JSON object.")
    return DecisionAssessment.model_validate(document)


def decision_assessment_json_bytes(record: DecisionAssessment) -> bytes:
    # Keep claims and reviews in the order in which the checks ran.
    return write_stable_json(DecisionAssessment.model_validate(record).model_dump(mode="json"))


@dataclass(frozen=True)
class PreparedDecision:
    result: AcceptanceResult | CommonAcceptanceResult
    assessment: DecisionAssessment | None
    decision: FinalDecision | None


@dataclass(frozen=True)
class DecisionReviewSetup:
    bundle: AcceptancePolicyBundle
    assessor_identity: AssessorIdentity
    assessor: ClaimAssessor
    sources: SopSourceReader
    contexts: ContextService | None = None
    evaluations: SopEvaluationReader | None = None

    def checked(self) -> "DecisionReviewSetup":
        bundle = parse_acceptance_policy(self.bundle)
        identity = AssessorIdentity.model_validate(self.assessor_identity)
        if bundle.assessor.kind != "in_process" or acceptance_policy_hash(
            bundle.model_copy(update={"assessor": identity})
        ) != acceptance_policy_hash(bundle):
            raise ValueError("final adapter requires its exact installed in-process assessor")
        return DecisionReviewSetup(
            bundle, identity, self.assessor, self.sources, self.contexts, self.evaluations
        )


class _Recorder:
    def record(self, result: AcceptanceResult | CommonAcceptanceResult) -> None:
        # No durable retention is claimed; the returned preparation is uncommitted.
        self.result = result


def _material(claims: tuple[VerificationClaim, ...]) -> bytes:
    return write_stable_json(
        [
            {
                "claim_id": claim.claim_id,
                "statement": claim.statement,
                "original": claim.original.model_dump(mode="json"),
                "evidence": [v.model_dump(mode="json", exclude_unset=True) for v in claim.evidence],
                "sops": [v.model_dump(mode="json") for v in claim.sops],
                "contexts": [v.model_dump(mode="json") for v in claim.contexts],
            }
            for claim in claims
        ]
    )


class _SupervisedAssessor:
    def __init__(
        self,
        binding: DecisionReviewSetup,
        state: IncidentState,
        context: FullOutputContext,
        candidate: object,
    ) -> None:
        self.binding, self.state, self.context, self.candidate = binding, state, context, candidate

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        original = _material(claims)
        task = asyncio.ensure_future(self.binding.assessor.assess(claims))
        try:
            async with asyncio.timeout(self.binding.bundle.assessor_timeout_ms / 1000):
                result = await asyncio.shield(task)
        finally:
            _abandon(task)
        checked = validate_full_output(
            self.candidate,
            self.context,
            saved_state=self.state,
            source_reader=self.binding.sources,
            context_service=self.binding.contexts,
            evaluation_reader=self.binding.evaluations,
        )
        if (
            checked.output is None
            or _material(checked.claims) != original
            or _material(claims) != original
        ):
            raise ValueError("original acceptance source material changed during assessment")
        return result


def _prepare(
    state: IncidentState,
    result: AcceptanceResult | CommonAcceptanceResult,
    record: DecisionAssessment | None,
    decision_id: str,
    reason: str,
) -> PreparedDecision:
    if record is None:
        return PreparedDecision(result, None, None)
    if result.basis.kind != "state" or result.basis.state != bind_incident_state(state):
        raise ValueError("final result cannot rebase the original active State")
    reference = DecisionAssessmentRef(
        schema_id=record.schema_id,
        assessment_id=record.assessment_id,
        artifact_hash=StateHashRef(
            value=hash_bytes(decision_assessment_json_bytes(record)),
            hash_algorithm=SHA256_ALGORITHM,
            json_format=JSON_FORMAT_RFC8785,
        ),
    )
    decision = FinalDecision(
        decision_id=decision_id,
        basis=bind_incident_state(state),
        outcome=record.outcome,
        reason=reason,
        assessment=reference,
        unresolved_conflict_ids=tuple(
            sorted(c.conflict_id for c in state.conflicts if c.status == CONFLICT_OPEN)
        ),
        mandatory_missing_information_ids=tuple(
            sorted(m.missing_information_id for m in state.mandatory_missing_information)
        ),
        unverified_claim_ids=tuple(
            sorted(
                _required_claim_ids(record.observation.candidate)
                - (
                    set()
                    if record.violations
                    else {
                        j.claim_id for j in record.observation.claim_checks if j.status == CLAIM_SUPPORTED
                    }
                )
            )
        ),
    )
    return PreparedDecision(result, record, decision)


async def prepare_decision_with_state_review(
    candidate: object,
    state: IncidentState,
    context: FullOutputContext,
    *,
    binding: DecisionReviewSetup,
    assessment_id: str,
    decision_id: str,
    reason: str,
) -> PreparedDecision:
    active, ctx, installed = (
        parse_incident_state(copy_source_values(state)),
        FullOutputContext.model_validate(context),
        binding.checked(),
    )
    if ctx.basis.kind != "state" or ctx.basis.state != bind_incident_state(active):
        raise ValueError("final preparation requires the independently supplied active State")
    if (
        ctx.policy != installed.bundle.policy
        or ctx.handoff_decision_requested != installed.bundle.handoff_decision_requested
    ):
        raise ValueError("final context differs from installed policy")
    # Copy the proposal before the assessor or source reader can change it.
    proposed = copy_source_values(candidate)
    result = await assess_full_output(
        proposed,
        ctx,
        saved_state=active,
        source_reader=installed.sources,
        assessor=_SupervisedAssessor(installed, active, ctx, proposed),
        recorder=_Recorder(),
        context_service=installed.contexts,
        evaluation_reader=installed.evaluations,
    )
    record = None
    if result.outcome in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF}:
        record = DecisionAssessment.model_validate(
            {
                "schema_id": DECISION_ASSESSMENT,
                "assessment_id": assessment_id,
                "outcome": result.outcome,
                "observation": {
                    "kind": OutputKind.STATE,
                    "policy": installed.bundle,
                    "context": ctx,
                    "candidate": parse_full_output(
                        strict_json_loads(proposed)
                        if isinstance(proposed, str | bytes)
                        else proposed
                    ),
                    "output": result.output,
                    "claim_checks": ()
                    if result.verification is None
                    else result.verification.claim_checks,
                },
                "violations": [v.to_dict() for v in result.violations],
                "operator_decision_requested": result.operator_decision_requested,
            }
        )
    return _prepare(active, result, record, decision_id, reason)


async def prepare_final_decision_with_review(
    candidate: object,
    state: IncidentState,
    context: CommonOutputContext,
    *,
    binding: CommonAcceptanceBinding,
    assessment_id: str,
    decision_id: str,
    reason: str,
) -> PreparedDecision:
    active, ctx = (
        parse_incident_state(copy_source_values(state)),
        CommonOutputContext.model_validate(context),
    )
    if ctx.basis.kind != "state" or ctx.basis.state != bind_incident_state(active):
        raise ValueError("final preparation requires the independently supplied active State")
    proposed = copy_source_values(candidate)
    result = await assess_common_output(
        proposed, ctx, binding=binding, recorder=_Recorder(), saved_state=active
    )
    return prepare_decision_from_review_result(proposed, active, ctx, result,
        assessment_id=assessment_id, decision_id=decision_id, reason=reason)


def prepare_decision_from_review_result(
    proposed: object, active: IncidentState, ctx: CommonOutputContext,
    result: CommonAcceptanceResult, *, assessment_id: str, decision_id: str, reason: str,
) -> PreparedDecision:
    """Prepare a final decision from the output review already performed."""
    record = None
    if result.outcome in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF}:
        record = DecisionAssessment.model_validate(
            {
                "schema_id": DECISION_ASSESSMENT,
                "assessment_id": assessment_id,
                "outcome": result.outcome,
                "observation": {
                    "kind": OutputKind.WITH_CONTEXT,
                    "context": ctx,
                    "candidate": parse_common_output(proposed),
                    "output": result.output,
                    "claim_checks": ()
                    if result.verification is None
                    else result.verification.claim_checks,
                },
                "violations": [v.to_dict() for v in result.violations],
                "operator_decision_requested": result.operator_decision_requested,
            }
        )
    return _prepare(active, result, record, decision_id, reason)
