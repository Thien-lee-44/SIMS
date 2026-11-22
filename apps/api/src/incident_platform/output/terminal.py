"""Fresh output2/output3 terminal proposals, without a canonical commit or authority grant."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import Field, StrictInt, StrictStr, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import AcceptanceResult, assess_full_output
from incident_platform.output.common_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonJudgment,
    assess_common_output,
)
from incident_platform.output.common_context import CommonOutputContext, parse_common_output
from incident_platform.output.common_model import CommonStructuredOutput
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
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    AssessorIdentity,
    acceptance_policy_version,
    parse_acceptance_policy,
)
from incident_platform.output.verifier import ClaimAssessor, ClaimJudgment
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader
from incident_platform.state.binding import StateHashRef, bind_incident_state
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.terminal import AssessmentReference, TerminalDecision


class TerminalViolation(FullRecord):
    code: StrictStr
    loc: tuple[StrictStr | StrictInt, ...]
    message: StrictStr


class Output2Assessment(FullRecord):
    kind: Literal["output2"]
    policy: AcceptancePolicyBundle
    context: FullOutputContext
    candidate: FullStructuredOutput
    output: FullStructuredOutput | None
    judgments: tuple[ClaimJudgment, ...]

    @model_validator(mode="after")
    def _binding(self) -> Self:
        if (
            self.context.policy != self.policy.policy
            or self.context.handoff_decision_requested != self.policy.handoff_decision_requested
        ):
            raise ValueError("output2 context must use the recorded policy")
        return self


class Output3Assessment(FullRecord):
    kind: Literal["output3"]
    context: CommonOutputContext
    candidate: CommonStructuredOutput
    output: CommonStructuredOutput | None
    judgments: tuple[CommonJudgment, ...]


class TerminalAssessment(FullRecord):
    """Exact original acceptance observations; inspection never authenticates them."""

    schema_id: Literal["terminal_assessment"]
    schema_version: Literal["1.0.0"]
    assessment_id: StableId
    outcome: Literal["accepted_recommendation", "human_handoff"]
    observation: Annotated[Output2Assessment | Output3Assessment, Field(discriminator="kind")]
    violations: tuple[TerminalViolation, ...]
    operator_decision_requested: StrictStr | None

    @model_validator(mode="after")
    def _state_terminal(self) -> Self:
        observed = self.observation
        context, candidate = observed.context, observed.candidate
        if (
            context.basis.kind != "state"
            or candidate.basis != context.basis
            or (candidate.run_id, candidate.incident_id) != (context.run_id, context.incident_id)
        ):
            raise ValueError("terminal assessment requires one exact original State basis")
        if observed.output is not None and observed.output != candidate:
            raise ValueError("accepted output must preserve the original validated candidate")
        if self.outcome == "accepted_recommendation" and (
            observed.output is None
            or observed.output.recommended_decision != "recommend_action"
            or self.violations
            or not observed.judgments
            or any(j.status != "supported" for j in observed.judgments)
            or len({j.claim_id for j in observed.judgments}) != len(observed.judgments)
            or {j.claim_id for j in observed.judgments} != _required_claim_ids(candidate)
        ):
            raise ValueError("recommendation requires validated output and supported judgments")
        if (
            self.outcome == "human_handoff"
            and observed.output is not None
            and observed.output.recommended_decision != "human_handoff"
        ):
            raise ValueError("handoff cannot label a recommendation as accepted content")
        return self


def _required_claim_ids(candidate: FullStructuredOutput | CommonStructuredOutput) -> set[str]:
    return {
        ASSESSMENT_SUMMARY_CLAIM_ID,
        *(c.claim_id for c in candidate.assessment.claims),
        *(action.claim_id for action in candidate.proposed_actions),
    }


def load_terminal_assessment(raw: str | bytes) -> TerminalAssessment:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise TypeError("terminal assessment must be an object")
    check_envelope(document, "terminal_assessment", frozenset({"1.0.0"}))
    return TerminalAssessment.model_validate(document)


def canonical_terminal_assessment(record: TerminalAssessment) -> bytes:
    # This new observation document retains array order, including original claim
    # and verifier order; it is not a replacement hash for output2/output3 artifacts.
    return rfc8785.dumps(TerminalAssessment.model_validate(record).model_dump(mode="json"))


@dataclass(frozen=True)
class TerminalPreparation:
    result: AcceptanceResult | CommonAcceptanceResult
    assessment: TerminalAssessment | None
    decision: TerminalDecision | None


@dataclass(frozen=True)
class TerminalOutput2Binding:
    bundle: AcceptancePolicyBundle
    assessor_identity: AssessorIdentity
    assessor: ClaimAssessor
    sources: SopSourceReader
    contexts: ContextService | None = None
    evaluations: EvaluationOwner | None = None

    def checked(self) -> "TerminalOutput2Binding":
        bundle = parse_acceptance_policy(self.bundle)
        identity = AssessorIdentity.model_validate(self.assessor_identity)
        if bundle.assessor.kind != "in_process" or acceptance_policy_version(
            bundle.model_copy(update={"assessor": identity})
        ) != acceptance_policy_version(bundle):
            raise ValueError("terminal adapter requires its exact installed in-process assessor")
        return TerminalOutput2Binding(
            bundle, identity, self.assessor, self.sources, self.contexts, self.evaluations
        )


class _Recorder:
    def record(self, result: AcceptanceResult | CommonAcceptanceResult) -> None:
        # No durable retention is claimed; the returned preparation is uncommitted.
        self.result = result


def _material(claims: tuple[VerificationClaim, ...]) -> bytes:
    return rfc8785.dumps(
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
        binding: TerminalOutput2Binding,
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
            retained_state=self.state,
            source_reader=self.binding.sources,
            context_service=self.binding.contexts,
            evaluation_owner=self.binding.evaluations,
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
    record: TerminalAssessment | None,
    decision_id: str,
    reason: str,
) -> TerminalPreparation:
    if record is None:
        return TerminalPreparation(result, None, None)
    if result.basis.kind != "state" or result.basis.state != bind_incident_state(state):
        raise ValueError("terminal result cannot rebase the original active State")
    reference = AssessmentReference(
        schema_id=record.schema_id,
        schema_version=record.schema_version,
        assessment_id=record.assessment_id,
        artifact_hash=StateHashRef(
            value=sha256(canonical_terminal_assessment(record)).hexdigest(),
            hash_algorithm="sha-256",
            canonicalization_id="plan04-jcs-rfc8785-v1",
        ),
    )
    decision = TerminalDecision(
        decision_id=decision_id,
        basis=bind_incident_state(state),
        outcome=record.outcome,
        reason=reason,
        assessment=reference,
        unresolved_conflict_ids=tuple(
            sorted(c.conflict_id for c in state.conflicts if c.status == "unresolved")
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
                        j.claim_id for j in record.observation.judgments if j.status == "supported"
                    }
                )
            )
        ),
    )
    return TerminalPreparation(result, record, decision)


async def prepare_output2_terminal(
    candidate: object,
    state: IncidentState,
    context: FullOutputContext,
    *,
    binding: TerminalOutput2Binding,
    assessment_id: str,
    decision_id: str,
    reason: str,
) -> TerminalPreparation:
    active, ctx, installed = (
        parse_incident_state(source_snapshot(state)),
        FullOutputContext.model_validate(context),
        binding.checked(),
    )
    if ctx.basis.kind != "state" or ctx.basis.state != bind_incident_state(active):
        raise ValueError("terminal preparation requires the independently supplied active State")
    if (
        ctx.policy != installed.bundle.policy
        or ctx.handoff_decision_requested != installed.bundle.handoff_decision_requested
    ):
        raise ValueError("terminal context differs from installed policy")
    # Snapshot candidate before an assessor/source callback can change caller data.
    proposed = source_snapshot(candidate)
    result = await assess_full_output(
        proposed,
        ctx,
        retained_state=active,
        source_reader=installed.sources,
        assessor=_SupervisedAssessor(installed, active, ctx, proposed),
        recorder=_Recorder(),
        context_service=installed.contexts,
        evaluation_owner=installed.evaluations,
    )
    record = None
    if result.outcome in {"accepted_recommendation", "human_handoff"}:
        record = TerminalAssessment.model_validate(
            {
                "schema_id": "terminal_assessment",
                "schema_version": "1.0.0",
                "assessment_id": assessment_id,
                "outcome": result.outcome,
                "observation": {
                    "kind": "output2",
                    "policy": installed.bundle,
                    "context": ctx,
                    "candidate": parse_full_output(
                        strict_json_loads(proposed)
                        if isinstance(proposed, str | bytes)
                        else proposed
                    ),
                    "output": result.output,
                    "judgments": ()
                    if result.verification is None
                    else result.verification.judgments,
                },
                "violations": [v.to_dict() for v in result.violations],
                "operator_decision_requested": result.operator_decision_requested,
            }
        )
    return _prepare(active, result, record, decision_id, reason)


async def prepare_output3_terminal(
    candidate: object,
    state: IncidentState,
    context: CommonOutputContext,
    *,
    binding: CommonAcceptanceBinding,
    assessment_id: str,
    decision_id: str,
    reason: str,
) -> TerminalPreparation:
    active, ctx = (
        parse_incident_state(source_snapshot(state)),
        CommonOutputContext.model_validate(context),
    )
    if ctx.basis.kind != "state" or ctx.basis.state != bind_incident_state(active):
        raise ValueError("terminal preparation requires the independently supplied active State")
    proposed = source_snapshot(candidate)
    result = await assess_common_output(
        proposed, ctx, binding=binding, recorder=_Recorder(), retained_state=active
    )
    return _prepare_observed_output3(proposed, active, ctx, result,
        assessment_id=assessment_id, decision_id=decision_id, reason=reason)


def _prepare_observed_output3(
    proposed: object, active: IncidentState, ctx: CommonOutputContext,
    result: CommonAcceptanceResult, *, assessment_id: str, decision_id: str, reason: str,
) -> TerminalPreparation:
    """Internal second consumer of one actual live result, never an admission API."""
    record = None
    if result.outcome in {"accepted_recommendation", "human_handoff"}:
        record = TerminalAssessment.model_validate(
            {
                "schema_id": "terminal_assessment",
                "schema_version": "1.0.0",
                "assessment_id": assessment_id,
                "outcome": result.outcome,
                "observation": {
                    "kind": "output3",
                    "context": ctx,
                    "candidate": parse_common_output(proposed),
                    "output": result.output,
                    "judgments": ()
                    if result.verification is None
                    else result.verification.judgments,
                },
                "violations": [v.to_dict() for v in result.violations],
                "operator_decision_requested": result.operator_decision_requested,
            }
        )
    return _prepare(active, result, record, decision_id, reason)
