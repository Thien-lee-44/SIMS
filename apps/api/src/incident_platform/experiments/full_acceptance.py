"""Pinned one-shot output2 acceptance for the common B1/B2 attempt lifecycle."""

import asyncio
import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from incident_platform.digital_twin.context_service import ContextService
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.batch import BatchPreflightError
from incident_platform.experiments.paired_records import ExperimentConfigV3
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.runner import OutputCheck
from incident_platform.inference.model import InferenceRequest
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import AcceptanceResult, assess_full_output
from incident_platform.output.full_model import RawEvidenceOutputBasis, StateOutputBasis
from incident_platform.output.full_validator import (
    ExecutionCounts,
    FullOutputContext,
    VerificationClaim,
)
from incident_platform.output.policy import (
    ACCEPTANCE_POLICY_ID,
    AcceptancePolicyBundle,
    AssessorIdentity,
    acceptance_policy_version,
    parse_acceptance_policy,
)
from incident_platform.output.verifier import ClaimAssessor
from incident_platform.sop.evaluation_sources import EvidenceSourceRef, SopSourceRef
from incident_platform.sop.source_context import (
    EvaluationOwner,
    RetainedEvaluationHistory,
    SopSourceReader,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tracing.model import (
    ComponentActor,
    ExecutionBasis,
    InputRef,
    ValidationOperation,
    ValidationResult,
    VerificationOperation,
    VerificationResult,
)
from incident_platform.tracing.session import ActionHandle, TraceSession


@dataclass(frozen=True)
class FullAcceptanceBinding:
    """Application-installed dependencies; output cannot choose an assessor or sources."""

    bundle: AcceptancePolicyBundle
    assessor_identity: AssessorIdentity
    assessor: ClaimAssessor
    source_reader: SopSourceReader
    context_service: ContextService | None = None
    evaluation_owner: EvaluationOwner | None = None

    def snapshot(self, config: ExperimentConfigV3) -> "FullAcceptanceBinding":
        bundle = parse_acceptance_policy(self.bundle)
        identity = AssessorIdentity.model_validate(self.assessor_identity)
        if bundle.assessor.kind != "in_process":
            raise BatchPreflightError("one-shot acceptance requires an in-process assessor")
        if acceptance_policy_version(bundle.model_copy(update={"assessor": identity})) != (
            acceptance_policy_version(bundle)
        ):
            raise BatchPreflightError("installed assessor differs from frozen acceptance policy")
        if config.common_factors.validator != FactorReference.resolved(
            ACCEPTANCE_POLICY_ID,
            acceptance_policy_version(bundle),
        ) or config.common_factors.output != FactorReference.resolved("structured_output", "2.0.0"):
            raise BatchPreflightError("acceptance policy differs from frozen config references")
        if bundle.policy.max_agent_calls < 1:
            raise BatchPreflightError("acceptance policy disallows the one-shot agent call")
        return FullAcceptanceBinding(
            bundle,
            identity,
            self.assessor,
            self.source_reader,
            self.context_service,
            self.evaluation_owner,
        )


class FullAcceptanceDependencyError(RuntimeError):
    """A retained assessor/source failure; never retry the reasoning call automatically."""


@dataclass(frozen=True)
class FullAttemptAcceptance:
    bundle: AcceptancePolicyBundle
    context: FullOutputContext | None
    result: AcceptanceResult | None


class _AttemptSources:
    """Only ingestion-owned evidence delivered to this attempt; other ports stay independent."""

    def __init__(
        self,
        run_id: str,
        records: tuple[AnyEvidenceRecord, ...],
        delegate: SopSourceReader,
    ) -> None:
        self.delegate = delegate
        self.records = {
            EvidenceSourceRef(
                schema_id="evidence_record",
                schema_version=r.schema_version,
                run_id=run_id,
                evidence_id=r.evidence_id,
            ): json.dumps(dump_evidence(r), ensure_ascii=False).encode()
            for r in records
        }

    @property
    def resolver_id(self) -> str:
        return self.delegate.resolver_id

    @property
    def resolver_rules_version(self) -> str:
        return self.delegate.resolver_rules_version

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self.records.get(reference)

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self.delegate.sop_json(reference)

    def history_for(self, state: StateBinding) -> RetainedEvaluationHistory:
        return self.delegate.history_for(state)


def full_attempt_context(
    binding: FullAcceptanceBinding, request: InferenceRequest,
    records: tuple[AnyEvidenceRecord, ...], state: IncidentState | None,
) -> FullOutputContext:
    """Derive context from actual request/evidence/State, never stored verdicts."""
    refs = tuple(_AttemptSources(request.context.run_id, records, binding.source_reader).records)
    return FullOutputContext(
        run_id=request.context.run_id,
        incident_id=request.context.incident_id,
        basis=StateOutputBasis(kind="state", state=bind_incident_state(state))
        if state is not None
        else RawEvidenceOutputBasis(
            kind="raw_evidence",
            run_id=request.context.run_id,
            incident_id=request.context.incident_id,
            evidence_sources=refs,
        ),
        evidence_sources=refs,
        sop_evaluations=(),
        dt_contexts=(),
        counts=ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=1),
        policy=binding.bundle.policy,
        handoff_decision_requested=binding.bundle.handoff_decision_requested,
    )


class OutputAcceptanceSession:
    def __init__(
        self,
        binding: FullAcceptanceBinding,
        request: InferenceRequest,
        records: tuple[AnyEvidenceRecord, ...],
        state: IncidentState | None,
        trace: TraceSession,
        basis: ExecutionBasis,
    ) -> None:
        self.binding, self.state, self.trace, self.trace_basis = binding, state, trace, basis
        self.sources = _AttemptSources(request.context.run_id, records, binding.source_reader)
        self.context = full_attempt_context(binding, request, records, state)
        self.candidate = InputRef(
            input_id="output-" + sha256(request.call_id.encode()).hexdigest(),
            representation="structured_output",
        )
        self.validation: ActionHandle | None = None
        self.verification: ActionHandle | None = None
        self.validation_finished = False
        self.retained: FullAttemptAcceptance | None = None

    async def assess(self, text: str) -> OutputCheck:
        self.validation = self.trace.begin(
            actor=ComponentActor(kind="component", component_id=ACCEPTANCE_POLICY_ID),
            basis=self.trace_basis,
            operation=ValidationOperation(
                kind="validation",
                validator_id="full-output-validator",
                validator_version=self.binding.bundle.validator_version,
                candidate=self.candidate,
            ),
        )
        result = await assess_full_output(
            text,
            self.context,
            retained_state=self.state,
            source_reader=self.sources,
            assessor=_SessionAssessor(self),
            recorder=self,
            context_service=self.binding.context_service,
            evaluation_owner=self.binding.evaluation_owner,
        )
        if result.outcome == "failed":
            raise FullAcceptanceDependencyError("common acceptance dependency failed")
        terminal = {
            "accepted_recommendation": "final_recommendation",
            "information_required": "information_required",
            "human_handoff": "human_handoff",
        }.get(result.outcome)
        return OutputCheck(
            terminal is not None,
            tuple(v.code for v in result.violations),
            terminal,
        )

    async def assess_claims(self, claims: tuple[VerificationClaim, ...]) -> object:
        assert self.validation is not None
        self.trace.finish(
            self.validation,
            status="succeeded",
            result=ValidationResult(
                kind="validation",
                observation="available",
                verdict="valid",
                finding_action_ids=(),
            ),
        )
        self.validation_finished = True
        self.verification = self.trace.begin(
            actor=ComponentActor(kind="component", component_id=ACCEPTANCE_POLICY_ID),
            basis=self.trace_basis,
            operation=VerificationOperation(
                kind="verification",
                verifier_id=self.binding.assessor_identity.implementation_id,
                verifier_version=self.binding.assessor_identity.implementation_version,
                candidate=self.candidate,
            ),
        )
        assessor_call = asyncio.ensure_future(self.binding.assessor.assess(claims))
        try:
            async with asyncio.timeout(self.binding.bundle.assessor_timeout_ms / 1000):
                # The deadline/caller cancel this supervisor, not the assessor.
                # An assessor suppressing CancelledError cannot produce acceptance.
                return await asyncio.shield(assessor_call)
        finally:
            # Same lifecycle as InferencePort: request cancellation, discard any
            # late result, and retrieve late errors without waiting indefinitely.
            _abandon(assessor_call)

    def record(self, result: AcceptanceResult) -> None:
        assert self.validation is not None
        handle = self.verification or self.validation
        kind = "verification" if self.verification is not None else "validation"
        if result.outcome == "rejected":
            self.trace.finish(
                handle,
                status="succeeded",
                result=ValidationResult(
                    kind="validation",
                    observation="available",
                    verdict="invalid",
                    finding_action_ids=(),
                ),
            )
        elif result.verification is not None:
            verdict: Literal["supported", "unsupported", "uncertain"] = (
                "supported"
                if result.verification.all_supported
                else "unsupported"
                if any(j.status == "unsupported" for j in result.verification.judgments)
                else "uncertain"
            )
            self.trace.finish(
                handle,
                status="succeeded",
                result=VerificationResult(
                    kind="verification",
                    observation="available",
                    verdict=verdict,
                    finding_action_ids=(),
                ),
            )
        elif self.verification is not None or not self.validation_finished:
            cancelled = result.outcome == "cancelled"
            self.trace.finish(
                handle,
                status="cancelled" if cancelled else "error",
                result={
                    "kind": kind,
                    "observation": "unavailable",
                    "reason": "cancelled" if cancelled else "operation-error",
                },
                diagnostics=(
                    {
                        "code": "CANCELLED" if cancelled else "OPERATION_ERROR",
                        "location": (),
                        "exception_kind": None,
                    },
                ),
            )
        # Never return acceptance before its trace is retained.
        self.retained = FullAttemptAcceptance(self.binding.bundle, self.context, result)


class _SessionAssessor:
    def __init__(self, session: OutputAcceptanceSession) -> None:
        self.session = session

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        return await self.session.assess_claims(claims)
