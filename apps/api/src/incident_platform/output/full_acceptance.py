"""Check output from a single model call in a B1 or B2 run."""

import asyncio
import json
from dataclasses import dataclass
from typing import Literal

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.runs.evidence_attempt import OutputCheck
from incident_platform.experiments.runs.evidence_batch import BatchPreflightError
from incident_platform.experiments.storage.paired_records import RawAndStateRunSettings
from incident_platform.experiments.storage.run_records import FactorReference
from incident_platform.inference.model import InferenceRequest
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
    AcceptanceResult,
    assess_full_output,
)
from incident_platform.output.full_model import (
    RAW_EVIDENCE_OUTPUT_BASIS,
    RawEvidenceOutputBasis,
    StateOutputBasis,
)
from incident_platform.output.full_validator import FullOutputContext, VerificationClaim
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import (
    ACCEPTANCE_POLICY_ID,
    AcceptancePolicyBundle,
    AssessorIdentity,
    ExecutionCounts,
    acceptance_policy_hash,
    parse_acceptance_policy,
)
from incident_platform.output.verifier import ClaimAssessor
from incident_platform.sop.evaluation_sources import EvidenceSourceRef, SopSourceRef
from incident_platform.sop.source_interfaces import (
    SavedEvaluationHistory,
    SopEvaluationReader,
    SopSourceReader,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tracing.errors import ACTION_CANCELLED_CODE, OPERATION_ERROR
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    TRACE_VERDICT_SUPPORTED,
    TRACE_VERDICT_UNCERTAIN,
    TRACE_VERDICT_UNSUPPORTED,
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
    evaluation_reader: SopEvaluationReader | None = None

    def check_for_run(self, config: RawAndStateRunSettings) -> "FullAcceptanceBinding":
        bundle = parse_acceptance_policy(self.bundle)
        identity = AssessorIdentity.model_validate(self.assessor_identity)
        if bundle.assessor.kind != "in_process":
            raise BatchPreflightError("one-shot acceptance requires an in-process assessor")
        if acceptance_policy_hash(bundle.model_copy(update={"assessor": identity})) != (
            acceptance_policy_hash(bundle)
        ):
            raise BatchPreflightError("The installed verifier does not match the saved output check rules.")
        if config.common_factors.validator != FactorReference.resolved(
            ACCEPTANCE_POLICY_ID,
            acceptance_policy_hash(bundle),
        ) or config.common_factors.output != OutputKind.STATE:
            raise BatchPreflightError("The output check rules do not match the rules named in the run settings.")
        if bundle.policy.max_agent_calls < 1:
            raise BatchPreflightError("acceptance policy disallows the one-shot agent call")
        return FullAcceptanceBinding(
            bundle,
            identity,
            self.assessor,
            self.source_reader,
            self.context_service,
            self.evaluation_reader,
        )


class FullAcceptanceDependencyError(RuntimeError):
    """Return the saved review or source error so the caller can handle the failed run."""


@dataclass(frozen=True)
class FullAttemptAcceptance:
    bundle: AcceptancePolicyBundle
    context: FullOutputContext | None
    result: AcceptanceResult | None


class _AttemptSources:
    """Use the evidence delivered to this run.

    Read procedures and history through the app's source reader.
    """

    def __init__(
        self,
        run_id: str,
        records: tuple[AnyEvidenceRecord, ...],
        delegate: SopSourceReader,
    ) -> None:
        self.delegate = delegate
        self.records = {
            EvidenceSourceRef(
                schema_id=r.schema_id,
                run_id=run_id,
                evidence_id=r.evidence_id,
            ): json.dumps(dump_evidence(r), ensure_ascii=False).encode()
            for r in records
        }

    @property
    def resolver_id(self) -> str:
        return self.delegate.resolver_id

    @property
    def source_rules(self) -> str:
        return self.delegate.source_rules

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self.records.get(reference)

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self.delegate.sop_json(reference)

    def history_for(self, state: StateBinding) -> SavedEvaluationHistory:
        return self.delegate.history_for(state)


def full_attempt_context(
    binding: FullAcceptanceBinding, request: InferenceRequest,
    records: tuple[AnyEvidenceRecord, ...], state: IncidentState | None,
) -> FullOutputContext:
    """Build the reply check from the request, its evidence and the state when present."""
    refs = tuple(_AttemptSources(request.context.run_id, records, binding.source_reader).records)
    return FullOutputContext(
        run_id=request.context.run_id,
        incident_id=request.context.incident_id,
        basis=StateOutputBasis(kind="state", state=bind_incident_state(state))
        if state is not None
        else RawEvidenceOutputBasis(
            kind=RAW_EVIDENCE_OUTPUT_BASIS,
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
            input_id="output-" + hash_bytes(request.call_id.encode()),
            representation="structured_output",
        )
        self.validation: ActionHandle | None = None
        self.verification: ActionHandle | None = None
        self.validation_finished = False
        self.recorded_acceptance: FullAttemptAcceptance | None = None

    async def assess(self, text: str) -> OutputCheck:
        self.validation = self.trace.begin(
            actor=ComponentActor(kind="component", component_id=ACCEPTANCE_POLICY_ID),
            basis=self.trace_basis,
            operation=ValidationOperation(
                kind="validation",
                validator_id="full-output-validator",
                validator_settings_hash=acceptance_policy_hash(self.binding.bundle),
                candidate=self.candidate,
            ),
        )
        result = await assess_full_output(
            text,
            self.context,
            saved_state=self.state,
            source_reader=self.sources,
            assessor=_SessionAssessor(self),
            recorder=self,
            context_service=self.binding.context_service,
            evaluation_reader=self.binding.evaluation_reader,
        )
        if result.outcome == ACCEPTANCE_FAILED:
            raise FullAcceptanceDependencyError("common acceptance dependency failed")
        final_dispositions = {
            ACCEPTED_RECOMMENDATION: FINAL_RECOMMENDATION,
            INFORMATION_REQUIRED: INFORMATION_REQUIRED,
            HUMAN_HANDOFF: HUMAN_HANDOFF,
        }.get(result.outcome)
        return OutputCheck(
            final_dispositions is not None,
            tuple(v.code for v in result.violations),
            final_dispositions,
        )

    async def assess_claims(self, claims: tuple[VerificationClaim, ...]) -> object:
        assert self.validation is not None
        self.trace.finish(
            self.validation,
            status=TRACE_ACTION_SUCCEEDED,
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
        if result.outcome == ACCEPTANCE_REJECTED:
            self.trace.finish(
                handle,
                status=TRACE_ACTION_SUCCEEDED,
                result=ValidationResult(
                    kind="validation",
                    observation="available",
                    verdict="invalid",
                    finding_action_ids=(),
                ),
            )
        elif result.verification is not None:
            verdict: Literal["supported", "unsupported", "uncertain"] = (
                TRACE_VERDICT_SUPPORTED
                if result.verification.all_supported
                else TRACE_VERDICT_UNSUPPORTED
                if any(j.status == TRACE_VERDICT_UNSUPPORTED for j in result.verification.claim_checks)
                else TRACE_VERDICT_UNCERTAIN
            )
            self.trace.finish(
                handle,
                status=TRACE_ACTION_SUCCEEDED,
                result=VerificationResult(
                    kind="verification",
                    observation="available",
                    verdict=verdict,
                    finding_action_ids=(),
                ),
            )
        elif self.verification is not None or not self.validation_finished:
            cancelled = result.outcome == ACCEPTANCE_CANCELLED
            self.trace.finish(
                handle,
                status=TRACE_ACTION_CANCELLED if cancelled else TRACE_ACTION_ERROR,
                result={
                    "kind": kind,
                    "observation": "unavailable",
                    "reason": TRACE_CANCELLED_REASON if cancelled else "operation-error",
                },
                issues=(
                    {
                        "code": ACTION_CANCELLED_CODE if cancelled else OPERATION_ERROR,
                        "location": (),
                        "exception_kind": None,
                    },
                ),
            )
        # Never return acceptance before its trace is saved.
        self.recorded_acceptance = FullAttemptAcceptance(self.binding.bundle, self.context, result)


class _SessionAssessor:
    def __init__(self, session: OutputAcceptanceSession) -> None:
        self.session = session

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        return await self.session.assess_claims(claims)
