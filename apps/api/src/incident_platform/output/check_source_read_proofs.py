"""Check an output against saved source reads and current permissions."""

from dataclasses import dataclass
from typing import Protocol

from incident_platform.common.validation import build_rule_pipeline
from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.errors import ArtifactRejectedError, ContractViolation
from incident_platform.contracts.map_check_codes import (
    DT_BASIS_MISMATCH,
    DT_REFERENCE_OUTSIDE_SCOPE,
)
from incident_platform.contracts.procedure_applicability import SOP_APPLIES
from incident_platform.contracts.procedure_check_codes import (
    SOP_BASIS_MISMATCH,
    SOP_SOURCE_MISMATCH,
    SOP_SOURCE_UNAVAILABLE,
)
from incident_platform.contracts.raw_evidence import RawSourceError, raw_documents_equal
from incident_platform.contracts.reply_check_codes import (
    DT_ACTION_NOT_RESOLVED,
    EVIDENCE_SCOPE_MISMATCH,
    INVALID_OUTPUT_ENVELOPE,
    MANDATORY_INFORMATION_SCOPE_MISMATCH,
    OUTPUT_BASIS_MISMATCH,
    REPLY_TOO_LARGE,
    SOP_ACTION_NOT_PERMITTED,
    SOURCE_FINDING_SCOPE_MISMATCH,
    SOURCE_READ_SCOPE_MISMATCH,
    UNDELIVERED_DT_REFERENCE,
    UNDELIVERED_EVIDENCE_REFERENCE,
    UNRESOLVED_CONFLICT_SCOPE_MISMATCH,
    UNVERIFIED_DT_REFERENCE,
    UNVERIFIED_SOP_REFERENCE,
)
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.raw_context import RawDtContext, RawDtContextRef
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.inference.model import RunContext
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.output_with_source_findings import (
    ObservedAction,
    ObservedClaim,
    ObservedSopReference,
    ObservedStructuredOutput,
    ObservedUnresolvedFinding,
    parse_observed_output,
)
from incident_platform.output.reference_output import (
    CommonBasis,
    ContextReference,
    RawEvidenceScopeBasis,
)
from incident_platform.output.source_output_settings import ObservedOutputContext
from incident_platform.output.validation_rules import (
    action_has_resolved_context,
    check_run_counts,
    context_contains_cited_ids,
    find_evaluated_step,
    raw_output_exceeds_limit,
)
from incident_platform.persistence.errors import SOURCE_READ_NOT_DELIVERED
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import (
    CaseProcedureRef,
    CaseSourceProcedure,
    case_procedure_reference,
    load_case_source_procedure,
)
from incident_platform.sop.location_evaluation_io import case_evaluation_reference
from incident_platform.sop.location_models import (
    RawCaseEvaluationRef,
    RawCaseSopEvaluation,
    StateCaseEvaluationRef,
    StateCaseSopEvaluation,
)
from incident_platform.state.binding import StateBinding
from incident_platform.state.model import CONFLICT_OPEN, IncidentState

ObservedArtifact = RawCaseSopEvaluation | StateCaseSopEvaluation | RawDtContext | DtContext


class ReceiptObservation(Protocol):
    @property
    def artifact(self) -> ObservedArtifact: ...


class VerifiedReadReceipt(Protocol):
    @property
    def context(self) -> RunContext: ...
    @property
    def observation(self) -> ReceiptObservation: ...


class ObservedSources(Protocol):
    """Readers supplied by the application to check the original source records."""

    async def verify_receipt(self, receipt_id: str) -> VerifiedReadReceipt: ...
    async def verify_basis(
        self, basis: CommonBasis, evidence_sources: tuple[EvidenceSourceRef, ...],
    ) -> tuple[AnyEvidenceRecord, ...]: ...
    async def verified_state(self, binding: StateBinding) -> IncidentState: ...
    async def verify_evaluation(
        self, reference: RawCaseEvaluationRef | StateCaseEvaluationRef,
    ) -> RawCaseSopEvaluation | StateCaseSopEvaluation: ...
    async def verify_context(
        self, reference: RawDtContextRef | DtContextArtifactRef,
    ) -> RawDtContext | DtContext: ...
    def sop_json(self, reference: CaseProcedureRef) -> bytes | None: ...


@dataclass(frozen=True)
class ObservedVerificationClaim:
    claim_id: str
    statement: str
    original: ObservedClaim | ObservedAction
    evidence: tuple[AnyEvidenceRecord, ...]
    sops: tuple[CaseSourceProcedure, ...]
    contexts: tuple[DtContext | RawDtContext, ...]


@dataclass(frozen=True)
class ObservedValidation:
    output: ObservedStructuredOutput | None
    claims: tuple[ObservedVerificationClaim, ...]
    violations: tuple[ContractViolation, ...]


def _reject_output(code: str, message: str) -> ObservedValidation:
    return ObservedValidation(None, (), (ContractViolation(code, (), message),))


def _check_output_basis(
    output: ObservedStructuredOutput, context: ObservedOutputContext
) -> tuple[ContractViolation, ...]:
    if raw_documents_equal(output.basis, context.basis):
        return ()
    return (
        ContractViolation(
            OUTPUT_BASIS_MISMATCH, (), "output differs from current application basis"
        ),
    )


_check_output_with_source_reads = build_rule_pipeline(
    _check_output_basis, check_run_counts, stop_on_error=True
)


def _check_open_conflicts(
    output: ObservedStructuredOutput, state: IncidentState
) -> tuple[ContractViolation, ...]:
    conflicts = {item.conflict_id: item for item in state.conflicts if item.status == CONFLICT_OPEN}
    supplied = {item.conflict_id: item for item in output.unresolved_conflicts}
    if conflicts.keys() != supplied.keys() or any(
        set(conflicts[key].propositions) != set(supplied[key].propositions)
        or {(r.run_id, r.evidence_id) for r in conflicts[key].evidence_refs}
        != {(r.run_id, r.evidence_id) for r in supplied[key].evidence_refs}
        for key in conflicts
    ):
        return (
            ContractViolation(
                UNRESOLVED_CONFLICT_SCOPE_MISMATCH, (), "current State conflicts must remain exact"
            ),
        )
    return ()


def _check_required_information(
    output: ObservedStructuredOutput, state: IncidentState
) -> tuple[ContractViolation, ...]:
    expected = {
        item.missing_information_id: (item.question, item.required_by)
        for item in state.mandatory_missing_information
    }
    supplied = {
        item.missing_information_id: (item.question, item.required_by)
        for item in output.mandatory_missing_information
    }
    if expected == supplied:
        return ()
    return (
        ContractViolation(
            MANDATORY_INFORMATION_SCOPE_MISMATCH, (), "current State needs must remain exact"
        ),
    )


_check_output_against_state = build_rule_pipeline(
    _check_open_conflicts, _check_required_information, stop_on_error=True
)


async def validate_observed_output(
    candidate: object, context: ObservedOutputContext, *, sources: ObservedSources,
) -> ObservedValidation:
    ctx = ObservedOutputContext.model_validate(context)
    if raw_output_exceeds_limit(candidate, ctx.bundle.policy.max_raw_output_chars):
        return _reject_output(REPLY_TOO_LARGE, "The reply exceeds the approved size limit.")
    try:
        output = parse_observed_output(candidate)
    except (ArtifactRejectedError, ValueError, TypeError):
        return _reject_output(INVALID_OUTPUT_ENVELOPE, "The reply does not match the fields required for an output with source findings.")
    errors = _check_output_with_source_reads(output, ctx)
    if errors:
        return ObservedValidation(None, (), errors)
    try:
        return await _check_source_receipts(output, ctx, sources)
    except RawSourceError as error:
        return _reject_output(error.code, "independent source verification failed")


async def _check_source_receipts(
    output: ObservedStructuredOutput, ctx: ObservedOutputContext, sources: ObservedSources,
) -> ObservedValidation:
    records = await sources.verify_basis(ctx.basis, ctx.evidence_sources)
    refs = tuple(EvidenceSourceRef(schema_id=record.schema_id,
                                  run_id=ctx.run_id, evidence_id=record.evidence_id)
                 for record in records)
    if refs != ctx.evidence_sources:
        return _reject_output(
            EVIDENCE_SCOPE_MISMATCH, "the evidence reader returned different records or order"
        )
    evidence = dict(zip(refs, records, strict=True))
    receipt_artifacts: list[ObservedArtifact] = []
    for identity in ctx.source_receipt_ids:
        receipt = await sources.verify_receipt(identity)
        if (receipt.context.run_id, receipt.context.incident_id) != (ctx.run_id, ctx.incident_id):
            return _reject_output(
                SOURCE_READ_SCOPE_MISMATCH, "source read belongs to another run or incident"
            )
        receipt_artifacts.append(receipt.observation.artifact)
    if isinstance(ctx.basis, StateOutputBasis):
        state = await sources.verified_state(ctx.basis.state)
        errors = _check_output_against_state(output, state)
        if errors:
            return ObservedValidation(None, (), errors)
        if any(ref not in evidence for item in output.mandatory_missing_information for ref in item.evidence_refs):
            return _reject_output(
                UNDELIVERED_EVIDENCE_REFERENCE, "a missing item cites evidence the run did not receive"
            )
    contexts: dict[ContextReference, DtContext | RawDtContext] = {}
    for context_ref in ctx.dt_contexts:
        current_context = await sources.verify_context(context_ref)
        if not any(raw_documents_equal(current_context, item) for item in receipt_artifacts):
            return _reject_output(
                SOURCE_READ_NOT_DELIVERED, "the run did not receive this Digital Twin context"
            )
        if isinstance(current_context, RawDtContext):
            if not isinstance(ctx.basis, RawEvidenceScopeBasis) or current_context.request.scope != ctx.basis.scope:
                return _reject_output(DT_BASIS_MISMATCH, "context differs from raw basis")
        elif not isinstance(ctx.basis, StateOutputBasis) or current_context.query.state != ctx.basis.state:
            return _reject_output(DT_BASIS_MISMATCH, "context differs from State basis")
        contexts[context_ref] = current_context
    evaluations: dict[ObservedSopReference, RawCaseSopEvaluation | StateCaseSopEvaluation] = {}
    definitions: dict[ObservedSopReference, CaseSourceProcedure] = {}
    findings: list[ObservedUnresolvedFinding] = []
    for evaluation_ref in ctx.sop_evaluations:
        verified_evaluation = await sources.verify_evaluation(evaluation_ref)
        if case_evaluation_reference(verified_evaluation) != evaluation_ref or not any(
            raw_documents_equal(verified_evaluation, item) for item in receipt_artifacts
        ):
            return _reject_output(
                SOURCE_READ_NOT_DELIVERED,
                "the run did not receive this SOP evaluation",
            )
        if isinstance(verified_evaluation, RawCaseSopEvaluation):
            if not isinstance(ctx.basis, RawEvidenceScopeBasis) or verified_evaluation.selection.scope != ctx.basis.scope:
                return _reject_output(SOP_BASIS_MISMATCH, "evaluation differs from raw basis")
        elif not isinstance(ctx.basis, StateOutputBasis) or verified_evaluation.selection.state != ctx.basis.state:
            return _reject_output(SOP_BASIS_MISMATCH, "evaluation differs from State basis")
        if any(claim.context not in contexts for claim in verified_evaluation.selection.contexts):
            return _reject_output(
                UNDELIVERED_DT_REFERENCE, "evaluation uses an undelivered context"
            )
        raw = sources.sop_json(CaseProcedureRef.model_validate(verified_evaluation.selection.sop))
        if type(raw) is not bytes:
            return _reject_output(SOP_SOURCE_UNAVAILABLE, "controlled SOP bytes unavailable")
        sop = load_case_source_procedure(raw)
        if case_procedure_reference(sop) != verified_evaluation.selection.sop:
            return _reject_output(SOP_SOURCE_MISMATCH, "SOP changed during material retrieval")
        evaluations[evaluation_ref], definitions[evaluation_ref] = verified_evaluation, sop
        for finding_step in verified_evaluation.steps:
            findings.extend(ObservedUnresolvedFinding(evaluation=evaluation_ref, step_id=finding_step.step_id, finding=fact)
                            for fact in finding_step.requirements
                            if fact.requirement_id in finding_step.mandatory_unknown or fact.status == "conflicted")
    if tuple(findings) != output.source_findings:
        return _reject_output(
            SOURCE_FINDING_SCOPE_MISMATCH,
            "include every unresolved finding from the checked sources",
        )
    claims: list[ObservedVerificationClaim] = []
    components: tuple[ObservedClaim | ObservedAction, ...] = (
        *output.assessment.claims,
        *output.proposed_actions,
    )
    for component in components:
        if any(ref not in evidence for ref in component.evidence_refs):
            return _reject_output(
                UNDELIVERED_EVIDENCE_REFERENCE, "claim cites undelivered evidence"
            )
        selected_sops: list[CaseSourceProcedure] = []
        selected_contexts: list[DtContext | RawDtContext] = []
        for citation in component.sop_refs:
            step = find_evaluated_step(evaluations.get(citation.evaluation), citation)
            if step is None:
                return _reject_output(
                    UNVERIFIED_SOP_REFERENCE, "citation lacks an independently verified target"
                )
            if isinstance(component, ObservedAction) and step.applicability != SOP_APPLIES:
                return _reject_output(
                    SOP_ACTION_NOT_PERMITTED, "SOP applicability or authority remains unresolved"
                )
            selected_sops.append(definitions[citation.evaluation])
        for dt_citation in component.digital_twin_refs:
            graph = contexts.get(dt_citation.context)
            if graph is None:
                return _reject_output(
                    UNVERIFIED_DT_REFERENCE, "dt_citation lacks a verified context"
                )
            selected = graph.result if isinstance(graph, RawDtContext) else graph
            if not context_contains_cited_ids(selected, dt_citation):
                return _reject_output(
                    DT_REFERENCE_OUTSIDE_SCOPE, "The Digital Twin citation refers to data outside the allowed scope."
                )
            if isinstance(component, ObservedAction) and not action_has_resolved_context(
                selected, dt_citation
            ):
                return _reject_output(
                    DT_ACTION_NOT_RESOLVED, "action requires resolved nonempty context"
                )
            selected_contexts.append(graph)
        claims.append(ObservedVerificationClaim(
            component.claim_id, component.statement if isinstance(component, ObservedClaim) else component.description,
            component, tuple(evidence[ref] for ref in component.evidence_refs), tuple(selected_sops), tuple(selected_contexts),
        ))
    assessment = claims[:len(output.assessment.claims)]
    summary = ObservedClaim(
        claim_id="assessment-summary", statement=output.assessment.summary,
        evidence_refs=tuple(dict.fromkeys(ref for claim in assessment for ref in claim.original.evidence_refs)),
        sop_refs=tuple(dict.fromkeys(ref for claim in assessment for ref in claim.original.sop_refs)),
        digital_twin_refs=tuple(dict.fromkeys(ref for claim in assessment for ref in claim.original.digital_twin_refs)),
    )
    claims.append(ObservedVerificationClaim(
        summary.claim_id, summary.statement, summary,
        tuple({(item.schema_id, item.evidence_id): item for claim in assessment for item in claim.evidence}.values()),
        tuple({(item.sop_id, item.step_set): item for claim in assessment for item in claim.sops}.values()),
        tuple({item.context_id: item for claim in assessment for item in claim.contexts}.values()),
    ))
    return ObservedValidation(output, tuple(claims), ())
