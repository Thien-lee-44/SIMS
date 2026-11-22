"""Read-only source2 validation, with owned source receipts and current permissions."""

from dataclasses import dataclass
from typing import Protocol

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.errors import ArtifactRejectedError, ContractViolation
from incident_platform.contracts.raw_evidence import RawSourceError, raw_documents_equal
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.raw_context import RawDtContext, RawDtContextRef
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.inference.model import RunContext
from incident_platform.output.common_model import BoundRawBasis, CommonBasis, ContextReference
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.observed_context import ObservedOutputContext
from incident_platform.output.observed_model import (
    ObservedAction, ObservedClaim, ObservedSopReference, ObservedStructuredOutput,
    ObservedUnresolvedFinding, parse_observed_output,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import (
    SopDefinitionV2, SopSourceRefV2, load_sop_definition_v2, sop_reference_v2,
)
from incident_platform.sop.location_io import evaluation_reference_v2
from incident_platform.sop.location_models import (
    EvaluationRefV2, RawEvaluationRefV2, RawSopEvaluationV2, SopEvaluationV2,
)
from incident_platform.state.binding import StateBinding
from incident_platform.state.model import IncidentState

ObservedArtifact = RawSopEvaluationV2 | SopEvaluationV2 | RawDtContext | DtContext


class ReceiptObservation(Protocol):
    @property
    def artifact(self) -> ObservedArtifact: ...


class VerifiedReadReceipt(Protocol):
    @property
    def context(self) -> RunContext: ...
    @property
    def observation(self) -> ReceiptObservation: ...


class ObservedSources(Protocol):
    """Installed capabilities, not a deserialized configuration or imported verdict."""

    async def verify_receipt(self, receipt_id: str) -> VerifiedReadReceipt: ...
    async def verify_basis(
        self, basis: CommonBasis, evidence_sources: tuple[EvidenceSourceRef, ...],
    ) -> tuple[AnyEvidenceRecord, ...]: ...
    async def verified_state(self, binding: StateBinding) -> IncidentState: ...
    async def verify_evaluation(
        self, reference: RawEvaluationRefV2 | EvaluationRefV2,
    ) -> RawSopEvaluationV2 | SopEvaluationV2: ...
    async def verify_context(
        self, reference: RawDtContextRef | DtContextArtifactRef,
    ) -> RawDtContext | DtContext: ...
    def sop_json(self, reference: SopSourceRefV2) -> bytes | None: ...


@dataclass(frozen=True)
class ObservedVerificationClaim:
    claim_id: str
    statement: str
    original: ObservedClaim | ObservedAction
    evidence: tuple[AnyEvidenceRecord, ...]
    sops: tuple[SopDefinitionV2, ...]
    contexts: tuple[DtContext | RawDtContext, ...]


@dataclass(frozen=True)
class ObservedValidation:
    output: ObservedStructuredOutput | None
    claims: tuple[ObservedVerificationClaim, ...]
    violations: tuple[ContractViolation, ...]


def _bad(code: str, message: str) -> ObservedValidation:
    return ObservedValidation(None, (), (ContractViolation(code, (), message),))


async def validate_observed_output(
    candidate: object, context: ObservedOutputContext, *, sources: ObservedSources,
) -> ObservedValidation:
    ctx = ObservedOutputContext.model_validate(context)
    if isinstance(candidate, str | bytes) and len(candidate) > ctx.bundle.policy.max_raw_output_chars:
        return _bad("OUTPUT_TOO_LARGE", "output exceeds pinned admission bound")
    try:
        output = parse_observed_output(candidate)
    except (ArtifactRejectedError, ValueError, TypeError):
        return _bad("INVALID_OUTPUT_ENVELOPE", "invalid exact output4 document")
    if not raw_documents_equal(output.basis, ctx.basis):
        return _bad("OUTPUT_BASIS_MISMATCH", "output differs from current application basis")
    for count, limit in (
        (ctx.counts.retrieval_count, ctx.bundle.policy.max_retrievals),
        (ctx.counts.replan_count, ctx.bundle.policy.max_replans),
        (ctx.counts.agent_call_count, ctx.bundle.policy.max_agent_calls),
    ):
        if count > limit:
            return _bad("EXECUTION_BOUND_EXCEEDED", "execution exceeds pinned policy")
    try:
        return await _sources(output, ctx, sources)
    except RawSourceError as error:
        return _bad(error.code, "independent source verification failed")


async def _sources(
    output: ObservedStructuredOutput, ctx: ObservedOutputContext, owner: ObservedSources,
) -> ObservedValidation:
    records = await owner.verify_basis(ctx.basis, ctx.evidence_sources)
    refs = tuple(EvidenceSourceRef(schema_id=record.schema_id, schema_version=record.schema_version,
                                  run_id=ctx.run_id, evidence_id=record.evidence_id)
                 for record in records)
    if refs != ctx.evidence_sources:
        return _bad("EVIDENCE_SCOPE_MISMATCH", "owner differs from complete ordered evidence selection")
    evidence = dict(zip(refs, records, strict=True))
    receipt_artifacts: list[ObservedArtifact] = []
    for identity in ctx.source_receipt_ids:
        receipt = await owner.verify_receipt(identity)
        if (receipt.context.run_id, receipt.context.incident_id) != (ctx.run_id, ctx.incident_id):
            return _bad("SOURCE_RECEIPT_BASIS_MISMATCH", "receipt belongs to another run or incident")
        receipt_artifacts.append(receipt.observation.artifact)
    if isinstance(ctx.basis, StateOutputBasis):
        state = await owner.verified_state(ctx.basis.state)
        conflicts = {item.conflict_id: item for item in state.conflicts if item.status == "unresolved"}
        supplied = {item.conflict_id: item for item in output.unresolved_conflicts}
        if conflicts.keys() != supplied.keys() or any(
            set(conflicts[key].propositions) != set(supplied[key].propositions)
            or {(r.run_id, r.evidence_id) for r in conflicts[key].evidence_refs}
            != {(r.run_id, r.evidence_id) for r in supplied[key].evidence_refs}
            for key in conflicts
        ):
            return _bad("UNRESOLVED_CONFLICT_SCOPE_MISMATCH", "current State conflicts must remain exact")
        expected_needs = {item.missing_information_id: (item.question, item.required_by)
                          for item in state.mandatory_missing_information}
        supplied_needs = {item.missing_information_id: (item.question, item.required_by)
                          for item in output.mandatory_missing_information}
        if expected_needs != supplied_needs:
            return _bad("MANDATORY_INFORMATION_SCOPE_MISMATCH", "current State needs must remain exact")
        if any(ref not in evidence for item in output.mandatory_missing_information for ref in item.evidence_refs):
            return _bad("UNDELIVERED_EVIDENCE_REFERENCE", "State need cites undelivered evidence")
    contexts: dict[ContextReference, DtContext | RawDtContext] = {}
    for context_ref in ctx.dt_contexts:
        current_context = await owner.verify_context(context_ref)
        if not any(raw_documents_equal(current_context, item) for item in receipt_artifacts):
            return _bad("UNDELIVERED_SOURCE_RECEIPT", "context was not delivered by an original owned read")
        if isinstance(current_context, RawDtContext):
            if not isinstance(ctx.basis, BoundRawBasis) or current_context.request.scope != ctx.basis.scope:
                return _bad("DT_BASIS_MISMATCH", "context differs from raw basis")
        elif not isinstance(ctx.basis, StateOutputBasis) or current_context.query.state != ctx.basis.state:
            return _bad("DT_BASIS_MISMATCH", "context differs from State basis")
        contexts[context_ref] = current_context
    evaluations: dict[ObservedSopReference, RawSopEvaluationV2 | SopEvaluationV2] = {}
    definitions: dict[ObservedSopReference, SopDefinitionV2] = {}
    findings: list[ObservedUnresolvedFinding] = []
    for evaluation_ref in ctx.sop_evaluations:
        verified_evaluation = await owner.verify_evaluation(evaluation_ref)
        if evaluation_reference_v2(verified_evaluation) != evaluation_ref or not any(
            raw_documents_equal(verified_evaluation, item) for item in receipt_artifacts
        ):
            return _bad("UNDELIVERED_SOURCE_RECEIPT", "evaluation was not delivered by an original owned read")
        if isinstance(verified_evaluation, RawSopEvaluationV2):
            if not isinstance(ctx.basis, BoundRawBasis) or verified_evaluation.selection.scope != ctx.basis.scope:
                return _bad("SOP_BASIS_MISMATCH", "evaluation differs from raw basis")
        elif not isinstance(ctx.basis, StateOutputBasis) or verified_evaluation.selection.state != ctx.basis.state:
            return _bad("SOP_BASIS_MISMATCH", "evaluation differs from State basis")
        if any(claim.context not in contexts for claim in verified_evaluation.selection.contexts):
            return _bad("UNDELIVERED_DT_REFERENCE", "evaluation uses an undelivered context")
        raw = owner.sop_json(SopSourceRefV2.model_validate(verified_evaluation.selection.sop))
        if type(raw) is not bytes:
            return _bad("SOP_SOURCE_UNAVAILABLE", "controlled SOP bytes unavailable")
        sop = load_sop_definition_v2(raw)
        if sop_reference_v2(sop) != verified_evaluation.selection.sop:
            return _bad("SOP_SOURCE_MISMATCH", "SOP changed during material retrieval")
        evaluations[evaluation_ref], definitions[evaluation_ref] = verified_evaluation, sop
        for finding_step in verified_evaluation.steps:
            findings.extend(ObservedUnresolvedFinding(evaluation=evaluation_ref, step_id=finding_step.step_id, finding=fact)
                            for fact in finding_step.requirements
                            if fact.requirement_id in finding_step.mandatory_unknown or fact.status == "conflicted")
    if tuple(findings) != output.source_findings:
        return _bad("SOURCE_FINDING_SCOPE_MISMATCH", "all independently recomputed unresolved observations must remain exact")
    claims: list[ObservedVerificationClaim] = []
    for component in (*output.assessment.claims, *output.proposed_actions):
        if any(ref not in evidence for ref in component.evidence_refs):
            return _bad("UNDELIVERED_EVIDENCE_REFERENCE", "claim cites undelivered evidence")
        selected_sops: list[SopDefinitionV2] = []
        selected_contexts: list[DtContext | RawDtContext] = []
        for citation in component.sop_refs:
            evaluation = evaluations.get(citation.evaluation)
            step = next((item for item in evaluation.steps if item.step_id == citation.step_ref.step_id), None) if evaluation else None
            if evaluation is None or step is None or (
                citation.step_ref.sop_id, citation.step_ref.sop_data_version
            ) != (evaluation.selection.sop.sop_id, evaluation.selection.sop.sop_data_version):
                return _bad("UNVERIFIED_SOP_REFERENCE", "citation lacks an independently verified target")
            if isinstance(component, ObservedAction) and step.applicability != "applicable":
                return _bad("SOP_ACTION_NOT_PERMITTED", "SOP applicability or authority remains unresolved")
            selected_sops.append(definitions[citation.evaluation])
        for dt_citation in component.digital_twin_refs:
            graph = contexts.get(dt_citation.context)
            if graph is None:
                return _bad("UNVERIFIED_DT_REFERENCE", "dt_citation lacks a verified context")
            selected = graph.result if isinstance(graph, RawDtContext) else graph
            if not set(dt_citation.entity_ids).issubset(item.entity_id for item in selected.entities) or not set(
                dt_citation.relation_ids
            ).issubset(item.relation_id for item in selected.relations):
                return _bad("DT_REFERENCE_OUTSIDE_SCOPE", "dt_citation exceeds owned visible scope")
            if isinstance(component, ObservedAction) and (
                selected.resolution_status != "resolved" or not (dt_citation.entity_ids or dt_citation.relation_ids)
            ):
                return _bad("DT_ACTION_NOT_RESOLVED", "action requires resolved nonempty context")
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
        tuple({(item.schema_version, item.evidence_id): item for claim in assessment for item in claim.evidence}.values()),
        tuple({(item.sop_id, item.sop_data_version): item for claim in assessment for item in claim.sops}.values()),
        tuple({item.context_id: item for claim in assessment for item in claim.contexts}.values()),
    ))
    return ObservedValidation(output, tuple(claims), ())
