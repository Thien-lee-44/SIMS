"""Check output against independent readers for evidence, SOP, and Digital Twin sources."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from incident_platform.common.validation import build_rule_pipeline
from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    EvaluationRef,
    SopSourceRef,
)
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.map_check_codes import (
    DT_REFERENCE_OUTSIDE_SCOPE,
    RAW_CONTEXT_MISMATCH,
)
from incident_platform.contracts.procedure_applicability import SOP_APPLIES
from incident_platform.contracts.procedure_check_codes import SOP_SOURCE_MISMATCH
from incident_platform.contracts.raw_evidence import (
    RawEvidenceReader,
    RawSourceError,
    raw_documents_equal,
    verify_raw_evidence,
)
from incident_platform.contracts.reply_check_codes import (
    DT_ACTION_NOT_RESOLVED,
    EVIDENCE_SCOPE_MISMATCH,
    INVALID_OUTPUT_ENVELOPE,
    OUTPUT_BASIS_MISMATCH,
    RAW_BASIS_MISMATCH,
    RAW_EVALUATION_MISMATCH,
    REPLY_TOO_LARGE,
    SOP_ACTION_NOT_PERMITTED,
    UNDELIVERED_EVIDENCE_REFERENCE,
    UNVERIFIED_DT_REFERENCE,
    UNVERIFIED_SOP_REFERENCE,
)
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.raw_context import (
    RawContextService,
    RawDtContext,
    RawDtContextRef,
)
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.model import OutputKind
from incident_platform.output.reference_output import (
    CommonAction,
    CommonClaim,
    CommonStructuredOutput,
    RawEvidenceScopeBasis,
    RawUnresolvedFinding,
)
from incident_platform.output.reference_output_context import (
    CommonOutputContext,
    parse_common_output,
)
from incident_platform.output.validation_rules import (
    action_has_resolved_context,
    check_run_counts,
    context_contains_cited_ids,
    find_evaluated_step,
    raw_output_exceeds_limit,
)
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import SopDefinition
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.raw_evaluation import (
    RawSopEvaluation,
    RawSopEvaluationRef,
    RawSourceService,
)
from incident_platform.sop.source_interfaces import SopEvaluationReader, SopSourceReader

if TYPE_CHECKING:
    from incident_platform.digital_twin.context_service import ContextService


@dataclass(frozen=True)
class CommonSources:
    """Source readers supplied by the application when it checks an output."""

    raw_evidence: RawEvidenceReader | None = None
    raw_sop: RawSourceService | None = None
    raw_context: RawContextService | None = None
    state_sources: SopSourceReader | None = None
    state_evaluation_reader: SopEvaluationReader | None = None
    state_context: ContextService | None = None


@dataclass(frozen=True)
class CommonVerificationClaim:
    claim_id: str
    statement: str
    original: CommonClaim | CommonAction
    evidence: tuple[AnyEvidenceRecord, ...]
    sops: tuple[SopDefinition, ...]
    contexts: tuple[DtContext | RawDtContext, ...]


@dataclass(frozen=True)
class CommonValidation:
    output: CommonStructuredOutput | None
    claims: tuple[CommonVerificationClaim, ...]
    violations: tuple[ContractViolation, ...]


def _reject_output(code: str, message: str) -> CommonValidation:
    return CommonValidation(None, (), (ContractViolation(code, (), message),))


def _check_output_basis(
    output: CommonStructuredOutput, context: CommonOutputContext
) -> tuple[ContractViolation, ...]:
    if (output.run_id, output.incident_id) == (
        context.run_id,
        context.incident_id,
    ) and raw_documents_equal(output.basis, context.basis):
        return ()
    return (
        ContractViolation(OUTPUT_BASIS_MISMATCH, (), "output differs from exact application basis"),
    )


_check_reference_output = build_rule_pipeline(
    _check_output_basis, check_run_counts, stop_on_error=True
)


def validate_common_output(
    candidate: object,
    context: CommonOutputContext,
    *,
    sources: CommonSources,
    saved_state: object | None = None,
) -> CommonValidation:
    # Copy the context before calling source readers so their changes cannot affect this check.
    ctx = CommonOutputContext.model_validate(context)
    if raw_output_exceeds_limit(candidate, ctx.bundle.policy.max_raw_output_chars):
        return _reject_output(REPLY_TOO_LARGE, "The raw reply is larger than the configured size limit.")
    try:
        output = parse_common_output(candidate)
    except InvalidJsonError:
        return _reject_output(INVALID_OUTPUT_ENVELOPE, "The model reply is not valid JSON.")
    except StructuredOutputValidationError as exc:
        return CommonValidation(None, (), tuple(exc.violations))
    errors = _check_reference_output(output, ctx)
    if errors:
        return CommonValidation(None, (), errors)
    if isinstance(ctx.basis, StateOutputBasis):
        from incident_platform.output.full_validator import FullOutputContext, validate_full_output

        if sources.state_sources is None:
            raise ValueError("independent State sources required")
        # Both State formats carry the same sources and rules. Reuse the State checks here.
        state_output = output.model_dump(mode="json", exclude={"raw_source_findings"})
        state_output["schema_id"] = OutputKind.STATE
        state_context = FullOutputContext(
            run_id=ctx.run_id,
            incident_id=ctx.incident_id,
            basis=ctx.basis,
            evidence_sources=ctx.evidence_sources,
            sop_evaluations=tuple(r for r in ctx.sop_evaluations if isinstance(r, EvaluationRef)),
            dt_contexts=tuple(r for r in ctx.dt_contexts if isinstance(r, DtContextArtifactRef)),
            counts=ctx.counts,
            policy=ctx.bundle.policy,
            handoff_decision_requested=ctx.bundle.handoff_decision_requested,
        )
        checked = validate_full_output(
            state_output,
            state_context,
            saved_state=saved_state,
            source_reader=sources.state_sources,
            context_service=sources.state_context,
            evaluation_reader=sources.state_evaluation_reader,
        )
        if not checked.is_valid:
            return CommonValidation(None, (), checked.violations)
        claims = tuple(
            CommonVerificationClaim(
                c.claim_id,
                c.statement,
                CommonClaim.model_validate(c.original.model_dump())
                if hasattr(c.original, "statement")
                else CommonAction.model_validate(c.original.model_dump()),
                c.evidence,
                c.sops,
                c.contexts,
            )
            for c in checked.claims
        )
        return CommonValidation(output, claims, ())
    if saved_state is not None:
        return _reject_output(RAW_BASIS_MISMATCH, "Use the evidence reader alone for a reply based only on evidence.")
    try:
        return _check_raw_sources(output, ctx, sources)
    except RawSourceError as exc:
        return _reject_output(exc.code, "raw source failed independent recomputation")


def _check_raw_sources(
    output: CommonStructuredOutput, ctx: CommonOutputContext, sources: CommonSources
) -> CommonValidation:
    assert isinstance(ctx.basis, RawEvidenceScopeBasis)
    if sources.raw_evidence is None:
        raise ValueError("the output check needs an evidence reader")
    scope = ctx.basis.scope
    records = verify_raw_evidence(scope, sources.raw_evidence)
    refs = tuple(
        EvidenceSourceRef(
            schema_id=r.schema_id,
            run_id=ctx.run_id,
            evidence_id=r.evidence_id,
        )
        for r in records
    )
    if refs != ctx.evidence_sources:
        return _reject_output(
            EVIDENCE_SCOPE_MISMATCH, "catalogue is not the complete ordered ingestion selection"
        )
    evidence = dict(zip(refs, records, strict=True))
    evaluations: dict[RawSopEvaluationRef, RawSopEvaluation] = {}
    definitions: dict[RawSopEvaluationRef, SopDefinition] = {}
    contexts: dict[RawDtContextRef, RawDtContext] = {}
    findings: list[RawUnresolvedFinding] = []
    for context_ref in ctx.dt_contexts:
        assert isinstance(context_ref, RawDtContextRef)
        if sources.raw_context is None:
            raise ValueError("the output check needs a Digital Twin context reader")
        context_document = sources.raw_context.check_saved_context(context_ref)
        if not raw_documents_equal(context_document.request.scope, scope):
            return _reject_output(
                RAW_CONTEXT_MISMATCH, "context differs from exact raw selection"
            )
        contexts[context_ref] = context_document
    for ref in ctx.sop_evaluations:
        assert isinstance(ref, RawSopEvaluationRef)
        if sources.raw_sop is None:
            raise ValueError("the output check needs an SOP reader")
        actual = sources.raw_sop.check_saved_context(ref)
        if not raw_documents_equal(actual.selection.scope, scope) or not set(
            actual.selection.contexts
        ).issubset(contexts):
            return _reject_output(
                RAW_EVALUATION_MISMATCH, "evaluation differs from delivered source scope"
            )
        # Give the reader a separate copy so it cannot change the expected reference.
        expected_sop = SopSourceRef.model_validate(copy_source_values(actual.selection.sop))
        selector = SopSourceRef.model_validate(copy_source_values(expected_sop))
        raw = sources.raw_sop.sources.sop_json(selector)
        if type(raw) is not bytes:
            raise ValueError("independent SOP unavailable")
        definition = load_sop_definition_json(raw)
        if (definition.sop_id, definition.step_set) != (
            expected_sop.sop_id,
            expected_sop.step_set,
        ) or asdict(hash_sop_definition(definition)) != expected_sop.artifact_hash.model_dump():
            return _reject_output(SOP_SOURCE_MISMATCH, "SOP changed during material retrieval")
        evaluations[ref], definitions[ref] = actual, definition
        for finding_step in actual.steps:
            for finding in finding_step.requirements:
                if (
                    finding.requirement_id in finding_step.mandatory_unknown
                    or finding.status == "conflicted"
                ):
                    findings.append(
                        RawUnresolvedFinding(
                            evaluation=ref, step_id=finding_step.step_id, finding=finding
                        )
                    )
    # Compare findings in the same order as the selected evaluations, steps, and requirements.
    if tuple(findings) != output.raw_source_findings:
        return _reject_output(
            "RAW_UNRESOLVED_SCOPE_MISMATCH",
            "all recomputed unresolved source findings must remain exact",
        )
    claims: list[CommonVerificationClaim] = []
    components: tuple[CommonClaim | CommonAction, ...] = (
        *output.assessment.claims,
        *output.proposed_actions,
    )
    for component in components:
        if any(ref not in evidence for ref in component.evidence_refs):
            return _reject_output(
                UNDELIVERED_EVIDENCE_REFERENCE, "claim cites evidence outside saved selection"
            )
        sops, graph = [], []
        for citation in component.sop_refs:
            assert isinstance(citation.evaluation, RawSopEvaluationRef)
            step = find_evaluated_step(evaluations.get(citation.evaluation), citation)
            if step is None:
                return _reject_output(
                    UNVERIFIED_SOP_REFERENCE,
                    "claim lacks an independently recomputed targeted step",
                )
            if isinstance(component, CommonAction) and step.applicability != SOP_APPLIES:
                return _reject_output(
                    SOP_ACTION_NOT_PERMITTED, "step applicability or authority is unresolved"
                )
            sops.append(definitions[citation.evaluation])
        for dt_citation in component.digital_twin_refs:
            assert isinstance(dt_citation.context, RawDtContextRef)
            context = contexts.get(dt_citation.context)
            if context is None:
                return _reject_output(
                    UNVERIFIED_DT_REFERENCE, "context is not independently verified"
                )
            selected = context.result
            if not context_contains_cited_ids(selected, dt_citation):
                return _reject_output(
                    DT_REFERENCE_OUTSIDE_SCOPE, "context IDs exceed permitted selection"
                )
            if isinstance(component, CommonAction) and not action_has_resolved_context(
                selected, dt_citation
            ):
                return _reject_output(
                    DT_ACTION_NOT_RESOLVED, "action requires resolved nonempty context"
                )
            graph.append(context)
        claims.append(
            CommonVerificationClaim(
                component.claim_id,
                component.statement
                if isinstance(component, CommonClaim)
                else component.description,
                component,
                tuple(evidence[r] for r in component.evidence_refs),
                tuple(sops),
                tuple(graph),
            )
        )
    assessment = claims[: len(output.assessment.claims)]
    summary = CommonClaim(
        claim_id="assessment-summary",
        statement=output.assessment.summary,
        evidence_refs=tuple(dict.fromkeys(r for c in assessment for r in c.original.evidence_refs)),
        sop_refs=tuple(dict.fromkeys(r for c in assessment for r in c.original.sop_refs)),
        digital_twin_refs=tuple(
            dict.fromkeys(r for c in assessment for r in c.original.digital_twin_refs)
        ),
    )
    claims.append(
        CommonVerificationClaim(
            summary.claim_id,
            summary.statement,
            summary,
            tuple(
                {
                    (e.schema_id, e.evidence_id): e for c in assessment for e in c.evidence
                }.values()
            ),
            tuple({(s.sop_id, s.step_set): s for c in assessment for s in c.sops}.values()),
            tuple({g.context_id: g for c in assessment for g in c.contexts}.values()),
        )
    )
    return CommonValidation(output, tuple(claims), ())
