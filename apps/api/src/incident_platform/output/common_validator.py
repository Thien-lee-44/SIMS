"""Output3 source gate; raw services never construct an IncidentState."""

from dataclasses import asdict, dataclass

from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    EvaluationRef,
    SopSourceRef,
)
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.raw_evidence import (
    RawEvidenceOwner,
    RawSourceError,
    raw_documents_equal,
    verify_raw_evidence,
)
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.raw_context import (
    RawContextService,
    RawDtContext,
    RawDtContextRef,
)
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.output.common_context import CommonOutputContext, parse_common_output
from incident_platform.output.common_model import (
    BoundRawBasis,
    CommonAction,
    CommonClaim,
    CommonStructuredOutput,
    RawUnresolvedFinding,
)
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.full_validator import FullOutputContext, validate_full_output
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.model import SopDefinition
from incident_platform.sop.raw_sources import (
    RawSopEvaluation,
    RawSopEvaluationRef,
    RawSourceService,
)
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader


@dataclass(frozen=True)
class CommonSources:
    """Installed owners; no serialized configuration installs these capabilities."""

    raw_evidence: RawEvidenceOwner | None = None
    raw_sop: RawSourceService | None = None
    raw_context: RawContextService | None = None
    state_sources: SopSourceReader | None = None
    state_evaluation_owner: EvaluationOwner | None = None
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


def _bad(code: str, message: str) -> CommonValidation:
    return CommonValidation(None, (), (ContractViolation(code, (), message),))


def validate_common_output(
    candidate: object,
    context: CommonOutputContext,
    *,
    sources: CommonSources,
    retained_state: object | None = None,
) -> CommonValidation:
    # Snapshot everything before invoking installed source callbacks.
    ctx = CommonOutputContext.model_validate(context)
    if (
        isinstance(candidate, str | bytes)
        and len(candidate) > ctx.bundle.policy.max_raw_output_chars
    ):
        return _bad("OUTPUT_TOO_LARGE", "raw output exceeds the explicit admission bound")
    try:
        output = parse_common_output(candidate)
    except (InvalidJsonError, EnvelopeError):
        return _bad("INVALID_OUTPUT_ENVELOPE", "invalid exact output3 JSON or envelope")
    except StructuredOutputValidationError as exc:
        return CommonValidation(None, (), tuple(exc.violations))
    if (output.run_id, output.incident_id) != (
        ctx.run_id,
        ctx.incident_id,
    ) or not raw_documents_equal(output.basis, ctx.basis):
        return _bad("OUTPUT_BASIS_MISMATCH", "output differs from exact application basis")
    for count, limit in (
        (ctx.counts.retrieval_count, ctx.bundle.policy.max_retrievals),
        (ctx.counts.replan_count, ctx.bundle.policy.max_replans),
        (ctx.counts.agent_call_count, ctx.bundle.policy.max_agent_calls),
    ):
        if count > limit:
            return _bad("EXECUTION_BOUND_EXCEEDED", "execution exceeds the pinned policy")
    if isinstance(ctx.basis, StateOutputBasis):
        if sources.state_sources is None:
            raise ValueError("independent State sources required")
        # Lossless State-only compatibility projection reuses the proven source gates.
        # No raw output is ever lowered or represented as State.
        old = output.model_dump(mode="json", exclude={"raw_source_findings"})
        old["schema_version"] = "2.0.0"
        old_context = FullOutputContext(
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
            old,
            old_context,
            retained_state=retained_state,
            source_reader=sources.state_sources,
            context_service=sources.state_context,
            evaluation_owner=sources.state_evaluation_owner,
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
    if retained_state is not None:
        return _bad("RAW_BASIS_MISMATCH", "raw acceptance cannot read hidden State")
    try:
        return _raw(output, ctx, sources)
    except RawSourceError as exc:
        return _bad(exc.code, "raw source failed independent recomputation")


def _raw(
    output: CommonStructuredOutput, ctx: CommonOutputContext, sources: CommonSources
) -> CommonValidation:
    assert isinstance(ctx.basis, BoundRawBasis)
    if sources.raw_evidence is None:
        raise ValueError("independent ingestion owner required")
    scope = ctx.basis.scope
    records = verify_raw_evidence(scope, sources.raw_evidence)
    refs = tuple(
        EvidenceSourceRef(
            schema_id=r.schema_id,
            schema_version=r.schema_version,
            run_id=ctx.run_id,
            evidence_id=r.evidence_id,
        )
        for r in records
    )
    if refs != ctx.evidence_sources:
        return _bad(
            "EVIDENCE_SCOPE_MISMATCH", "catalogue is not the complete ordered ingestion selection"
        )
    evidence = dict(zip(refs, records, strict=True))
    evaluations: dict[RawSopEvaluationRef, RawSopEvaluation] = {}
    definitions: dict[RawSopEvaluationRef, SopDefinition] = {}
    contexts: dict[RawDtContextRef, RawDtContext] = {}
    findings: list[RawUnresolvedFinding] = []
    for context_ref in ctx.dt_contexts:
        assert isinstance(context_ref, RawDtContextRef)
        if sources.raw_context is None:
            raise ValueError("independent raw context owner required")
        context_document = sources.raw_context.verify_retained(context_ref)
        if not raw_documents_equal(context_document.request.scope, scope):
            return _bad("RAW_CONTEXT_MISMATCH", "context differs from exact raw selection")
        contexts[context_ref] = context_document
    for ref in ctx.sop_evaluations:
        assert isinstance(ref, RawSopEvaluationRef)
        if sources.raw_sop is None:
            raise ValueError("independent raw SOP owner required")
        actual = sources.raw_sop.verify_retained(ref)
        if not raw_documents_equal(actual.selection.scope, scope) or not set(
            actual.selection.contexts
        ).issubset(contexts):
            return _bad("RAW_EVALUATION_MISMATCH", "evaluation differs from delivered source scope")
        # Keep the verified expectation outside the callback object graph.
        # Frozen models alone do not protect nested attributes from a source port.
        expected_sop = SopSourceRef.model_validate(source_snapshot(actual.selection.sop))
        selector = SopSourceRef.model_validate(source_snapshot(expected_sop))
        raw = sources.raw_sop.sources.sop_json(selector)
        if type(raw) is not bytes:
            raise ValueError("independent SOP unavailable")
        definition = load_sop_definition_json(raw)
        if (definition.sop_id, definition.sop_data_version) != (
            expected_sop.sop_id,
            expected_sop.sop_data_version,
        ) or asdict(hash_sop_definition(definition)) != expected_sop.artifact_hash.model_dump():
            return _bad("SOP_SOURCE_MISMATCH", "SOP changed during material retrieval")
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
    # This sequence is application selection/step/requirement order, not a State catalogue.
    if tuple(findings) != output.raw_source_findings:
        return _bad(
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
            return _bad(
                "UNDELIVERED_EVIDENCE_REFERENCE", "claim cites evidence outside retained selection"
            )
        sops, graph = [], []
        for citation in component.sop_refs:
            assert isinstance(citation.evaluation, RawSopEvaluationRef)
            evaluation = evaluations.get(citation.evaluation)
            step = (
                next((s for s in evaluation.steps if s.step_id == citation.step_ref.step_id), None)
                if evaluation
                else None
            )
            if (
                evaluation is None
                or step is None
                or (citation.step_ref.sop_id, citation.step_ref.sop_data_version)
                != (evaluation.selection.sop.sop_id, evaluation.selection.sop.sop_data_version)
            ):
                return _bad(
                    "UNVERIFIED_SOP_REFERENCE",
                    "claim lacks an independently recomputed targeted step",
                )
            if isinstance(component, CommonAction) and step.applicability != "applicable":
                return _bad(
                    "SOP_ACTION_NOT_PERMITTED", "step applicability or authority is unresolved"
                )
            sops.append(definitions[citation.evaluation])
        for dt_citation in component.digital_twin_refs:
            assert isinstance(dt_citation.context, RawDtContextRef)
            context = contexts.get(dt_citation.context)
            if context is None:
                return _bad("UNVERIFIED_DT_REFERENCE", "context is not independently verified")
            selected = context.result
            if not set(dt_citation.entity_ids).issubset(
                e.entity_id for e in selected.entities
            ) or not set(dt_citation.relation_ids).issubset(
                r.relation_id for r in selected.relations
            ):
                return _bad("DT_REFERENCE_OUTSIDE_SCOPE", "context IDs exceed permitted selection")
            if isinstance(component, CommonAction) and (
                selected.resolution_status != "resolved"
                or not (dt_citation.entity_ids or dt_citation.relation_ids)
            ):
                return _bad("DT_ACTION_NOT_RESOLVED", "action requires resolved nonempty context")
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
                    (e.schema_version, e.evidence_id): e for c in assessment for e in c.evidence
                }.values()
            ),
            tuple({(s.sop_id, s.sop_data_version): s for c in assessment for s in c.sops}.values()),
            tuple({g.context_id: g for c in assessment for g in c.contexts}.values()),
        )
    )
    return CommonValidation(output, tuple(claims), ())
