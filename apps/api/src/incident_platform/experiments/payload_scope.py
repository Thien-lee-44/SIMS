"""Freeze native source selectors before inference using independent actual owners."""

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.raw_evidence import raw_documents_equal, verify_raw_evidence
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.experiments.semantic_payload import PayloadScope
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_model import (
    BoundRawBasis,
    CommonSopCitation,
    RawUnresolvedFinding,
)
from incident_platform.output.common_validator import CommonSources
from incident_platform.sop.evaluation import hash_sop_evaluation, load_sop_evaluation_json
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.raw_sources import RawSopEvaluationRef
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState, SopStepReference


def freeze_payload_scope(context: CommonOutputContext, sources: CommonSources,
                         retained_state: IncidentState | None) -> PayloadScope:
    selected = CommonOutputContext.model_validate(source_snapshot(context))
    steps: list[CommonSopCitation] = []
    findings: list[RawUnresolvedFinding] = []
    raw = isinstance(selected.basis, BoundRawBasis)
    if raw:
        assert isinstance(selected.basis, BoundRawBasis)
        if retained_state is not None or sources.raw_evidence is None:
            raise ValueError("raw payload binding requires ingestion ownership and no State")
        verify_raw_evidence(selected.basis.scope, sources.raw_evidence)
    else:
        if retained_state is None:
            raise ValueError("State payload binding requires actual retained State")
        assert not isinstance(selected.basis, BoundRawBasis)
        retained_state = parse_incident_state(source_snapshot(retained_state))
        verify_state_binding(selected.basis.state, retained_state)
    for reference in selected.dt_contexts:
        if isinstance(reference, RawDtContextRef):
            if sources.raw_context is None:
                raise ValueError("raw context owner unavailable")
            actual = sources.raw_context.verify_retained(RawDtContextRef.model_validate(source_snapshot(reference)))
            assert isinstance(selected.basis, BoundRawBasis)
            if not raw_documents_equal(actual.request.scope, selected.basis.scope):
                raise ValueError("raw context differs from pre-call selection")
        else:
            if sources.state_context is None:
                raise ValueError("State context owner unavailable")
            observed = sources.state_context.verify_retained(DtContextArtifactRef.model_validate(source_snapshot(reference)))
            assert not isinstance(selected.basis, BoundRawBasis)
            if observed.query.state != selected.basis.state:
                raise ValueError("context is not fresh for pre-call State")
    for evaluation_ref in selected.sop_evaluations:
        if isinstance(evaluation_ref, RawSopEvaluationRef):
            if sources.raw_sop is None:
                raise ValueError("raw evaluation owner unavailable")
            evaluation = sources.raw_sop.verify_retained(RawSopEvaluationRef.model_validate(source_snapshot(evaluation_ref)))
            assert isinstance(selected.basis, BoundRawBasis)
            if not raw_documents_equal(evaluation.selection.scope, selected.basis.scope) or not set(evaluation.selection.contexts).issubset(selected.dt_contexts):
                raise ValueError("raw evaluation differs from available pre-call selection")
            for step in evaluation.steps:
                steps.append(CommonSopCitation(evaluation=evaluation_ref, step_ref=SopStepReference(
                    sop_id=evaluation.selection.sop.sop_id,
                    sop_data_version=evaluation.selection.sop.sop_data_version, step_id=step.step_id,
                )))
                for finding in step.requirements:
                    if finding.requirement_id in step.mandatory_unknown or finding.status == "conflicted":
                        findings.append(RawUnresolvedFinding(evaluation=evaluation_ref, step_id=step.step_id, finding=finding))
        else:
            assert not isinstance(selected.basis, BoundRawBasis)
            if sources.state_evaluation_owner is None or sources.state_sources is None:
                raise ValueError("independent current evaluation owner unavailable")
            original = sources.state_evaluation_owner.load(EvaluationRef.model_validate(source_snapshot(evaluation_ref)))
            if type(original) is not bytes:
                raise ValueError("current evaluation is unavailable")
            current = load_sop_evaluation_json(original)
            if current.evaluation_id != evaluation_ref.evaluation_id or hash_sop_evaluation(current) != evaluation_ref.artifact_hash or current.input.state != selected.basis.state:
                raise ValueError("evaluation differs from original pre-call identity/basis")
            current = recompute_sop_evaluation(current, retained_state=retained_state,
                source_reader=sources.state_sources, context_service=sources.state_context)
            # Only actually evaluated steps are selectable, never transition destinations.
            steps.extend(CommonSopCitation(evaluation=evaluation_ref, step_ref=step.step_ref)
                         for step in current.step_results)
    return PayloadScope(schema_id="semantic_payload_scope", schema_version="1.0.0",
                        context=selected, sop_steps=tuple(steps), raw_findings=tuple(findings))
