"""Check which sources the model can use before asking it for a plan."""

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.raw_evidence import raw_documents_equal, verify_raw_evidence
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.output.check_output_references import CommonSources
from incident_platform.output.reference_output import (
    CommonSopCitation,
    RawEvidenceScopeBasis,
    RawUnresolvedFinding,
)
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.output.semantic_payload import PayloadScope
from incident_platform.sop.evaluation import hash_sop_evaluation, load_sop_evaluation_json
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.raw_evaluation import RawSopEvaluationRef
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState, SopStepReference


def check_payload_scope(context: CommonOutputContext, sources: CommonSources,
                         saved_state: IncidentState | None) -> PayloadScope:
    selected = CommonOutputContext.model_validate(copy_source_values(context))
    steps: list[CommonSopCitation] = []
    findings: list[RawUnresolvedFinding] = []
    raw = isinstance(selected.basis, RawEvidenceScopeBasis)
    if raw:
        assert isinstance(selected.basis, RawEvidenceScopeBasis)
        if saved_state is not None or sources.raw_evidence is None:
            raise ValueError("Use the evidence reader alone for a request based only on evidence.")
        verify_raw_evidence(selected.basis.scope, sources.raw_evidence)
    else:
        if saved_state is None:
            raise ValueError("This request needs the saved incident state.")
        assert not isinstance(selected.basis, RawEvidenceScopeBasis)
        saved_state = parse_incident_state(copy_source_values(saved_state))
        verify_state_binding(selected.basis.state, saved_state)
    for reference in selected.dt_contexts:
        if isinstance(reference, RawDtContextRef):
            if sources.raw_context is None:
                raise ValueError("the raw evidence context reader is unavailable")
            actual = sources.raw_context.check_saved_context(RawDtContextRef.model_validate(copy_source_values(reference)))
            assert isinstance(selected.basis, RawEvidenceScopeBasis)
            if not raw_documents_equal(actual.request.scope, selected.basis.scope):
                raise ValueError("raw context differs from pre-call selection")
        else:
            if sources.state_context is None:
                raise ValueError("the incident context reader is unavailable")
            observed = sources.state_context.check_saved_context(DtContextArtifactRef.model_validate(copy_source_values(reference)))
            assert not isinstance(selected.basis, RawEvidenceScopeBasis)
            if observed.query.state != selected.basis.state:
                raise ValueError("The context is out of date for the state used by this call.")
    for evaluation_ref in selected.sop_evaluations:
        if isinstance(evaluation_ref, RawSopEvaluationRef):
            if sources.raw_sop is None:
                raise ValueError("the raw evidence SOP reader is unavailable")
            evaluation = sources.raw_sop.check_saved_context(RawSopEvaluationRef.model_validate(copy_source_values(evaluation_ref)))
            assert isinstance(selected.basis, RawEvidenceScopeBasis)
            if not raw_documents_equal(evaluation.selection.scope, selected.basis.scope) or not set(evaluation.selection.contexts).issubset(selected.dt_contexts):
                raise ValueError("raw evaluation differs from available pre-call selection")
            for step in evaluation.steps:
                steps.append(CommonSopCitation(evaluation=evaluation_ref, step_ref=SopStepReference(
                    sop_id=evaluation.selection.sop.sop_id,
                    step_set=evaluation.selection.sop.step_set, step_id=step.step_id,
                )))
                for finding in step.requirements:
                    if finding.requirement_id in step.mandatory_unknown or finding.status == "conflicted":
                        findings.append(RawUnresolvedFinding(evaluation=evaluation_ref, step_id=step.step_id, finding=finding))
        else:
            assert not isinstance(selected.basis, RawEvidenceScopeBasis)
            if sources.state_evaluation_reader is None or sources.state_sources is None:
                raise ValueError("the current SOP reader or its evidence is unavailable")
            original = sources.state_evaluation_reader.load(EvaluationRef.model_validate(copy_source_values(evaluation_ref)))
            if type(original) is not bytes:
                raise ValueError("current evaluation is unavailable")
            current = load_sop_evaluation_json(original)
            if current.evaluation_id != evaluation_ref.evaluation_id or hash_sop_evaluation(current) != evaluation_ref.artifact_hash or current.input.state != selected.basis.state:
                raise ValueError("evaluation differs from original pre-call identity/basis")
            current = recompute_sop_evaluation(current, saved_state=saved_state,
                source_reader=sources.state_sources, context_service=sources.state_context)
            # Only actually evaluated steps are selectable, never transition destinations.
            steps.extend(CommonSopCitation(evaluation=evaluation_ref, step_ref=step.step_ref)
                         for step in current.step_results)
    return PayloadScope(schema_id="semantic_payload_scope",
                        context=selected, sop_steps=tuple(steps), raw_findings=tuple(findings))
