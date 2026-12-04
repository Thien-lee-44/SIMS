"""Check SOP steps with approved location and evidence sources."""

from collections import defaultdict
from typing import Final, Protocol

from incident_platform.contracts.procedure_check_codes import INVALID_SOURCE_SPEC
from incident_platform.contracts.raw_evidence import (
    EVIDENCE_IDENTITY_MISMATCH,
    RawEvidenceReader,
    RawSourceError,
    raw_documents_equal,
    verify_raw_evidence,
)
from incident_platform.contracts.reply_check_codes import EVIDENCE_SCOPE_MISMATCH
from incident_platform.digital_twin.context import hash_dt_context, parse_dt_context
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.query_model import GraphSelection
from incident_platform.digital_twin.raw_context import RawContextService, raw_context_reference
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.evidence_facts import resolve_evidence_fact
from incident_platform.sop.location_access import check_raw_current_access, check_visible_proof
from incident_platform.sop.location_definition import (
    CaseProcedureRef,
    CaseProcedureRequirement,
    CaseSourceProcedure,
    LocationRequirement,
    case_procedure_reference,
    load_case_source_procedure,
)
from incident_platform.sop.location_evaluation_io import (
    case_evaluation_reference,
    load_raw_case_evaluation,
    load_state_case_evaluation,
)
from incident_platform.sop.location_facts import (
    ContextObservation,
    context_fact,
    evaluate_steps,
    raw_evidence_fact,
    unknown,
)
from incident_platform.sop.location_models import (
    CaseFactFinding,
    RawCaseEvaluationRef,
    RawCaseSopEvaluation,
    RawCaseSourceSelection,
    StateCaseEvaluationRef,
    StateCaseSopEvaluation,
    StateCaseSourceSelection,
)
from incident_platform.sop.raw_evaluation import SopCheckKind
from incident_platform.state.binding import StateBinding, verify_state_binding
from incident_platform.state.loader import load_incident_state_json

SOP_LOCATION_CONTEXT_MISMATCH: Final = "CONTEXT_MISMATCH"


class CaseProcedureReader(Protocol):
    """Read procedures from the source configured by the app."""

    def sop_json(self, reference: CaseProcedureRef) -> bytes | None: ...


class RawCaseEvaluationReader(Protocol):
    """Read the candidate SOP results saved for this run. Treat run history as read only."""

    def evaluation_json(self, reference: RawCaseEvaluationRef) -> bytes | None: ...


class StateCaseSources(CaseProcedureReader, Protocol):
    def state_json(self, binding: StateBinding) -> bytes | None: ...
    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None: ...


class StateCaseEvaluationReader(Protocol):
    def evaluation_json(self, reference: StateCaseEvaluationRef) -> bytes | None: ...


def _bytes(raw: bytes | None) -> bytes:
    if type(raw) is not bytes:
        raise RawSourceError("SOURCE_UNAVAILABLE", "independent source bytes unavailable")
    return raw


def _sop(reference: CaseProcedureRef, reader: CaseProcedureReader) -> CaseSourceProcedure:
    selected = CaseProcedureRef.model_validate(reference)
    sop = load_case_source_procedure(_bytes(reader.sop_json(CaseProcedureRef.model_validate(selected))))
    if not raw_documents_equal(case_procedure_reference(sop), selected):
        raise RawSourceError("SOP_IDENTITY_MISMATCH", "The SOP does not match the selected source.")
    return sop


def _check_contexts(contexts: list[ContextObservation]) -> None:
    if len({c.reference.context_id for c in contexts}) != len(contexts):
        raise RawSourceError(SOP_LOCATION_CONTEXT_MISMATCH, "The selected context IDs must be unique.")
    if len({c.result.query.map_ref for c in contexts}) > 1:
        raise RawSourceError(SOP_LOCATION_CONTEXT_MISMATCH, "All contexts in one check must come from the same map.")


class RawCaseSopService:
    def __init__(
        self, *, evidence: RawEvidenceReader, sources: CaseProcedureReader, contexts: RawContextService | None
    ) -> None:
        self.evidence, self.sources, self.contexts = evidence, sources, contexts

    def evaluate(self, evaluation_id: str, selection: RawCaseSourceSelection) -> RawCaseSopEvaluation:
        selected = RawCaseSourceSelection.model_validate(selection)
        records = verify_raw_evidence(selected.scope, self.evidence)
        sop = _sop(selected.sop, self.sources)
        observations = []
        for claim in selected.contexts:
            if self.contexts is None:
                raise RawSourceError("CONTEXT_UNAVAILABLE", "The check needs a context reader for raw evidence.")
            saved = self.contexts.check_saved_context(
                type(claim.context).model_validate(claim.context)
            )
            if not raw_documents_equal(raw_context_reference(saved), claim.context):
                raise RawSourceError(SOP_LOCATION_CONTEXT_MISMATCH, "The saved context does not match the reference.")
            if not raw_documents_equal(saved.request.scope, selected.scope) or not (
                raw_documents_equal(saved.request.query, claim.query)
            ):
                raise RawSourceError(SOP_LOCATION_CONTEXT_MISMATCH, "The context used a different evidence selection or query.")
            current = check_raw_current_access(self.contexts, saved.request)
            check_visible_proof(current, saved.result)
            observations.append(ContextObservation(claim.context, saved.result))
        _check_contexts(observations)

        def resolve(requirement: CaseProcedureRequirement) -> CaseFactFinding:
            if requirement.kind == "authority":
                return unknown(requirement)
            if requirement.kind == "context":
                return context_fact(requirement, tuple(observations))
            return raw_evidence_fact(requirement, records, selected.scope.selection.run_id)

        return RawCaseSopEvaluation(
            schema_id=SopCheckKind.EVIDENCE_LOCATION,
            evaluation_id=evaluation_id,
            selection=selected,
            steps=evaluate_steps(sop, selected.step_ids, resolve),
        )

    def check_saved_context(
        self, reference: RawCaseEvaluationRef, reader: RawCaseEvaluationReader
    ) -> RawCaseSopEvaluation:
        ref = RawCaseEvaluationRef.model_validate(reference)
        saved = load_raw_case_evaluation(
            _bytes(reader.evaluation_json(RawCaseEvaluationRef.model_validate(ref)))
        )
        if not raw_documents_equal(case_evaluation_reference(saved), ref):
            raise RawSourceError("EVALUATION_MISMATCH", "The saved procedure check does not match the reference.")
        actual = self.evaluate(saved.evaluation_id, saved.selection)
        if not raw_documents_equal(actual, saved):
            raise RawSourceError("EVALUATION_MISMATCH", "Checking the procedure again gave a different result.")
        return actual


class StateCaseSopService:
    def __init__(self, *, sources: StateCaseSources, contexts: ContextService | None) -> None:
        self.sources, self.contexts = sources, contexts

    def evaluate(self, evaluation_id: str, selection: StateCaseSourceSelection) -> StateCaseSopEvaluation:
        selected = StateCaseSourceSelection.model_validate(selection)
        state = load_incident_state_json(
            _bytes(self.sources.state_json(StateBinding.model_validate(selected.state)))
        )
        verify_state_binding(selected.state, state)
        expected = {(r.run_id, r.evidence_id) for r in state.evidence_refs}
        supplied = {(r.run_id, r.evidence_id) for r in selected.evidence_sources}
        if supplied != expected or len(supplied) != len(selected.evidence_sources):
            raise RawSourceError(EVIDENCE_SCOPE_MISMATCH, "complete State evidence required")
        grouped: dict[str, list[AnyEvidenceRecord]] = defaultdict(list)
        for reference in selected.evidence_sources:
            record = load_evidence_json(
                _bytes(self.sources.evidence_json(EvidenceSourceRef.model_validate(reference)))
            )
            if (record.evidence_id, record.schema_id) != (
                reference.evidence_id,
                reference.schema_id,
            ):
                raise RawSourceError(EVIDENCE_IDENTITY_MISMATCH, "The saved evidence does not match the selected records.")
            grouped[record.source_id].append(record)
        records = {key: tuple(value) for key, value in grouped.items()}
        sop = _sop(selected.sop, self.sources)
        observations = []
        for claim in selected.contexts:
            if self.contexts is None:
                raise RawSourceError("CONTEXT_UNAVAILABLE", "The check needs an incident context reader.")
            saved = parse_dt_context(
                self.contexts.check_saved_context(type(claim.context).model_validate(claim.context))
            )
            if saved.query.state != selected.state or not raw_documents_equal(
                saved.query.to_graph_query(), claim.query
            ):
                raise RawSourceError(SOP_LOCATION_CONTEXT_MISMATCH, "The context used a different incident state or query.")
            if saved.context_id != claim.context.context_id or (
                hash_dt_context(saved).value != claim.context.artifact_hash.value
            ):
                raise RawSourceError(SOP_LOCATION_CONTEXT_MISMATCH, "The saved context does not match the reference.")
            result = GraphSelection(
                query=saved.query.to_graph_query(),
                map_data_as_of=saved.map_data_as_of,
                scope_complete=saved.scope_complete,
                entities=saved.entities,
                relations=saved.relations,
                location=saved.location,
                issues=saved.issues,
                source_age=saved.source_age,
                resolution_status=saved.resolution_status,
            )
            current = self.contexts.check_current_access(saved.query)
            check_visible_proof(current, result)
            observations.append(ContextObservation(claim.context, result))
        _check_contexts(observations)

        def resolve(requirement: CaseProcedureRequirement) -> CaseFactFinding:
            if requirement.kind == "authority":
                return unknown(requirement)
            if requirement.kind == "context":
                return context_fact(requirement, tuple(observations))
            if isinstance(requirement, LocationRequirement):
                raise RawSourceError(INVALID_SOURCE_SPEC, "location requires context kind")
            binding = resolve_evidence_fact(requirement, state, records)
            return CaseFactFinding.model_validate(
                {
                    "requirement_id": requirement.requirement_id,
                    "status": binding.status,
                    "value": binding.value if binding.status == "known" else None,
                    "source_refs": binding.source_refs,
                    "conflict_refs": binding.conflict_refs,
                    "reason_code": binding.reason_code,
                }
            )

        return StateCaseSopEvaluation(
            schema_id=SopCheckKind.STATE_LOCATION,
            evaluation_id=evaluation_id,
            selection=selected,
            steps=evaluate_steps(sop, selected.step_ids, resolve),
        )

    def check_saved_context(
        self, reference: StateCaseEvaluationRef, reader: StateCaseEvaluationReader
    ) -> StateCaseSopEvaluation:
        ref = StateCaseEvaluationRef.model_validate(reference)
        saved = load_state_case_evaluation(
            _bytes(reader.evaluation_json(StateCaseEvaluationRef.model_validate(ref)))
        )
        if not raw_documents_equal(case_evaluation_reference(saved), ref):
            raise RawSourceError("EVALUATION_MISMATCH", "The saved procedure check does not match the reference.")
        actual = self.evaluate(saved.evaluation_id, saved.selection)
        if not raw_documents_equal(actual, saved):
            raise RawSourceError("EVALUATION_MISMATCH", "Checking the procedure again gave a different result.")
        return actual
