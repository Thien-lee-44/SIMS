"""Independently owned v2 source assessments; no State writes or acceptance authority."""

from collections import defaultdict
from typing import Protocol

from incident_platform.contracts.raw_evidence import (
    RawEvidenceOwner,
    RawSourceError,
    raw_documents_equal,
    verify_raw_evidence,
)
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
    LocationRequirement,
    RequirementV2,
    SopDefinitionV2,
    SopSourceRefV2,
    load_sop_definition_v2,
    sop_reference_v2,
)
from incident_platform.sop.location_facts import (
    ContextObservation,
    context_fact,
    evaluate_steps,
    raw_evidence_fact,
    unknown,
)
from incident_platform.sop.location_io import (
    evaluation_reference_v2,
    load_raw_evaluation_v2,
    load_state_evaluation_v2,
)
from incident_platform.sop.location_models import (
    EvaluationRefV2,
    FactFindingV2,
    RawEvaluationRefV2,
    RawSopEvaluationV2,
    RawSourceSelectionV2,
    SopEvaluationV2,
    StateSourceSelectionV2,
)
from incident_platform.state.binding import StateBinding, verify_state_binding
from incident_platform.state.loader import load_incident_state_json


class SopOwnerV2(Protocol):
    """Installed controlled-source owner, never selected by an input artifact."""

    def sop_json(self, reference: SopSourceRefV2) -> bytes | None: ...


class RawEvaluationOwnerV2(Protocol):
    """Current retained candidates only; no canonical-history promotion."""

    def evaluation_json(self, reference: RawEvaluationRefV2) -> bytes | None: ...


class StateSourcesV2(SopOwnerV2, Protocol):
    def state_json(self, binding: StateBinding) -> bytes | None: ...
    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None: ...


class StateEvaluationOwnerV2(Protocol):
    def evaluation_json(self, reference: EvaluationRefV2) -> bytes | None: ...


def _bytes(raw: bytes | None) -> bytes:
    if type(raw) is not bytes:
        raise RawSourceError("SOURCE_UNAVAILABLE", "independent source bytes unavailable")
    return raw


def _sop(reference: SopSourceRefV2, owner: SopOwnerV2) -> SopDefinitionV2:
    selected = SopSourceRefV2.model_validate(reference)
    sop = load_sop_definition_v2(_bytes(owner.sop_json(SopSourceRefV2.model_validate(selected))))
    if not raw_documents_equal(sop_reference_v2(sop), selected):
        raise RawSourceError("SOP_IDENTITY_MISMATCH", "owned SOP differs from selected source")
    return sop


def _check_contexts(contexts: list[ContextObservation]) -> None:
    if len({c.reference.context_id for c in contexts}) != len(contexts):
        raise RawSourceError("CONTEXT_MISMATCH", "duplicate retained context identity")
    if len({c.result.query.snapshot for c in contexts}) > 1:
        raise RawSourceError("CONTEXT_MISMATCH", "one evaluation requires one snapshot")


class RawSourceServiceV2:
    def __init__(
        self, *, evidence: RawEvidenceOwner, sources: SopOwnerV2, contexts: RawContextService | None
    ) -> None:
        self.evidence, self.sources, self.contexts = evidence, sources, contexts

    def evaluate(self, evaluation_id: str, selection: RawSourceSelectionV2) -> RawSopEvaluationV2:
        selected = RawSourceSelectionV2.model_validate(selection)
        records = verify_raw_evidence(selected.scope, self.evidence)
        sop = _sop(selected.sop, self.sources)
        observations = []
        for claim in selected.contexts:
            if self.contexts is None:
                raise RawSourceError("CONTEXT_UNAVAILABLE", "raw context owner is required")
            retained = self.contexts.verify_retained(
                type(claim.context).model_validate(claim.context)
            )
            if not raw_documents_equal(raw_context_reference(retained), claim.context):
                raise RawSourceError("CONTEXT_MISMATCH", "context differs from exact reference")
            if not raw_documents_equal(retained.request.scope, selected.scope) or not (
                raw_documents_equal(retained.request.query, claim.query)
            ):
                raise RawSourceError("CONTEXT_MISMATCH", "context differs from exact scope/query")
            current = check_raw_current_access(self.contexts, retained.request)
            check_visible_proof(current, retained.result)
            observations.append(ContextObservation(claim.context, retained.result))
        _check_contexts(observations)

        def resolve(requirement: RequirementV2) -> FactFindingV2:
            if requirement.kind == "authority":
                return unknown(requirement)
            if requirement.kind == "context":
                return context_fact(requirement, tuple(observations))
            return raw_evidence_fact(requirement, records, selected.scope.selection.run_id)

        return RawSopEvaluationV2(
            schema_id="raw_sop_evaluation",
            schema_version="2.0.0",
            evaluation_id=evaluation_id,
            evaluator_rules_version="raw-sop-source-facts-r2",
            selection=selected,
            steps=evaluate_steps(sop, selected.step_ids, resolve),
        )

    def verify_retained(
        self, reference: RawEvaluationRefV2, owner: RawEvaluationOwnerV2
    ) -> RawSopEvaluationV2:
        ref = RawEvaluationRefV2.model_validate(reference)
        retained = load_raw_evaluation_v2(
            _bytes(owner.evaluation_json(RawEvaluationRefV2.model_validate(ref)))
        )
        if not raw_documents_equal(evaluation_reference_v2(retained), ref):
            raise RawSourceError("EVALUATION_MISMATCH", "candidate differs from exact reference")
        actual = self.evaluate(retained.evaluation_id, retained.selection)
        if not raw_documents_equal(actual, retained):
            raise RawSourceError("EVALUATION_MISMATCH", "candidate differs from recomputation")
        return actual


class StateSourceServiceV2:
    def __init__(self, *, sources: StateSourcesV2, contexts: ContextService | None) -> None:
        self.sources, self.contexts = sources, contexts

    def evaluate(self, evaluation_id: str, selection: StateSourceSelectionV2) -> SopEvaluationV2:
        selected = StateSourceSelectionV2.model_validate(selection)
        state = load_incident_state_json(
            _bytes(self.sources.state_json(StateBinding.model_validate(selected.state)))
        )
        verify_state_binding(selected.state, state)
        expected = {(r.run_id, r.evidence_id) for r in state.evidence_refs}
        supplied = {(r.run_id, r.evidence_id) for r in selected.evidence_sources}
        if supplied != expected or len(supplied) != len(selected.evidence_sources):
            raise RawSourceError("EVIDENCE_SCOPE_MISMATCH", "complete State evidence required")
        grouped: dict[str, list[AnyEvidenceRecord]] = defaultdict(list)
        for reference in selected.evidence_sources:
            record = load_evidence_json(
                _bytes(self.sources.evidence_json(EvidenceSourceRef.model_validate(reference)))
            )
            if (record.evidence_id, record.schema_version) != (
                reference.evidence_id,
                reference.schema_version,
            ):
                raise RawSourceError("EVIDENCE_IDENTITY_MISMATCH", "owned evidence differs")
            grouped[record.source_id].append(record)
        records = {key: tuple(value) for key, value in grouped.items()}
        sop = _sop(selected.sop, self.sources)
        observations = []
        for claim in selected.contexts:
            if self.contexts is None:
                raise RawSourceError("CONTEXT_UNAVAILABLE", "State context owner is required")
            retained = parse_dt_context(
                self.contexts.verify_retained(type(claim.context).model_validate(claim.context))
            )
            if retained.query.state != selected.state or not raw_documents_equal(
                retained.query.to_graph_query(), claim.query
            ):
                raise RawSourceError("CONTEXT_MISMATCH", "context differs from State/query")
            if retained.context_id != claim.context.context_id or (
                hash_dt_context(retained).value != claim.context.artifact_hash.value
            ):
                raise RawSourceError("CONTEXT_MISMATCH", "context differs from exact reference")
            result = GraphSelection(
                query=retained.query.to_graph_query(),
                snapshot_data_as_of=retained.snapshot_data_as_of,
                scope_complete=retained.scope_complete,
                entities=retained.entities,
                relations=retained.relations,
                location=retained.location,
                diagnostics=retained.diagnostics,
                freshness=retained.freshness,
                resolution_status=retained.resolution_status,
            )
            current = self.contexts.check_current_access(retained.query)
            check_visible_proof(current, result)
            observations.append(ContextObservation(claim.context, result))
        _check_contexts(observations)

        def resolve(requirement: RequirementV2) -> FactFindingV2:
            if requirement.kind == "authority":
                return unknown(requirement)
            if requirement.kind == "context":
                return context_fact(requirement, tuple(observations))
            if isinstance(requirement, LocationRequirement):
                raise RawSourceError("INVALID_SOURCE_SPEC", "location requires context kind")
            binding = resolve_evidence_fact(requirement, state, records)
            return FactFindingV2.model_validate(
                {
                    "requirement_id": requirement.requirement_id,
                    "status": binding.status,
                    "value": binding.value if binding.status == "known" else None,
                    "source_refs": binding.source_refs,
                    "conflict_refs": binding.conflict_refs,
                    "reason_code": binding.reason_code,
                }
            )

        return SopEvaluationV2(
            schema_id="sop_evaluation",
            schema_version="2.0.0",
            evaluation_id=evaluation_id,
            evaluator_rules_version="sop-source-assessment-r2",
            selection=selected,
            steps=evaluate_steps(sop, selected.step_ids, resolve),
        )

    def verify_retained(
        self, reference: EvaluationRefV2, owner: StateEvaluationOwnerV2
    ) -> SopEvaluationV2:
        ref = EvaluationRefV2.model_validate(reference)
        retained = load_state_evaluation_v2(
            _bytes(owner.evaluation_json(EvaluationRefV2.model_validate(ref)))
        )
        if not raw_documents_equal(evaluation_reference_v2(retained), ref):
            raise RawSourceError("EVALUATION_MISMATCH", "candidate differs from exact reference")
        actual = self.evaluate(retained.evaluation_id, retained.selection)
        if not raw_documents_equal(actual, retained):
            raise RawSourceError("EVALUATION_MISMATCH", "candidate differs from recomputation")
        return actual
