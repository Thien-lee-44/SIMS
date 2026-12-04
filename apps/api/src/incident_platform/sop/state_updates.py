"""Apply checked procedure results to an incident state."""

from dataclasses import dataclass

from incident_platform.contracts.procedure_check_codes import (
    INVALID_MISSING_ITEM_LINK,
    SOP_RESULT_MISMATCH,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.sop.evaluation import hash_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    DtAttributeRef,
    EvaluationRef,
    EvidenceFieldRef,
    ExistingItemBinding,
    KnownFactBinding,
)
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.source_interfaces import SopSourceReader, reject
from incident_platform.state.delta import (
    AddMissingInformation,
    ResolveMissingInformation,
    StateDelta,
    revalidate_state_delta,
)
from incident_platform.state.model import (
    DigitalTwinResolutionBasis,
    EvidenceResolutionBasis,
    IncidentState,
)
from incident_platform.state.transition import apply_state_delta


@dataclass(frozen=True)
class SopMissingInformationTransition:
    """A pure accepted result; application retention/actor authority are independent."""

    state: IncidentState
    delta: StateDelta
    evaluation: SopEvaluation
    evaluation_ref: EvaluationRef


def apply_sop_missing_information_delta(
    state: IncidentState,
    delta: StateDelta,
    evaluation: SopEvaluation,
    *,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
) -> SopMissingInformationTransition:
    """Check each requested change against the confirmed procedure result."""
    checked = revalidate_state_delta(delta)
    verified = recompute_sop_evaluation(
        evaluation,
        saved_state=state,
        source_reader=source_reader,
        context_service=context_service,
    )
    proposals = {p.missing_information_id: p for p in verified.missing_item_proposals}
    links = {link.missing_information_id: link for link in verified.missing_item_links}
    facts = {result.requirement_ref: result.binding for result in verified.requirement_results}
    seen: set[str] = set()
    for index, change in enumerate(checked.changes):
        location = ("delta", "changes", index)
        if isinstance(change, AddMissingInformation):
            item = change.missing_information
            item_id = item.missing_information_id
            proposal = proposals.get(item_id)
            if proposal is None or (
                item.question != proposal.question
                or item.required_by != proposal.required_by
                or set(item.candidate_source_or_tool_ids)
                != set(proposal.candidate_source_or_tool_ids)
            ):
                reject(
                    INVALID_MISSING_ITEM_LINK, location, "addition differs from verified proposal"
                )
        elif isinstance(change, ResolveMissingInformation):
            item_id = change.missing_information_id
            link = links.get(item_id)
            fact = facts.get(link.requirement_ref) if link is not None else None
            basis = change.resolution_basis
            matches_basis = False
            if isinstance(fact, KnownFactBinding):
                if isinstance(basis, EvidenceResolutionBasis) and basis.kind == "evidence":
                    matches_basis = any(
                        isinstance(source, EvidenceFieldRef)
                        and (source.run_id, source.evidence_id)
                        == (basis.evidence_ref.run_id, basis.evidence_ref.evidence_id)
                        for source in fact.source_refs
                    )
                elif isinstance(basis, DigitalTwinResolutionBasis) and context_service is not None:
                    matches_basis = any(
                        isinstance(source, DtAttributeRef) and source.entity_id == basis.entity_id
                        for source in fact.source_refs
                    ) and any(
                        (map_ref.map_id, map_ref.map_revision)
                        == (basis.map_id, basis.map_revision)
                        for map_ref in verified.input.map_refs
                    )
            if not isinstance(link, ExistingItemBinding) or not matches_basis:
                reject(
                    INVALID_MISSING_ITEM_LINK,
                    location,
                    "resolution needs an existing typed link and its matching verified known source witness",
                )
        else:
            reject(INVALID_MISSING_ITEM_LINK, location, "unsupported lifecycle change")
        if item_id in seen:
            reject(INVALID_MISSING_ITEM_LINK, location, "item has multiple selected changes")
        seen.add(item_id)
    accepted = apply_state_delta(state, checked)
    reference = EvaluationRef(
        schema_id="sop_evaluation",
        evaluation_id=verified.evaluation_id,
        artifact_hash=hash_sop_evaluation(verified),
    )
    return SopMissingInformationTransition(accepted, checked, verified, reference)


@dataclass(frozen=True)
class SopApplicabilityTransition:
    """Exact selected applicability results from an independently recomputed evaluation."""

    state: IncidentState
    delta: StateDelta
    evaluation: SopEvaluation
    evaluation_ref: EvaluationRef


def apply_sop_applicability_delta(
    state: IncidentState,
    delta: StateDelta,
    evaluation: SopEvaluation,
    *,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
) -> SopApplicabilityTransition:
    """Check the procedure again before adding its step results to the state."""
    from incident_platform.state.delta import SetSopApplicability

    checked = revalidate_state_delta(delta)
    verified = recompute_sop_evaluation(
        evaluation, saved_state=state, source_reader=source_reader,
        context_service=context_service,
    )
    results = {
        (step.step_ref.sop_id, step.step_ref.step_set, step.step_ref.step_id): step
        for step in verified.step_results
    }
    seen: set[tuple[str, str, str]] = set()
    for index, change in enumerate(checked.changes):
        location = ("delta", "changes", index)
        if not isinstance(change, SetSopApplicability):
            reject(SOP_RESULT_MISMATCH, location, "only selected SOP applicability is permitted")
        selected = change.sop_applicability
        key = selected.sop_id, selected.step_set, selected.step_id
        result = results.get(key)
        if (
            key in seen or result is None
            or selected.applicability != result.applicability or selected.reason != result.reason
        ):
            reject(SOP_RESULT_MISMATCH, location, "change differs from the recomputed step result")
        seen.add(key)
    accepted = apply_state_delta(state, checked)
    reference = EvaluationRef(
        schema_id="sop_evaluation",
        evaluation_id=verified.evaluation_id, artifact_hash=hash_sop_evaluation(verified),
    )
    return SopApplicabilityTransition(accepted, checked, verified, reference)
