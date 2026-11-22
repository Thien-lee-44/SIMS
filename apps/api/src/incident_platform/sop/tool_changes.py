"""Explicit source-derived proposals; only the installed command owner accepts them."""

from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    DtAttributeRef,
    EvidenceFieldRef,
    ExistingItemBinding,
    KnownFactBinding,
)
from incident_platform.state.delta import (
    AddMissingInformation,
    ResolveMissingInformation,
    SetSopApplicability,
    StateChange,
)
from incident_platform.state.model import (
    DigitalTwinResolutionBasis,
    EvidenceReference,
    EvidenceResolutionBasis,
    IncidentState,
    MandatoryMissingInformation,
    SopApplicability,
)


def sop_changes(
    state: IncidentState, evaluation: SopEvaluation, *, missing: bool,
) -> tuple[StateChange, ...]:
    if not missing:
        changes: list[StateChange] = []
        for step in evaluation.step_results:
            value = SopApplicability(
                sop_id=step.step_ref.sop_id, sop_data_version=step.step_ref.sop_data_version,
                step_id=step.step_ref.step_id, applicability=step.applicability, reason=step.reason,
            )
            if value not in state.sop_applicability:
                changes.append(SetSopApplicability(op="set_sop_applicability", sop_applicability=value))
        return tuple(changes)
    changes = [AddMissingInformation(
        op="add_missing_information", missing_information=MandatoryMissingInformation(
            missing_information_id=p.missing_information_id, question=p.question,
            required_by=p.required_by, candidate_source_or_tool_ids=p.candidate_source_or_tool_ids,
        ),
    ) for p in evaluation.missing_item_proposals]
    facts = {result.requirement_ref: result.binding for result in evaluation.requirement_results}
    for link in evaluation.missing_item_links:
        fact = facts[link.requirement_ref]
        if not isinstance(link, ExistingItemBinding) or not isinstance(fact, KnownFactBinding):
            continue
        for witness in fact.source_refs:
            basis: EvidenceResolutionBasis | DigitalTwinResolutionBasis
            if isinstance(witness, EvidenceFieldRef):
                basis = EvidenceResolutionBasis(kind="evidence", evidence_ref=EvidenceReference(
                    run_id=witness.run_id, evidence_id=witness.evidence_id,
                ))
            elif isinstance(witness, DtAttributeRef) and len(evaluation.input.dt_snapshots) == 1:
                snapshot = evaluation.input.dt_snapshots[0]
                basis = DigitalTwinResolutionBasis(
                    kind="digital_twin", dt_snapshot_id=snapshot.dt_snapshot_id,
                    dt_snapshot_version=snapshot.dt_snapshot_version, entity_id=witness.entity_id,
                )
            else:
                # Operator authority is never fabricated from a source finding.
                continue
            changes.append(ResolveMissingInformation(
                op="resolve_missing_information", missing_information_id=link.missing_information_id,
                resolution_basis=basis,
            ))
            break
    return tuple(changes)
