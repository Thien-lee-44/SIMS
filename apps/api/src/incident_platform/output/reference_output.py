"""Define output based on raw evidence or the current IncidentState."""

from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.raw_evidence import RawEvidenceScope
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.output.full_model import (
    EvidenceRefs,
    FullConflict,
    FullMissingInformation,
    FullRecord,
    StateOutputBasis,
    check_wire_invariants,
)
from incident_platform.output.model import OutputKind, RecommendedDecision, ReplyOutcome
from incident_platform.sop.raw_evaluation import RawFactFinding, RawSopEvaluationRef
from incident_platform.state.model import SopStepReference

RAW_EVIDENCE_SCOPE_BASIS: Final = "raw_evidence"


class RawEvidenceScopeBasis(FullRecord):
    kind: Literal["raw_evidence"]
    scope: RawEvidenceScope

    @property
    def run_id(self) -> str:
        return self.scope.selection.run_id

    @property
    def incident_id(self) -> str:
        return self.scope.selection.incident_id


CommonBasis = Annotated[StateOutputBasis | RawEvidenceScopeBasis, Field(discriminator="kind")]
SopReference = Annotated[EvaluationRef | RawSopEvaluationRef, Field(discriminator="schema_id")]
ContextReference = Annotated[
    DtContextArtifactRef | RawDtContextRef, Field(discriminator="schema_id")
]


class CommonSopCitation(FullRecord):
    evaluation: SopReference
    step_ref: SopStepReference


class CommonDtCitation(FullRecord):
    context: ContextReference
    entity_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    relation_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class CommonClaim(FullRecord):
    claim_id: StableId
    statement: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: Annotated[tuple[CommonSopCitation, ...], AfterValidator(reject_duplicates)]
    digital_twin_refs: Annotated[tuple[CommonDtCitation, ...], AfterValidator(reject_duplicates)]


class CommonAssessment(FullRecord):
    summary: NonBlankText
    claims: Annotated[tuple[CommonClaim, ...], Field(min_length=1)]


class CommonAction(FullRecord):
    action_id: StableId
    claim_id: StableId
    description: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: Annotated[
        tuple[CommonSopCitation, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]
    digital_twin_refs: Annotated[tuple[CommonDtCitation, ...], AfterValidator(reject_duplicates)]


class RawUnresolvedFinding(FullRecord):
    evaluation: RawSopEvaluationRef
    step_id: StableId
    finding: RawFactFinding


class CommonStructuredOutput(FullRecord):
    schema_id: Literal[OutputKind.WITH_CONTEXT]
    run_id: StableId
    incident_id: StableId
    basis: CommonBasis
    assessment: CommonAssessment
    recommended_decision: RecommendedDecision
    proposed_actions: tuple[CommonAction, ...]
    unresolved_conflicts: tuple[FullConflict, ...]
    mandatory_missing_information: tuple[FullMissingInformation, ...]
    raw_source_findings: tuple[RawUnresolvedFinding, ...]
    outcome: ReplyOutcome

    @model_validator(mode="after")
    def _wire(self) -> Self:
        check_wire_invariants(self, raw_unresolved=bool(self.raw_source_findings))
        raw = isinstance(self.basis, RawEvidenceScopeBasis)
        if raw and (self.unresolved_conflicts or self.mandatory_missing_information):
            raise ValueError(
                "raw findings cannot impersonate State conflict or mandatory-item identities"
            )
        if not raw and self.raw_source_findings:
            raise ValueError("State output cannot carry raw source findings")
        keys = [
            (f.evaluation.evaluation_id, f.step_id, f.finding.requirement_id)
            for f in self.raw_source_findings
        ]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate raw source finding")
        components: tuple[CommonClaim | CommonAction, ...] = (
            *self.assessment.claims,
            *self.proposed_actions,
        )
        for component in components:
            if any(
                isinstance(c.evaluation, RawSopEvaluationRef) != raw for c in component.sop_refs
            ):
                raise ValueError("SOP citation family differs from output basis")
            if any(
                isinstance(c.context, RawDtContextRef) != raw for c in component.digital_twin_refs
            ):
                raise ValueError("The Digital Twin citation type does not match the inputs for this reply.")
        return self
