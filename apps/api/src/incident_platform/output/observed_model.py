"""Parallel output4 for approved observation-only SOP2 source consumption.

Output3 remains exact. Source findings never allocate or resolve canonical State
items; State outputs additionally preserve their existing unresolved catalogue.
"""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.output.common_model import BoundRawBasis, CommonBasis, CommonDtCitation
from incident_platform.output.full_io import parse_exact_output
from incident_platform.output.full_model import (
    EvidenceRefs, FullConflict, FullMissingInformation, FullRecord, check_wire_invariants,
)
from incident_platform.output.model import RecommendedDecision, TerminalOutcome
from incident_platform.sop.location_models import EvaluationRefV2, FactFindingV2, RawEvaluationRefV2
from incident_platform.state.model import SopStepReference

ObservedSopReference = Annotated[
    EvaluationRefV2 | RawEvaluationRefV2, Field(discriminator="schema_id")
]


class ObservedSopCitation(FullRecord):
    evaluation: ObservedSopReference
    step_ref: SopStepReference


class ObservedClaim(FullRecord):
    claim_id: StableId
    statement: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: Annotated[tuple[ObservedSopCitation, ...], AfterValidator(reject_duplicates)]
    digital_twin_refs: Annotated[tuple[CommonDtCitation, ...], AfterValidator(reject_duplicates)]


class ObservedAssessment(FullRecord):
    summary: NonBlankText
    claims: Annotated[tuple[ObservedClaim, ...], Field(min_length=1)]


class ObservedAction(FullRecord):
    action_id: StableId
    claim_id: StableId
    description: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: Annotated[
        tuple[ObservedSopCitation, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]
    digital_twin_refs: Annotated[tuple[CommonDtCitation, ...], AfterValidator(reject_duplicates)]


class ObservedUnresolvedFinding(FullRecord):
    evaluation: ObservedSopReference
    step_id: StableId
    finding: FactFindingV2


class ObservedStructuredOutput(FullRecord):
    schema_id: Literal["structured_output"]
    schema_version: Literal["4.0.0"]
    run_id: StableId
    incident_id: StableId
    basis: CommonBasis
    assessment: ObservedAssessment
    recommended_decision: RecommendedDecision
    proposed_actions: tuple[ObservedAction, ...]
    unresolved_conflicts: tuple[FullConflict, ...]
    mandatory_missing_information: tuple[FullMissingInformation, ...]
    source_findings: tuple[ObservedUnresolvedFinding, ...]
    terminal: TerminalOutcome

    @model_validator(mode="after")
    def _wire(self) -> Self:
        check_wire_invariants(self, raw_unresolved=bool(self.source_findings))
        raw = isinstance(self.basis, BoundRawBasis)
        if raw and (self.unresolved_conflicts or self.mandatory_missing_information):
            raise ValueError("raw observations cannot impersonate canonical State item identities")
        keys = [(f.evaluation.evaluation_id, f.step_id, f.finding.requirement_id)
                for f in self.source_findings]
        if len(set(keys)) != len(keys):
            raise ValueError("source findings cannot repeat")
        if any(isinstance(f.evaluation, RawEvaluationRefV2) != raw for f in self.source_findings):
            raise ValueError("source finding representation differs from output basis")
        if raw and any(f.finding.conflict_refs for f in self.source_findings):
            raise ValueError("raw source findings cannot carry canonical State conflict identities")
        for component in (*self.assessment.claims, *self.proposed_actions):
            if any(isinstance(c.evaluation, RawEvaluationRefV2) != raw for c in component.sop_refs):
                raise ValueError("SOP citation representation differs from output basis")
            if any(isinstance(c.context, RawDtContextRef) != raw for c in component.digital_twin_refs):
                raise ValueError("DT citation representation differs from output basis")
        return self


def parse_observed_output(value: object) -> ObservedStructuredOutput:
    if isinstance(value, str | bytes):
        value = strict_json_loads(value)
    return parse_exact_output(value, ObservedStructuredOutput, "4.0.0")
