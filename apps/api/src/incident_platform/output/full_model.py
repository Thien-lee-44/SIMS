"""Define incident output with evidence, SOP, and Digital Twin references."""

from typing import TYPE_CHECKING, Annotated, Final, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.reply_check_codes import (
    DECISION_OUTCOME_MISMATCH,
    DUPLICATE_COMPONENT_ID,
    MISSING_MANDATORY_INFORMATION,
    MISSING_PROPOSED_ACTION,
    OUTPUT_BASIS_MISMATCH,
)
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.model import (
    STATUS_FOR_RECOMMENDED_DECISION,
    OutputKind,
    RecommendedDecision,
    ReplyOutcome,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.state.binding import StateBinding
from incident_platform.state.model import SopStepReference

if TYPE_CHECKING:
    from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
    from incident_platform.output.reference_output import CommonStructuredOutput


ASSESSMENT_SUMMARY_CLAIM_ID = "assessment-summary"


class FullRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _original_attributes(cls, value: object) -> object:
        try:
            return copy_source_values(value)
        except SourceCopyError as exc:
            raise_violations(exc.violations)
        except AttributeError:
            raise_violations(
                [ContractViolation(INVALID_JSON_VALUE, (), "source model metadata is unreadable")]
            )
        raise AssertionError("source rejection must raise")


RAW_EVIDENCE_OUTPUT_BASIS: Final = "raw_evidence"


class StateOutputBasis(FullRecord):
    kind: Literal["state"]
    state: StateBinding


class RawEvidenceOutputBasis(FullRecord):
    kind: Literal["raw_evidence"]
    run_id: StableId
    incident_id: StableId
    evidence_sources: Annotated[tuple[EvidenceSourceRef, ...], AfterValidator(reject_duplicates)]


OutputBasis = Annotated[StateOutputBasis | RawEvidenceOutputBasis, Field(discriminator="kind")]
EvidenceRefs = Annotated[tuple[EvidenceSourceRef, ...], AfterValidator(reject_duplicates)]


class FullSopCitation(FullRecord):
    evaluation: EvaluationRef
    step_ref: SopStepReference


class FullDtCitation(FullRecord):
    context: DtContextArtifactRef
    entity_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    relation_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class FullClaim(FullRecord):
    claim_id: StableId
    statement: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: Annotated[tuple[FullSopCitation, ...], AfterValidator(reject_duplicates)]
    digital_twin_refs: Annotated[tuple[FullDtCitation, ...], AfterValidator(reject_duplicates)]


class FullAssessment(FullRecord):
    summary: NonBlankText
    claims: Annotated[tuple[FullClaim, ...], Field(min_length=1)]


class FullAction(FullRecord):
    action_id: StableId
    claim_id: StableId
    description: NonBlankText
    evidence_refs: EvidenceRefs
    sop_refs: Annotated[
        tuple[FullSopCitation, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]
    digital_twin_refs: Annotated[tuple[FullDtCitation, ...], AfterValidator(reject_duplicates)]


class FullConflict(FullRecord):
    conflict_id: StableId
    propositions: Annotated[
        tuple[NonBlankText, ...], Field(min_length=2), AfterValidator(reject_duplicates)
    ]
    evidence_refs: EvidenceRefs


class FullMissingInformation(FullRecord):
    missing_information_id: StableId
    question: NonBlankText
    required_by: NonBlankText
    evidence_refs: EvidenceRefs


class FullStructuredOutput(FullRecord):
    schema_id: Literal[OutputKind.STATE]
    run_id: StableId
    incident_id: StableId
    basis: OutputBasis
    assessment: FullAssessment
    recommended_decision: RecommendedDecision
    proposed_actions: tuple[FullAction, ...]
    unresolved_conflicts: tuple[FullConflict, ...]
    mandatory_missing_information: tuple[FullMissingInformation, ...]
    outcome: ReplyOutcome

    @model_validator(mode="after")
    def _wire_invariants(self) -> Self:
        check_wire_invariants(self)
        return self


def check_wire_invariants(
    output: "FullStructuredOutput | CommonStructuredOutput | ObservedStructuredOutput", *, raw_unresolved: bool = False,
) -> None:
    """Read the common fields and use the citation types for the selected format."""
    errors = []
    basis = output.basis.state if isinstance(output.basis, StateOutputBasis) else output.basis
    if (output.run_id, output.incident_id) != (basis.run_id, basis.incident_id):
        errors.append(
            ContractViolation(
                OUTPUT_BASIS_MISMATCH, ("basis",), "basis must bind this run and incident"
            )
        )
    if output.outcome.status != STATUS_FOR_RECOMMENDED_DECISION[output.recommended_decision]:
        errors.append(
            ContractViolation(
                DECISION_OUTCOME_MISMATCH,
                ("outcome", "status"),
                "decision and reply outcome differ",
            )
        )
    if output.recommended_decision == "recommend_action":
        if not output.proposed_actions:
            errors.append(
                ContractViolation(
                    MISSING_PROPOSED_ACTION,
                    ("proposed_actions",),
                    "final recommendation requires an action",
                )
            )
        if output.unresolved_conflicts or output.mandatory_missing_information or raw_unresolved:
            errors.append(
                ContractViolation(
                    "FINAL_WITH_UNRESOLVED",
                    ("outcome",),
                    "final recommendation has unresolved items",
                )
            )
    if (
        output.recommended_decision == "request_information"
        and not output.mandatory_missing_information and not raw_unresolved
    ):
        errors.append(
            ContractViolation(
                MISSING_MANDATORY_INFORMATION,
                ("mandatory_missing_information",),
                "information outcome must name the need",
            )
        )
    collections = [
        (output.proposed_actions, "action_id", "proposed_actions"),
        (output.unresolved_conflicts, "conflict_id", "unresolved_conflicts"),
        (
            output.mandatory_missing_information,
            "missing_information_id",
            "mandatory_missing_information",
        ),
    ]
    for values, field, name in collections:
        ids = [getattr(v, field) for v in values]
        if len(set(ids)) != len(ids):
            errors.append(
                ContractViolation(
                    DUPLICATE_COMPONENT_ID, (name,), "component identities must be unique"
                )
            )
    claim_ids = [c.claim_id for c in output.assessment.claims] + [
        a.claim_id for a in output.proposed_actions
    ]
    if ASSESSMENT_SUMMARY_CLAIM_ID in claim_ids:
        errors.append(
            ContractViolation(
                "RESERVED_CLAIM_ID",
                ("assessment", "claims"),
                "assessment-summary is reserved for independent summary verification",
            )
        )
    if len(set(claim_ids)) != len(claim_ids):
        errors.append(
            ContractViolation(
                "DUPLICATE_CLAIM_ID",
                ("assessment", "claims"),
                "material claim identities must be globally unique",
            )
        )
    raise_violations(errors)
