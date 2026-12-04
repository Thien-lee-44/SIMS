"""Define the incident reply fields and their source references."""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Literal, Protocol, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.incident_reply import (
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.reply_check_codes import (
    DECISION_OUTCOME_MISMATCH,
    DUPLICATE_COMPONENT_ID,
    MISSING_HANDOFF_DECISION_REQUEST,
    MISSING_MANDATORY_INFORMATION,
    MISSING_PROPOSED_ACTION,
    UNEXPECTED_HANDOFF_DECISION_REQUEST,
)
from incident_platform.contracts.text import NonBlankText


class OutputKind(StrEnum):
    REPORT = "report_output"
    STATE = "state_output"
    WITH_CONTEXT = "output_with_context"
    WITH_SOURCE_FINDINGS = "output_with_source_findings"


Loc = tuple[str | int, ...]
RecommendedDecision = Literal["recommend_action", "request_information", "human_handoff"]
# Possible decisions: "recommendation accepted, more-information required or handoff".
ReplyStatus = Literal["final_recommendation", "information_required", "human_handoff"]
STATUS_FOR_RECOMMENDED_DECISION: Mapping[RecommendedDecision, ReplyStatus] = MappingProxyType(
    {
        "recommend_action": FINAL_RECOMMENDATION,
        "request_information": INFORMATION_REQUIRED,
        HUMAN_HANDOFF: HUMAN_HANDOFF,
    }
)


class _ReadOnlyReply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class EvidenceCitation(_ReadOnlyReply):
    """A cited evidence ID, resolved against the evidence delivered to this output's run.

    Distinct from IncidentState's `EvidenceReference`, which also carries the run ID:
    here the run is the output's `run_id`, checked against the execution context.
    """

    evidence_id: StableId


EvidenceCitations = Annotated[tuple[EvidenceCitation, ...], AfterValidator(reject_duplicates)]


class SopStepReference(_ReadOnlyReply):
    sop_id: StableId
    step_set: StableId
    step_id: StableId


class DigitalTwinReference(_ReadOnlyReply):
    map_id: StableId
    map_revision: StableId
    entity_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    relation_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class AssessmentClaim(_ReadOnlyReply):
    claim_id: StableId
    statement: NonBlankText
    evidence_refs: EvidenceCitations


class IncidentAssessment(_ReadOnlyReply):
    summary: NonBlankText
    claims: Annotated[tuple[AssessmentClaim, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _require_unique_claim_ids(self) -> Self:
        raise_violations(_duplicate_ids(self.claims, "claim_id", ("claims",)))
        return self


class ProposedAction(_ReadOnlyReply):
    action_id: StableId
    description: NonBlankText
    evidence_refs: EvidenceCitations
    sop_refs: Annotated[tuple[SopStepReference, ...], AfterValidator(reject_duplicates)]
    digital_twin_refs: Annotated[
        tuple[DigitalTwinReference, ...], AfterValidator(reject_duplicates)
    ]


class UnresolvedConflict(_ReadOnlyReply):
    conflict_id: StableId
    propositions: Annotated[
        tuple[NonBlankText, ...], Field(min_length=2), AfterValidator(reject_duplicates)
    ]
    evidence_refs: EvidenceCitations


class MandatoryMissingInformation(_ReadOnlyReply):
    missing_information_id: StableId
    question: NonBlankText
    required_by: NonBlankText
    evidence_refs: EvidenceCitations


class ReplyOutcome(_ReadOnlyReply):
    status: ReplyStatus
    reason: NonBlankText
    # A handoff carries the question the operator must decide.
    operator_decision_requested: NonBlankText | None

    @model_validator(mode="after")
    def _check_operator_decision(self) -> Self:
        loc: Loc = ("operator_decision_requested",)
        if self.status == HUMAN_HANDOFF and self.operator_decision_requested is None:
            raise_violations(
                [
                    ContractViolation(
                        MISSING_HANDOFF_DECISION_REQUEST,
                        loc,
                        "a human handoff must state the decision requested from the operator",
                    )
                ]
            )
        if self.status != HUMAN_HANDOFF and self.operator_decision_requested is not None:
            raise_violations(
                [
                    ContractViolation(
                        UNEXPECTED_HANDOFF_DECISION_REQUEST,
                        loc,
                        "only a human handoff may request an operator decision",
                    )
                ]
            )
        return self


class StructuredOutput(_ReadOnlyReply):
    """Shared B1–B4 output. Structural validity is not semantic support."""

    schema_id: Literal[OutputKind.REPORT]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion | None
    assessment: IncidentAssessment
    recommended_decision: RecommendedDecision
    proposed_actions: tuple[ProposedAction, ...]
    unresolved_conflicts: tuple[UnresolvedConflict, ...]
    mandatory_missing_information: tuple[MandatoryMissingInformation, ...]
    outcome: ReplyOutcome

    @model_validator(mode="after")
    def _check_decision_and_outcome(self) -> Self:
        violations: list[ContractViolation] = []
        if self.outcome.status != STATUS_FOR_RECOMMENDED_DECISION[self.recommended_decision]:
            violations.append(
                ContractViolation(
                    DECISION_OUTCOME_MISMATCH,
                    ("outcome", "status"),
                    "reply status must match the recommended decision",
                )
            )
        if self.recommended_decision == "recommend_action":
            violations.extend(self._final_recommendation_violations())
        if self.recommended_decision == "request_information" and not (
            self.mandatory_missing_information
        ):
            violations.append(
                ContractViolation(
                    MISSING_MANDATORY_INFORMATION,
                    ("mandatory_missing_information",),
                    "an information-required outcome must name the missing information",
                )
            )
        violations.extend(_duplicate_ids(self.proposed_actions, "action_id", ("proposed_actions",)))
        violations.extend(
            _duplicate_ids(self.unresolved_conflicts, "conflict_id", ("unresolved_conflicts",))
        )
        violations.extend(
            _duplicate_ids(
                self.mandatory_missing_information,
                "missing_information_id",
                ("mandatory_missing_information",),
            )
        )
        raise_violations(violations)
        return self

    def _final_recommendation_violations(self) -> list[ContractViolation]:
        violations: list[ContractViolation] = []
        if not self.proposed_actions:
            violations.append(
                ContractViolation(
                    MISSING_PROPOSED_ACTION,
                    ("proposed_actions",),
                    "a final recommendation requires at least one proposed action",
                )
            )
        # Finishing requires that no mandatory missing information
        # and no conflict remains; otherwise the outcome is a request or a handoff.
        if self.mandatory_missing_information:
            violations.append(
                ContractViolation(
                    "FINAL_WITH_MANDATORY_MISSING_INFORMATION",
                    ("mandatory_missing_information",),
                    "a final recommendation cannot leave mandatory information missing",
                )
            )
        if self.unresolved_conflicts:
            violations.append(
                ContractViolation(
                    "FINAL_WITH_UNRESOLVED_CONFLICT",
                    ("unresolved_conflicts",),
                    "a final recommendation cannot leave a conflict unresolved",
                )
            )
        return violations

    def cited_evidence(self) -> tuple[tuple[Loc, EvidenceCitation], ...]:
        """Every evidence citation with its document path, in document order."""
        return (
            *_citations(("assessment", "claims"), self.assessment.claims),
            *_citations(("proposed_actions",), self.proposed_actions),
            *_citations(("unresolved_conflicts",), self.unresolved_conflicts),
            *_citations(("mandatory_missing_information",), self.mandatory_missing_information),
        )


class _CitesEvidence(Protocol):
    @property
    def evidence_refs(self) -> tuple[EvidenceCitation, ...]: ...


def _citations(
    prefix: Loc, components: Sequence[_CitesEvidence]
) -> list[tuple[Loc, EvidenceCitation]]:
    return [
        ((*prefix, index, "evidence_refs", ref_index), citation)
        for index, component in enumerate(components)
        for ref_index, citation in enumerate(component.evidence_refs)
    ]


def _duplicate_ids(
    components: tuple[BaseModel, ...], field_name: str, location: Loc
) -> list[ContractViolation]:
    """One violation per repeated ID, located at the repeating component."""
    seen: set[str] = set()
    violations: list[ContractViolation] = []
    for index, component in enumerate(components):
        identifier = getattr(component, field_name)
        if identifier in seen:
            violations.append(
                ContractViolation(
                    DUPLICATE_COMPONENT_ID,
                    (*location, index, field_name),
                    f"{field_name} {identifier!r} is already used in this collection",
                )
            )
        seen.add(identifier)
    return violations
