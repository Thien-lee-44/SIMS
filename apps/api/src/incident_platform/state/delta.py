"""Describe one proposed change to an incident state.

A change names its actor and reason, includes the source references,
and gives the time and changes to apply. The state engine checks the
incident and starting version. Each accepted change adds one to that version.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    model_validator,
)

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.procedure_check_codes import NON_ADJACENT_STATE_VERSIONS
from incident_platform.contracts.reply_check_codes import CROSS_RUN_EVIDENCE_REFERENCE
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.state.model import (
    CONFLICT_OPEN,
    Conflict,
    DigitalTwinContextReference,
    DigitalTwinReference,
    EvidenceReference,
    EvidenceReferenceSet,
    EvidenceResolutionBasis,
    Hypothesis,
    MandatoryMissingInformation,
    OperatorResolutionBasis,
    PlanStep,
    RecommendationVerification,
    ResolutionBasis,
    SopApplicability,
    SopStepReference,
)

type StateDeltaKind = Literal["state_delta"]
STATE_DELTA_KIND: StateDeltaKind = "state_delta"

INCREMENT_ROUTING_COUNTER: Final = "increment_routing_counter"
RESOLVE_MISSING_INFORMATION: Final = "resolve_missing_information"
RETRIEVAL_COUNTER: Final = "retrieval"
REPLAN_COUNTER: Final = "replan"


Loc = tuple[str | int, ...]


class _StateChangeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class DeltaActor(_StateChangeRecord):
    """Who proposed the delta. Recorded for audit; per-role permissions wait for the
    role contracts, and only an operator may cite an operator decision."""

    kind: Literal["agent", "service", "operator"]
    actor_id: StableId
    role: StableId | None


class DeltaReferences(_StateChangeRecord):
    """Evidence, SOP and Digital Twin references that motivated the delta; all must resolve in the
    resulting state."""

    evidence_refs: EvidenceReferenceSet
    sop_refs: Annotated[tuple[SopStepReference, ...], AfterValidator(reject_duplicates)]
    digital_twin_refs: Annotated[
        tuple[DigitalTwinReference, ...], AfterValidator(reject_duplicates)
    ]


# --- the approved operation vocabulary (12 operations) ------------------------------


class AddEvidenceRef(_StateChangeRecord):
    """E_k: register run-scoped evidence. Evidence is never removed from a state."""

    op: Literal["add_evidence_ref"]
    evidence_ref: EvidenceReference


class AddHypothesis(_StateChangeRecord):
    op: Literal["add_hypothesis"]
    hypothesis: Hypothesis


class AssessHypothesis(_StateChangeRecord):
    """Set a hypothesis's assessment together with the evidence set behind it."""

    op: Literal["assess_hypothesis"]
    hypothesis_id: StableId
    assessment: Literal["unknown", "supported", "contradicted"]
    evidence_refs: EvidenceReferenceSet


class AddConflict(_StateChangeRecord):
    op: Literal["add_conflict"]
    conflict: Conflict

    @model_validator(mode="after")
    def _require_unresolved(self) -> Self:
        if self.conflict.status != CONFLICT_OPEN:
            raise_violations(
                [
                    ContractViolation(
                        "NEW_CONFLICT_MUST_BE_UNRESOLVED",
                        ("conflict", "status"),
                        "a conflict is added unresolved and resolved by a later change",
                    )
                ]
            )
        return self


class ResolveConflict(_StateChangeRecord):
    """A resolved conflict cannot be reopened; a new conflict is added instead."""

    op: Literal["resolve_conflict"]
    conflict_id: StableId
    resolution_basis: ResolutionBasis


class AddMissingInformation(_StateChangeRecord):
    op: Literal["add_missing_information"]
    missing_information: MandatoryMissingInformation


class ResolveMissingInformation(_StateChangeRecord):
    """Removes the item from M_k; the basis stays in this delta, the audit record."""

    op: Literal["resolve_missing_information"]
    missing_information_id: StableId
    resolution_basis: ResolutionBasis


class SetSopApplicability(_StateChangeRecord):
    """Insert or replace the result for one (sop_id, step_set, step_id)."""

    op: Literal["set_sop_applicability"]
    sop_applicability: SopApplicability


class SetDigitalTwinContext(_StateChangeRecord):
    """Insert or replace the context for one (map_id, map_revision)."""

    op: Literal["set_digital_twin_context"]
    digital_twin_context: DigitalTwinContextReference


class ReplaceCurrentPlan(_StateChangeRecord):
    """O_k: the plan is ordered, so a replan replaces it as a whole."""

    op: Literal["replace_current_plan"]
    current_plan: tuple[PlanStep, ...]


class SetRecommendation(_StateChangeRecord):
    """O_k: replace the latest recommendation; it is never cleared."""

    op: Literal["set_recommendation"]
    recommendation_verification: RecommendationVerification


class IncrementRoutingCounter(_StateChangeRecord):
    """ν_k: Count one more retrieval or change of plan."""

    op: Literal["increment_routing_counter"]
    counter: Literal["retrieval", "replan"]


StateChange = Annotated[
    AddEvidenceRef
    | AddHypothesis
    | AssessHypothesis
    | AddConflict
    | ResolveConflict
    | AddMissingInformation
    | ResolveMissingInformation
    | SetSopApplicability
    | SetDigitalTwinContext
    | ReplaceCurrentPlan
    | SetRecommendation
    | IncrementRoutingCounter,
    Field(discriminator="op"),
]


class StateDelta(_StateChangeRecord):
    """One proposed transition from `from_state_version` to the next version."""

    schema_id: StateDeltaKind
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    actor: DeltaActor
    cause: NonBlankText
    # Supplied by the proposer: the transition engine reads no clock.
    created_at: UtcTimestamp
    change_rule: StableId
    references: DeltaReferences
    # Applied in order, all or nothing; at least one (checked below, so an invalid
    # change is not also reported as an empty list).
    changes: tuple[StateChange, ...]

    @model_validator(mode="after")
    def _check_delta(self) -> Self:
        violations: list[ContractViolation] = []
        if not self.changes:
            violations.append(
                ContractViolation("EMPTY_DELTA", ("changes",), "a delta changes something")
            )
        if self.to_state_version != self.from_state_version + 1:
            violations.append(
                ContractViolation(
                    NON_ADJACENT_STATE_VERSIONS,
                    ("to_state_version",),
                    "to_state_version must be from_state_version + 1",
                )
            )
        for loc, reference in self._evidence_refs():
            if reference.run_id != self.run_id:
                violations.append(
                    ContractViolation(
                        CROSS_RUN_EVIDENCE_REFERENCE,
                        (*loc, "run_id"),
                        "evidence must belong to the delta's run",
                    )
                )
        for index, change in enumerate(self.changes):
            basis = getattr(change, "resolution_basis", None)
            if isinstance(basis, OperatorResolutionBasis) and self.actor.kind != "operator":
                violations.append(
                    ContractViolation(
                        "OPERATOR_BASIS_REQUIRES_OPERATOR",
                        ("changes", index, "resolution_basis"),
                        "only an operator may resolve with an operator decision",
                    )
                )
        raise_violations(violations)
        return self

    def _evidence_refs(self) -> list[tuple[Loc, EvidenceReference]]:
        """Every cited record is run-scoped, including references nested in changes."""
        found: list[tuple[Loc, EvidenceReference]] = [
            (("references", "evidence_refs", index), reference)
            for index, reference in enumerate(self.references.evidence_refs)
        ]
        for index, change in enumerate(self.changes):
            loc: Loc = ("changes", index)
            match change:
                case AddEvidenceRef():
                    found.append(((*loc, "evidence_ref"), change.evidence_ref))
                case AddHypothesis():
                    found.extend(
                        ((*loc, "hypothesis", "evidence_refs", offset), reference)
                        for offset, reference in enumerate(change.hypothesis.evidence_refs)
                    )
                case AssessHypothesis():
                    found.extend(
                        ((*loc, "evidence_refs", offset), reference)
                        for offset, reference in enumerate(change.evidence_refs)
                    )
                case AddConflict():
                    found.extend(
                        ((*loc, "conflict", "evidence_refs", offset), reference)
                        for offset, reference in enumerate(change.conflict.evidence_refs)
                    )
                case ResolveConflict() | ResolveMissingInformation():
                    if isinstance(change.resolution_basis, EvidenceResolutionBasis):
                        found.append((
                            (*loc, "resolution_basis", "evidence_ref"),
                            change.resolution_basis.evidence_ref,
                        ))
                case ReplaceCurrentPlan():
                    for step_index, step in enumerate(change.current_plan):
                        found.extend(
                            ((*loc, "current_plan", step_index, "evidence_refs", offset), reference)
                            for offset, reference in enumerate(step.evidence_refs)
                        )
                case SetRecommendation():
                    found.extend(
                        ((*loc, "recommendation_verification", "evidence_refs", offset), reference)
                        for offset, reference in enumerate(
                            change.recommendation_verification.evidence_refs
                        )
                    )
                case _:
                    pass
        return found


class StateDeltaValidationError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} state-delta violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": STATE_DELTA_KIND,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_state_delta(artifact: object) -> StateDelta:
    """Check the full incident change."""
    if not isinstance(artifact, Mapping):
        raise StateDeltaValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    return revalidate_state_delta(artifact)


def load_state_delta_json(raw: str | bytes) -> StateDelta:
    return parse_state_delta(strict_json_loads(raw))


def dump_state_delta(delta: StateDelta) -> dict[str, JsonValue]:
    """Revalidate before export: copy/construct APIs skip validation."""
    validated = revalidate_state_delta(delta)
    return cast(dict[str, JsonValue], validated.model_dump(mode="json"))


def revalidate_state_delta(delta: object) -> StateDelta:
    try:
        return StateDelta.model_validate(delta)
    except ValidationError as exc:
        raise StateDeltaValidationError(tuple(violations_from_pydantic(exc))) from exc
