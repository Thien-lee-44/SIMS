"""`state_delta@1.0.0`: the only proposed change to an IncidentState (STATE-02A, #18).

ADR 0002 §2–§3: a delta records actor/source, cause, evidence/context references,
semantic changes and time, and declares `incident_id`, `from_state_version` and
`to_state_version = from_state_version + 1`. Agents and services propose deltas;
only `apply_state_delta` (transition.py) produces a new state. The operation
vocabulary was approved by @lehoangluan1 on 2026-10-22 (state-delta-contract.md).
"""

from collections.abc import Mapping
from typing import Annotated, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    model_validator,
)

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.state.model import (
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

STATE_DELTA_SCHEMA_ID = "state_delta"
STATE_DELTA_SCHEMA_VERSION = "1.0.0"
SUPPORTED_STATE_DELTA_SCHEMA_VERSIONS = frozenset({STATE_DELTA_SCHEMA_VERSION})

Loc = tuple[str | int, ...]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class DeltaActor(_FrozenModel):
    """Who proposed the delta. Recorded for audit; per-role permissions wait for the
    role contracts, and only an operator may cite an operator decision."""

    kind: Literal["agent", "service", "operator"]
    actor_id: StableId
    role: StableId | None


class DeltaReferences(_FrozenModel):
    """Evidence/SOP/DT references that motivated the delta; all must resolve in the
    resulting state."""

    evidence_refs: EvidenceReferenceSet
    sop_refs: Annotated[tuple[SopStepReference, ...], AfterValidator(reject_duplicates)]
    digital_twin_refs: Annotated[
        tuple[DigitalTwinReference, ...], AfterValidator(reject_duplicates)
    ]


# --- the approved operation vocabulary (12 operations) ------------------------------


class AddEvidenceRef(_FrozenModel):
    """E_k: register run-scoped evidence. Evidence is never removed from a state."""

    op: Literal["add_evidence_ref"]
    evidence_ref: EvidenceReference


class AddHypothesis(_FrozenModel):
    op: Literal["add_hypothesis"]
    hypothesis: Hypothesis


class AssessHypothesis(_FrozenModel):
    """Set a hypothesis's assessment together with the evidence set behind it."""

    op: Literal["assess_hypothesis"]
    hypothesis_id: StableId
    assessment: Literal["unknown", "supported", "contradicted"]
    evidence_refs: EvidenceReferenceSet


class AddConflict(_FrozenModel):
    op: Literal["add_conflict"]
    conflict: Conflict

    @model_validator(mode="after")
    def _require_unresolved(self) -> Self:
        if self.conflict.status != "unresolved":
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


class ResolveConflict(_FrozenModel):
    """A resolved conflict cannot be reopened; a new conflict is added instead."""

    op: Literal["resolve_conflict"]
    conflict_id: StableId
    resolution_basis: ResolutionBasis


class AddMissingInformation(_FrozenModel):
    op: Literal["add_missing_information"]
    missing_information: MandatoryMissingInformation


class ResolveMissingInformation(_FrozenModel):
    """Removes the item from M_k; the basis stays in this delta, the audit record."""

    op: Literal["resolve_missing_information"]
    missing_information_id: StableId
    resolution_basis: ResolutionBasis


class SetSopApplicability(_FrozenModel):
    """Insert or replace the result for one (sop_id, sop_data_version, step_id)."""

    op: Literal["set_sop_applicability"]
    sop_applicability: SopApplicability


class SetDigitalTwinContext(_FrozenModel):
    """Insert or replace the context for one (dt_snapshot_id, dt_snapshot_version)."""

    op: Literal["set_digital_twin_context"]
    digital_twin_context: DigitalTwinContextReference


class ReplaceCurrentPlan(_FrozenModel):
    """O_k: the plan is ordered, so a replan replaces it as a whole."""

    op: Literal["replace_current_plan"]
    current_plan: tuple[PlanStep, ...]


class SetRecommendation(_FrozenModel):
    """O_k: replace the latest recommendation; it is never cleared."""

    op: Literal["set_recommendation"]
    recommendation_verification: RecommendationVerification


class IncrementRoutingCounter(_FrozenModel):
    """ν_k: count one more retrieval or replan; no bound is applied here."""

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


class StateDelta(_FrozenModel):
    """One proposed transition from `from_state_version` to the next version."""

    schema_id: Literal["state_delta"]
    schema_version: Literal["1.0.0"]
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    actor: DeltaActor
    cause: NonBlankText
    # Supplied by the proposer: the transition engine reads no clock (ADR 0002 §2).
    created_at: UtcTimestamp
    transition_rules_version: StableId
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
                    "NON_ADJACENT_STATE_VERSIONS",
                    ("to_state_version",),
                    "to_state_version must be from_state_version + 1",
                )
            )
        for loc, reference in self._evidence_refs():
            if reference.run_id != self.run_id:
                violations.append(
                    ContractViolation(
                        "CROSS_RUN_EVIDENCE_REFERENCE",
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
            "schema_id": STATE_DELTA_SCHEMA_ID,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_state_delta(artifact: object) -> StateDelta:
    """Validate one decoded delta of the exact registered version."""
    if not isinstance(artifact, Mapping):
        raise StateDeltaValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(artifact, STATE_DELTA_SCHEMA_ID, SUPPORTED_STATE_DELTA_SCHEMA_VERSIONS)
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
