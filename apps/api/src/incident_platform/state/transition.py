"""Deterministic transition `I_(k+1) = F(I_k, δ_(k+1); rules_version)` (STATE-02B, #19).

Pure: no clock, I/O, randomness or hidden state (ADR 0002 §2). A delta applies
entirely or not at all. Atomic persistence and the committed log are WP9 work
(ADR 0003 §2).

Trust boundary: the engine cannot authenticate the delta's actor. The trusted
command layer (an authenticated operator session or the orchestrator) must set
`actor`; it is never taken from model output.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.state.delta import (
    AddConflict,
    AddEvidenceRef,
    AddHypothesis,
    AddMissingInformation,
    AssessHypothesis,
    IncrementRoutingCounter,
    ReplaceCurrentPlan,
    ResolveConflict,
    ResolveMissingInformation,
    SetDigitalTwinContext,
    SetRecommendation,
    SetSopApplicability,
    StateChange,
    StateDelta,
    revalidate_state_delta,
)
from incident_platform.state.loader import IncidentStateValidationError
from incident_platform.state.model import (
    Conflict,
    DigitalTwinContextReference,
    DigitalTwinResolutionBasis,
    EvidenceReference,
    EvidenceResolutionBasis,
    Hypothesis,
    IncidentState,
    MandatoryMissingInformation,
    PlanStep,
    RecommendationVerification,
    ResolutionBasis,
    SopApplicability,
    SopResolutionBasis,
    initial_state_violations,
)

# Identity of the transition rules below. A change to any rule needs a new version;
# replay uses the version a delta was proposed under (ADR 0003 §5).
TRANSITION_RULES_VERSION = "state-transition-r1"
SUPPORTED_TRANSITION_RULES_VERSIONS = frozenset({TRANSITION_RULES_VERSION})

Loc = tuple[str | int, ...]
SopKey = tuple[str, str, str]
DtKey = tuple[str, str]
DtMembers = dict[DtKey, list[tuple[set[str], set[str]]]]


class StateTransitionError(ArtifactRejectedError):
    """The delta cannot be applied to this state; the state is unchanged."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} state-transition violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"violations": [violation.to_dict() for violation in self.violations]}


class StateVersionConflictError(StateTransitionError):
    """ADR 0002 §3 conflict result: re-evaluate against the current state, never rebase."""

    def __init__(self, violation: ContractViolation, *, current_state_version: int) -> None:
        super().__init__((violation,))
        self.current_state_version = current_state_version

    def to_dict(self) -> dict[str, object]:
        return {**super().to_dict(), "current_state_version": self.current_state_version}


def apply_state_delta(state: IncidentState, delta: StateDelta) -> IncidentState:
    """Return the next state, or raise with every violation found.

    Raises `IncidentStateValidationError` or `StateDeltaValidationError` for an input
    that is itself invalid (including unvalidated copies), `StateVersionConflictError`
    for a stale or future delta, and `StateTransitionError` otherwise.
    """
    validated = revalidate_state(state)
    if validated.state_version == 0:
        violations = initial_state_violations(validated)
        if violations:
            raise IncidentStateValidationError(tuple(violations))
    return _transition_validated(validated, revalidate_state_delta(delta))


def revalidate_state(state: IncidentState) -> IncidentState:
    """Validate a state at the boundary; copy/construct APIs skip validation."""
    try:
        return IncidentState.model_validate(state)
    except ValidationError as exc:
        raise IncidentStateValidationError(tuple(violations_from_pydantic(exc))) from exc


def _transition_validated(state: IncidentState, delta: StateDelta) -> IncidentState:
    """The transition for inputs already validated in this package (replay validates
    each input once instead of once per step). Never call it with unvalidated input:
    `apply_state_delta` is the public boundary."""
    _check_target(state, delta)
    draft = _Draft.of(state)
    violations: list[ContractViolation] = []
    for index, change in enumerate(delta.changes):
        violations.extend(_apply_change(draft, change, ("changes", index)))
    if violations:
        raise StateTransitionError(tuple(violations))
    result = _build(draft, state, delta)
    contexts = _dt_members(result)
    resolved_contexts = _dt_members(result, resolved_only=True)
    unresolved = [
        *_unresolved_references(delta, result, contexts),
        *_unresolved_missing_information_bases(draft, result, contexts),
        *_sop_bases_not_applicable(draft, result),
        *_dt_bases_not_resolved(draft, contexts, resolved_contexts),
    ]
    if unresolved:
        raise StateTransitionError(tuple(unresolved))
    return result


def _check_target(state: IncidentState, delta: StateDelta) -> None:
    mismatches = [
        ContractViolation(f"{name.upper()}_MISMATCH", (name,), f"the delta targets another {name}")
        for name in ("run_id", "incident_id")
        if getattr(delta, name) != getattr(state, name)
    ]
    if delta.transition_rules_version not in SUPPORTED_TRANSITION_RULES_VERSIONS:
        mismatches.append(
            ContractViolation(
                "UNSUPPORTED_TRANSITION_RULES",
                ("transition_rules_version",),
                "this engine does not implement the delta's transition rules",
            )
        )
    if mismatches:
        raise StateTransitionError(tuple(mismatches))
    if delta.from_state_version == state.state_version and (
        delta.to_state_version != state.state_version + 1
    ):
        # Also enforced by StateDelta; checked here so versions stay monotonic even
        # for an input that skipped validation.
        raise StateTransitionError(
            (
                ContractViolation(
                    "NON_ADJACENT_STATE_VERSIONS",
                    ("to_state_version",),
                    "to_state_version must be from_state_version + 1",
                ),
            )
        )
    if delta.from_state_version != state.state_version:
        code = (
            "STALE_STATE_VERSION"
            if delta.from_state_version < state.state_version
            else "FUTURE_STATE_VERSION"
        )
        raise StateVersionConflictError(
            ContractViolation(
                code,
                ("from_state_version",),
                f"the delta expects version {delta.from_state_version}, "
                f"the state is at version {state.state_version}",
            ),
            current_state_version=state.state_version,
        )


@dataclass
class _Draft:
    """Mutable working copy, indexed by identity so each change costs O(1) lookups.
    Dicts keep insertion order, so component order is preserved; it is discarded when
    any change fails."""

    hypotheses: dict[str, Hypothesis]
    evidence_refs: list[EvidenceReference]
    evidence_set: set[EvidenceReference]
    conflicts: dict[str, Conflict]
    missing_information: dict[str, MandatoryMissingInformation]
    sop_applicability: dict[SopKey, SopApplicability]
    digital_twin_context_refs: list[DigitalTwinContextReference]
    digital_twin_index: dict[DtKey, list[int]]
    current_plan: tuple[PlanStep, ...]
    recommendation_verification: RecommendationVerification | None
    retrieval_count: int
    replan_count: int
    missing_information_bases: list[tuple[Loc, ResolutionBasis]] = field(default_factory=list)
    sop_resolution_bases: list[tuple[Loc, SopResolutionBasis]] = field(default_factory=list)
    dt_resolution_bases: list[tuple[Loc, DigitalTwinResolutionBasis]] = field(
        default_factory=list
    )

    @classmethod
    def of(cls, state: IncidentState) -> "_Draft":
        return cls(
            hypotheses={item.hypothesis_id: item for item in state.hypotheses},
            evidence_refs=list(state.evidence_refs),
            evidence_set=set(state.evidence_refs),
            conflicts={item.conflict_id: item for item in state.conflicts},
            missing_information={
                item.missing_information_id: item for item in state.mandatory_missing_information
            },
            sop_applicability={_sop_key(item): item for item in state.sop_applicability},
            digital_twin_context_refs=list(state.digital_twin_context_refs),
            digital_twin_index=_dt_positions(state.digital_twin_context_refs),
            current_plan=state.current_plan,
            recommendation_verification=state.recommendation_verification,
            retrieval_count=state.routing_metadata.retrieval_count,
            replan_count=state.routing_metadata.replan_count,
        )


def _dt_positions(contexts: Iterable[DigitalTwinContextReference]) -> dict[DtKey, list[int]]:
    positions: dict[DtKey, list[int]] = {}
    for index, item in enumerate(contexts):
        positions.setdefault((item.dt_snapshot_id, item.dt_snapshot_version), []).append(index)
    return positions


def _sop_key(item: SopApplicability | SopResolutionBasis) -> SopKey:
    return (item.sop_id, item.sop_data_version, item.step_id)


def _violation(code: str, loc: Loc, message: str) -> list[ContractViolation]:
    return [ContractViolation(code, loc, message)]


def _validated[M: BaseModel](
    model: type[M], loc: Loc, **values: object
) -> tuple[M | None, list[ContractViolation]]:
    """Build an updated component, reporting its violations at the change."""
    try:
        return model.model_validate(values), []
    except ValidationError as exc:
        return None, [
            ContractViolation(v.code, (*loc, *v.loc), v.message)
            for v in violations_from_pydantic(exc)
        ]


def _add_evidence_ref(draft: _Draft, change: AddEvidenceRef, loc: Loc) -> list[ContractViolation]:
    if change.evidence_ref in draft.evidence_set:
        return _violation(
            "DUPLICATE_EVIDENCE_REFERENCE", (*loc, "evidence_ref"), "evidence is already registered"
        )
    draft.evidence_refs.append(change.evidence_ref)
    draft.evidence_set.add(change.evidence_ref)
    return []


def _add_hypothesis(draft: _Draft, change: AddHypothesis, loc: Loc) -> list[ContractViolation]:
    new_id = change.hypothesis.hypothesis_id
    if new_id in draft.hypotheses:
        return _violation(
            "DUPLICATE_HYPOTHESIS", (*loc, "hypothesis", "hypothesis_id"), "hypothesis exists"
        )
    draft.hypotheses[new_id] = change.hypothesis
    return []


def _assess_hypothesis(
    draft: _Draft, change: AssessHypothesis, loc: Loc
) -> list[ContractViolation]:
    current = draft.hypotheses.get(change.hypothesis_id)
    if current is None:
        return _violation("UNKNOWN_HYPOTHESIS", (*loc, "hypothesis_id"), "no such hypothesis")
    updated, violations = _validated(
        Hypothesis,
        loc,
        hypothesis_id=current.hypothesis_id,
        statement=current.statement,
        assessment=change.assessment,
        evidence_refs=change.evidence_refs,
    )
    if updated is not None:
        draft.hypotheses[current.hypothesis_id] = updated
    return violations


def _add_conflict(draft: _Draft, change: AddConflict, loc: Loc) -> list[ContractViolation]:
    new_id = change.conflict.conflict_id
    if new_id in draft.conflicts:
        return _violation(
            "DUPLICATE_CONFLICT", (*loc, "conflict", "conflict_id"), "conflict exists"
        )
    draft.conflicts[new_id] = change.conflict
    return []


def _resolve_conflict(
    draft: _Draft, change: ResolveConflict, loc: Loc
) -> list[ContractViolation]:
    current = draft.conflicts.get(change.conflict_id)
    if current is None:
        return _violation("UNKNOWN_CONFLICT", (*loc, "conflict_id"), "no such conflict")
    if current.status == "resolved":
        return _violation(
            "CONFLICT_ALREADY_RESOLVED",
            (*loc, "conflict_id"),
            "a resolved conflict cannot be resolved again or reopened",
        )
    basis_problem = _conflict_basis_problem(current, change.resolution_basis, loc)
    if basis_problem:
        return basis_problem
    resolved, violations = _validated(
        Conflict,
        loc,
        conflict_id=current.conflict_id,
        propositions=current.propositions,
        evidence_refs=current.evidence_refs,
        status="resolved",
        resolution_basis=change.resolution_basis,
    )
    if resolved is not None:
        draft.conflicts[current.conflict_id] = resolved
        _record_context_basis(draft, change.resolution_basis, loc)
    return violations


def _conflict_basis_problem(
    conflict: Conflict, basis: ResolutionBasis, loc: Loc
) -> list[ContractViolation]:
    """Research report §3.3: a conflict is resolved by confirming that one of its own
    records is a duplicate or invalid, or by *new* evidence that rules a proposition
    out. Citing one side of the conflict as new evidence would be circular."""
    if not isinstance(basis, EvidenceResolutionBasis):
        return []
    in_conflict = basis.evidence_ref in set(conflict.evidence_refs)
    if basis.kind == "evidence" and in_conflict:
        return _violation(
            "CIRCULAR_RESOLUTION_BASIS",
            (*loc, "resolution_basis", "evidence_ref"),
            "evidence that resolves a conflict must not be one of its own records",
        )
    if basis.kind == "duplicate_or_invalid_record" and not in_conflict:
        return _violation(
            "INVALID_RECORD_NOT_IN_CONFLICT",
            (*loc, "resolution_basis", "evidence_ref"),
            "a duplicate or invalid record must be one of the conflict's records",
        )
    return []


def _add_missing_information(
    draft: _Draft, change: AddMissingInformation, loc: Loc
) -> list[ContractViolation]:
    new_id = change.missing_information.missing_information_id
    if new_id in draft.missing_information:
        return _violation(
            "DUPLICATE_MISSING_INFORMATION",
            (*loc, "missing_information", "missing_information_id"),
            "missing-information item exists",
        )
    draft.missing_information[new_id] = change.missing_information
    return []


def _resolve_missing_information(
    draft: _Draft, change: ResolveMissingInformation, loc: Loc
) -> list[ContractViolation]:
    if change.missing_information_id not in draft.missing_information:
        return _violation(
            "UNKNOWN_MISSING_INFORMATION",
            (*loc, "missing_information_id"),
            "no such missing-information item",
        )
    if change.resolution_basis.kind == "duplicate_or_invalid_record":
        # Declaring a record invalid does not answer a question (report §3.4).
        return _violation(
            "INVALID_MISSING_INFORMATION_BASIS",
            (*loc, "resolution_basis", "kind"),
            "missing information is answered by evidence, SOP/DT context or an operator",
        )
    del draft.missing_information[change.missing_information_id]
    draft.missing_information_bases.append(((*loc, "resolution_basis"), change.resolution_basis))
    _record_context_basis(draft, change.resolution_basis, loc)
    return []


def _record_context_basis(draft: _Draft, basis: ResolutionBasis, loc: Loc) -> None:
    if isinstance(basis, SopResolutionBasis):
        draft.sop_resolution_bases.append(((*loc, "resolution_basis"), basis))
    elif isinstance(basis, DigitalTwinResolutionBasis):
        draft.dt_resolution_bases.append(((*loc, "resolution_basis"), basis))


def _set_digital_twin_context(
    draft: _Draft, change: SetDigitalTwinContext, loc: Loc
) -> list[ContractViolation]:
    new = change.digital_twin_context
    key = (new.dt_snapshot_id, new.dt_snapshot_version)
    found = draft.digital_twin_index.get(key, [])
    if len(found) > 1:
        return _violation(
            "AMBIGUOUS_DIGITAL_TWIN_CONTEXT",
            (*loc, "digital_twin_context"),
            "the state holds several contexts for this snapshot version",
        )
    if found:
        draft.digital_twin_context_refs[found[0]] = new
    else:
        draft.digital_twin_index[key] = [len(draft.digital_twin_context_refs)]
        draft.digital_twin_context_refs.append(new)
    return []


def _apply_change(draft: _Draft, change: StateChange, loc: Loc) -> list[ContractViolation]:
    # One rule per operation; a new operation needs a rule and a new rules version.
    match change:
        case AddEvidenceRef():
            return _add_evidence_ref(draft, change, loc)
        case AddHypothesis():
            return _add_hypothesis(draft, change, loc)
        case AssessHypothesis():
            return _assess_hypothesis(draft, change, loc)
        case AddConflict():
            return _add_conflict(draft, change, loc)
        case ResolveConflict():
            return _resolve_conflict(draft, change, loc)
        case AddMissingInformation():
            return _add_missing_information(draft, change, loc)
        case ResolveMissingInformation():
            return _resolve_missing_information(draft, change, loc)
        case SetSopApplicability():
            draft.sop_applicability[_sop_key(change.sop_applicability)] = change.sop_applicability
            return []
        case SetDigitalTwinContext():
            return _set_digital_twin_context(draft, change, loc)
        case ReplaceCurrentPlan():
            draft.current_plan = change.current_plan
            return []
        case SetRecommendation():
            draft.recommendation_verification = change.recommendation_verification
            return []
        case IncrementRoutingCounter():
            if change.counter == "retrieval":
                draft.retrieval_count += 1
            else:
                draft.replan_count += 1
            return []


def _build(draft: _Draft, state: IncidentState, delta: StateDelta) -> IncidentState:
    document = {
        "schema_id": state.schema_id,
        "schema_version": state.schema_version,
        "run_id": state.run_id,
        "incident_id": state.incident_id,
        "state_version": delta.to_state_version,
        "hypotheses": tuple(draft.hypotheses.values()),
        "evidence_refs": tuple(draft.evidence_refs),
        "conflicts": tuple(draft.conflicts.values()),
        "mandatory_missing_information": tuple(draft.missing_information.values()),
        "sop_applicability": tuple(draft.sop_applicability.values()),
        "digital_twin_context_refs": tuple(draft.digital_twin_context_refs),
        "current_plan": draft.current_plan,
        "recommendation_verification": draft.recommendation_verification,
        "risk_severity": state.risk_severity,
        # A plain mapping, so a counter beyond the safe range is reported, not raised.
        "routing_metadata": {
            "rules_version": state.routing_metadata.rules_version,
            "retrieval_count": draft.retrieval_count,
            "replan_count": draft.replan_count,
        },
    }
    try:
        return IncidentState.model_validate(document)
    except ValidationError as exc:
        # The resulting state must satisfy every IncidentState invariant (approved rule).
        raise StateTransitionError(
            tuple(
                ContractViolation(v.code, ("resulting_state", *v.loc), v.message)
                for v in violations_from_pydantic(exc)
            )
        ) from exc


def _unresolved_references(
    delta: StateDelta, state: IncidentState, contexts: DtMembers
) -> list[ContractViolation]:
    """Every reference a delta cites must resolve in the state it produces."""
    violations: list[ContractViolation] = []
    declared = set(state.evidence_refs)
    sop_steps = {_sop_key(s) for s in state.sop_applicability}
    for index, reference in enumerate(delta.references.evidence_refs):
        if reference not in declared:
            violations.append(_unresolved(("references", "evidence_refs", index)))
    for index, sop in enumerate(delta.references.sop_refs):
        if (sop.sop_id, sop.sop_data_version, sop.step_id) not in sop_steps:
            violations.append(_unresolved(("references", "sop_refs", index)))
    for index, dt in enumerate(delta.references.digital_twin_refs):
        candidates = contexts.get((dt.dt_snapshot_id, dt.dt_snapshot_version), [])
        if not _covered((set(dt.entity_ids), set(dt.relation_ids)), candidates):
            violations.append(_unresolved(("references", "digital_twin_refs", index)))
    return violations


def _dt_members(state: IncidentState, *, resolved_only: bool = False) -> DtMembers:
    """Entity and relation sets per snapshot identity, built once per transition;
    `resolved_only` keeps only context whose resolution_status is `resolved`."""
    members: DtMembers = {}
    for item in state.digital_twin_context_refs:
        if resolved_only and item.resolution_status != "resolved":
            continue
        members.setdefault((item.dt_snapshot_id, item.dt_snapshot_version), []).append(
            (set(item.entity_ids), set(item.relation_ids))
        )
    return members


def _unresolved(loc: Loc) -> ContractViolation:
    return ContractViolation(
        "UNRESOLVED_DELTA_REFERENCE", loc, "the reference does not resolve in the resulting state"
    )


def _unresolved_missing_information_bases(
    draft: _Draft, state: IncidentState, contexts: DtMembers
) -> list[ContractViolation]:
    """A removed missing-information item leaves its basis only in the delta, so the
    basis must resolve exactly like a conflict's (IncidentState contract §3)."""
    declared = set(state.evidence_refs)
    sop_steps = {_sop_key(s) for s in state.sop_applicability}
    violations: list[ContractViolation] = []
    for loc, basis in draft.missing_information_bases:
        if isinstance(basis, EvidenceResolutionBasis):
            resolved = basis.evidence_ref in declared
        elif isinstance(basis, SopResolutionBasis):
            resolved = _sop_key(basis) in sop_steps
        elif isinstance(basis, DigitalTwinResolutionBasis):
            candidates = contexts.get((basis.dt_snapshot_id, basis.dt_snapshot_version), [])
            resolved = any(basis.entity_id in entities for entities, _ in candidates)
        else:  # an operator decision ID is checked at the delta level (operator actor)
            resolved = True
        if not resolved:
            violations.append(
                ContractViolation(
                    "UNRESOLVED_RESOLUTION_BASIS", loc, "the basis does not resolve in the state"
                )
            )
    return violations


def _sop_bases_not_applicable(draft: _Draft, state: IncidentState) -> list[ContractViolation]:
    """An SOP step resolves uncertainty only when the evaluation in the state this delta
    produces makes it applicable (report §3.3.2: a step evaluated 0 does not apply to
    the incident, and ⊥ is itself unresolved, so neither is a checkable basis). The
    check runs when the resolution is accepted; a later re-evaluation does not reopen
    a recorded resolution."""
    applicability = {_sop_key(s): s.applicability for s in state.sop_applicability}
    violations: list[ContractViolation] = []
    for loc, basis in draft.sop_resolution_bases:
        value = applicability.get(_sop_key(basis))
        if value is not None and value != "applicable":
            violations.append(
                ContractViolation(
                    "SOP_BASIS_NOT_APPLICABLE",
                    loc,
                    f"an SOP step evaluated as {value} cannot resolve uncertainty",
                )
            )
    return violations


def _dt_bases_not_resolved(
    draft: _Draft, present: DtMembers, resolved: DtMembers
) -> list[ContractViolation]:
    """A Digital Twin entity resolves uncertainty only through context resolved in the
    state this delta produces: unresolved, ambiguous or stale context is itself
    uncertain, so it is not a checkable basis (report §3.3). Like an SOP basis, it is
    checked when the resolution is accepted."""
    violations: list[ContractViolation] = []
    for loc, basis in draft.dt_resolution_bases:
        key = (basis.dt_snapshot_id, basis.dt_snapshot_version)
        if not any(basis.entity_id in entities for entities, _ in present.get(key, [])):
            continue  # reported as an unresolvable basis by the reference checks
        if not any(basis.entity_id in entities for entities, _ in resolved.get(key, [])):
            violations.append(
                ContractViolation(
                    "DT_BASIS_NOT_RESOLVED",
                    loc,
                    "only resolved Digital Twin context can resolve uncertainty",
                )
            )
    return violations


def _covered(
    wanted: tuple[set[str], set[str]], candidates: list[tuple[set[str], set[str]]]
) -> bool:
    entities, relations = wanted
    return any(entities <= have_e and relations <= have_r for have_e, have_r in candidates)
