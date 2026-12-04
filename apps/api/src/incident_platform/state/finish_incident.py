"""Finish incidents, record operator decisions and apply saved changes in order."""

from collections.abc import Sequence

from incident_platform.contracts.errors import ArtifactRejectedError, ContractViolation
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import StateDelta, parse_state_delta
from incident_platform.state.final_state import (
    DECISION_STATE_KIND,
    FinalizeIncident,
    IncidentDecisionChange,
    IncidentDecisionState,
    OperatorAuditReference,
    bind_incident_decision_state,
    decision_hash,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import CONFLICT_OPEN, IncidentState
from incident_platform.state.replay import replay_state_deltas


class DecisionChangeError(ArtifactRejectedError, ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.violation = ContractViolation(code, (), message)
        super().__init__(message)

    def to_dict(self) -> dict[str, object]:
        return {"violations": [self.violation.to_dict()]}


def apply_incident_decision_change(
    state: IncidentState | IncidentDecisionState, delta: IncidentDecisionChange
) -> IncidentDecisionState:
    """Check the change against state. The command store checks who may commit it."""
    checked = IncidentDecisionChange.model_validate(delta)
    if isinstance(state, IncidentState):
        return _finish_incident(state, checked)
    return _record_operator_decision(state, checked)


def matches_open_items(
    state: IncidentState,
    unresolved_conflict_ids: Sequence[str],
    mandatory_missing_information_ids: Sequence[str],
) -> bool:
    """A final decision must carry every open conflict and required question."""
    conflicts = {item.conflict_id for item in state.conflicts if item.status == CONFLICT_OPEN}
    missing = {item.missing_information_id for item in state.mandatory_missing_information}
    return (
        set(unresolved_conflict_ids) == conflicts
        and set(mandatory_missing_information_ids) == missing
    )


def _finish_incident(state: IncidentState, delta: IncidentDecisionChange) -> IncidentDecisionState:
    active = parse_incident_state(copy_source_values(state))
    change = delta.change
    if not isinstance(change, FinalizeIncident) or delta.before != bind_incident_state(active):
        raise DecisionChangeError(
            "DECISION_BASIS_MISMATCH", "finalization requires the exact original active State"
        )
    decision = change.decision
    if not matches_open_items(
        active, decision.unresolved_conflict_ids, decision.mandatory_missing_information_ids
    ):
        raise DecisionChangeError(
            "DECISION_UNRESOLVED_MISMATCH",
            "final transition cannot drop or invent unresolved State items",
        )
    return IncidentDecisionState(
        schema_id=DECISION_STATE_KIND,
        run_id=active.run_id,
        incident_id=active.incident_id,
        state_version=delta.to_state_version,
        active_basis=decision.basis,
        final_decision=decision,
        operator_audits=(),
    )


def _record_operator_decision(state: IncidentDecisionState, delta: IncidentDecisionChange) -> IncidentDecisionState:
    decision_state = IncidentDecisionState.model_validate(state)
    change = delta.change
    if isinstance(change, FinalizeIncident) or delta.before != bind_incident_decision_state(decision_state):
        raise DecisionChangeError(
            "DECISION_OPERATION_MISMATCH",
            "state with a final decision accepts only an adjacent exact-basis operator audit",
        )
    audit = change.audit
    if audit.decision_id != decision_state.final_decision.decision_id:
        raise DecisionChangeError(
            "FINAL_DECISION_MISMATCH",
            "operator audit refers to a different original final decision",
        )
    reference = OperatorAuditReference(
        schema_id=audit.schema_id,
        audit_id=audit.audit_id,
        artifact_hash=decision_hash(audit),
    )
    return IncidentDecisionState(
        schema_id=DECISION_STATE_KIND,
        run_id=decision_state.run_id,
        incident_id=decision_state.incident_id,
        state_version=delta.to_state_version,
        active_basis=decision_state.active_basis,
        final_decision=decision_state.final_decision,
        operator_audits=(*decision_state.operator_audits, reference),
    )


def replay_lifecycle(
    initial: IncidentState, deltas: Sequence[StateDelta | IncidentDecisionChange]
) -> IncidentState | IncidentDecisionState:
    """Read the active changes first, then the final decision and any operator changes."""
    root = parse_incident_state(copy_source_values(initial))
    prefix: list[StateDelta] = []
    suffix: list[IncidentDecisionChange] = []
    identifiers: set[str] = set()
    expected = root.state_version
    for delta in deltas:
        checked = (
            parse_state_delta(copy_source_values(delta))
            if isinstance(delta, StateDelta)
            else IncidentDecisionChange.model_validate(delta)
        )
        if checked.delta_id in identifiers or checked.from_state_version != expected:
            raise DecisionChangeError(
                "DECISION_REPLAY_SEQUENCE",
                "mixed replay rejects duplicate IDs, reordered entries and version gaps",
            )
        identifiers.add(checked.delta_id)
        expected = checked.to_state_version
        if isinstance(checked, StateDelta):
            if suffix:
                raise DecisionChangeError(
                    "DECISION_ALREADY_SAVED", "Only an operator decision can change a finished incident state"
                )
            prefix.append(checked)
        else:
            suffix.append(checked)
    current: IncidentState | IncidentDecisionState = replay_state_deltas(root, prefix).state
    for decision_state in suffix:
        current = apply_incident_decision_change(current, decision_state)
    return current
