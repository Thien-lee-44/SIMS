"""Pure mixed-version consistency; never a persistence or authorization boundary."""

from collections.abc import Sequence

from incident_platform.contracts.errors import ArtifactRejectedError, ContractViolation
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import StateDelta, parse_state_delta
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.terminal import (
    FinalizeIncident,
    OperatorAuditReference,
    TerminalDelta,
    TerminalState,
    bind_terminal_state,
    parse_terminal,
    terminal_hash,
)


class TerminalTransitionError(ArtifactRejectedError, ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.violation = ContractViolation(code, (), message)
        super().__init__(message)

    def to_dict(self) -> dict[str, object]:
        return {"violations": [self.violation.to_dict()]}


def apply_terminal_delta(
    state: IncidentState | TerminalState, delta: TerminalDelta
) -> TerminalState:
    """Reconstruct a proposed/historical transition, not an authorized live commit.

    The later command layer must own State, acceptance and operator authorization;
    parsing these artifacts or calling this function grants none of those powers.
    """
    checked = parse_terminal(delta, TerminalDelta, "state_delta", "2.0.0")
    if isinstance(state, IncidentState):
        active = parse_incident_state(source_snapshot(state))
        if not isinstance(
            checked.change, FinalizeIncident
        ) or checked.before != bind_incident_state(active):
            raise TerminalTransitionError(
                "TERMINAL_BASIS_MISMATCH", "finalization requires the exact original active State"
            )
        decision = checked.change.decision
        conflicts = {item.conflict_id for item in active.conflicts if item.status == "unresolved"}
        missing = {item.missing_information_id for item in active.mandatory_missing_information}
        if (
            set(decision.unresolved_conflict_ids) != conflicts
            or set(decision.mandatory_missing_information_ids) != missing
        ):
            raise TerminalTransitionError(
                "TERMINAL_UNRESOLVED_MISMATCH",
                "terminal transition cannot drop or invent unresolved State items",
            )
        return TerminalState(
            schema_id="incident_state",
            schema_version="2.0.0",
            run_id=active.run_id,
            incident_id=active.incident_id,
            state_version=checked.to_state_version,
            active_basis=bind_incident_state(active),
            terminal=decision,
            operator_audits=(),
        )
    terminal = parse_terminal(state, TerminalState, "incident_state", "2.0.0")
    if isinstance(checked.change, FinalizeIncident) or checked.before != bind_terminal_state(
        terminal
    ):
        raise TerminalTransitionError(
            "TERMINAL_OPERATION_MISMATCH",
            "terminal State accepts only an adjacent exact-basis operator audit",
        )
    audit = checked.change.audit
    if audit.terminal_decision_id != terminal.terminal.decision_id:
        raise TerminalTransitionError(
            "TERMINAL_DECISION_MISMATCH",
            "operator audit refers to a different original terminal decision",
        )
    reference = OperatorAuditReference(
        schema_id=audit.schema_id,
        schema_version=audit.schema_version,
        audit_id=audit.audit_id,
        artifact_hash=terminal_hash(audit),
    )
    return TerminalState(
        schema_id="incident_state",
        schema_version="2.0.0",
        run_id=terminal.run_id,
        incident_id=terminal.incident_id,
        state_version=checked.to_state_version,
        active_basis=terminal.active_basis,
        terminal=terminal.terminal,
        operator_audits=(*terminal.operator_audits, reference),
    )


def replay_lifecycle(
    initial: IncidentState, deltas: Sequence[StateDelta | TerminalDelta]
) -> IncidentState | TerminalState:
    """Replay State1's complete original prefix followed by terminal-only Delta2.

    This proves deterministic historical consistency, not current source validity,
    authenticated actor identity, a durable commit, or fresh verifier approval.
    """
    root = parse_incident_state(source_snapshot(initial))
    prefix: list[StateDelta] = []
    suffix: list[TerminalDelta] = []
    identifiers: set[str] = set()
    expected = root.state_version
    for delta in deltas:
        checked = (
            parse_state_delta(source_snapshot(delta))
            if isinstance(delta, StateDelta)
            else parse_terminal(delta, TerminalDelta, "state_delta", "2.0.0")
        )
        if checked.delta_id in identifiers or checked.from_state_version != expected:
            raise TerminalTransitionError(
                "TERMINAL_REPLAY_SEQUENCE",
                "mixed replay rejects duplicate IDs, reordered entries and version gaps",
            )
        identifiers.add(checked.delta_id)
        expected = checked.to_state_version
        if isinstance(checked, StateDelta):
            if suffix:
                raise TerminalTransitionError(
                    "TERMINAL_IS_FINAL", "active Delta1 cannot mutate terminal State2"
                )
            prefix.append(checked)
        else:
            suffix.append(checked)
    current: IncidentState | TerminalState = replay_state_deltas(root, prefix).state
    for terminal in suffix:
        current = apply_terminal_delta(current, terminal)
    return current
