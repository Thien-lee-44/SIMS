"""Original owned B4 terminal lineage for #98, without a synthetic trace event.

Only a durable original State2/State3 owner result is linked to the routing
decision that caused it. No operator delivery/approval or trace_record terminal
coverage is inferred from a terminal State binding.
"""

from dataclasses import dataclass
from typing import Literal

from incident_platform.persistence.adaptive_measurement import AdaptiveWorkflowAudit
from incident_platform.persistence.adaptive_records import AdaptiveHistory, RouteAdmitted
from incident_platform.state.binding import StateBinding
from incident_platform.state.policy_terminal import PolicyTerminalBinding
from incident_platform.state.terminal import TerminalBinding


@dataclass(frozen=True)
class B4TerminalLineage:
    run_id: str
    incident_id: str
    trace_id: str
    lane: Literal["assessed", "policy"]
    decision_id: str
    route_action: Literal["a6", "a7"]
    route_reason: str
    terminal_command_id: str
    terminal_reason: str | None
    before: StateBinding
    active_basis: StateBinding
    terminal_state: TerminalBinding | PolicyTerminalBinding
    evidence_ids: tuple[str, ...]
    sop_evaluation_ids: tuple[str, ...]
    dt_context_ids: tuple[str, ...]
    source_receipt_ids: tuple[str, ...]
    unresolved_conflict_ids: tuple[str, ...]
    mandatory_missing_information_ids: tuple[str, ...]
    unverified_claim_ids: tuple[str, ...]
    operator_audit_ids: tuple[str, ...]


def inspect_b4_terminal_lineage(
    history: AdaptiveHistory, audit: AdaptiveWorkflowAudit
) -> B4TerminalLineage | None:
    """Join the final original adaptive decision to its actual committed owner.

    For incomplete/pending/nonterminal workflows there is no committed terminal
    lineage to report. The original workflow auditor separately verifies command
    request hashes, terminal owner responses and authoritative State bindings.
    """
    terminal = audit.terminal
    if terminal.disposition != "committed" or terminal.state is None:
        return None
    if terminal.lane not in ("assessed", "policy"):
        raise ValueError("committed B4 terminal lacks its original owner lane")
    if terminal.command_id is None or terminal.active_basis is None:
        raise ValueError("committed B4 terminal lacks its original command and basis")
    execution = history.execution
    if (
        audit.run_id != execution.initial_basis.run_id
        or audit.incident_id != execution.initial_basis.incident_id
        or audit.trace_id != execution.trace_id
        or audit.routing.execution_id != execution.execution_id
    ):
        raise ValueError("B4 terminal differs from original execution identity")
    routes = (
        event.observation
        for event in history.events
        if isinstance(event.observation, RouteAdmitted)
    )
    last = next(iter(reversed(tuple(routes))), None)
    expected_action: Literal["a6", "a7"] = "a6" if terminal.lane == "assessed" else "a7"
    if (
        last is None
        or last.action != expected_action
        or last.after != terminal.active_basis
        or terminal.state.state_version != last.after.state_version + 1
    ):
        raise ValueError("B4 terminal does not follow the original stop decision")

    return B4TerminalLineage(
        run_id=audit.run_id,
        incident_id=audit.incident_id,
        trace_id=audit.trace_id,
        lane=terminal.lane,
        decision_id=last.decision_id,
        route_action=expected_action,
        route_reason=last.reason,
        terminal_command_id=terminal.command_id,
        terminal_reason=terminal.reason,
        before=last.before,
        active_basis=last.after,
        terminal_state=terminal.state,
        evidence_ids=terminal.evidence_ids,
        sop_evaluation_ids=terminal.sop_evaluation_ids,
        dt_context_ids=terminal.dt_context_ids,
        source_receipt_ids=terminal.source_receipt_ids,
        unresolved_conflict_ids=terminal.unresolved_conflict_ids,
        mandatory_missing_information_ids=terminal.mandatory_missing_information_ids,
        unverified_claim_ids=terminal.unverified_claim_ids,
        operator_audit_ids=terminal.operator_audit_ids,
    )
