"""Exact lookup-only terminal requests; hashes never confer execution authority."""

from typing import Literal

from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import NonNegativeInt
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.role_execution_history import RoleExecutionHistory
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.terminal_records import TerminalCommandRequest
from incident_platform.state.binding import StateHashRef
from incident_platform.state.terminal import TerminalRecord


class RoleTerminalRequest(TerminalRecord):
    schema_id: Literal["role_terminal_request"]
    schema_version: Literal["1.0.0"]
    capability: Literal["owned-unchanged-state-terminal-commit-r1"]
    owner_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


def selected_completion(history: RoleExecutionHistory, request: RoleTerminalRequest) -> None:
    """Structural binding only; callers must load history from the installed journal."""
    if (
        history.execution.owner_id != request.owner_id
        or history.execution.execution_id != request.execution_id
        or history.completed is None
        or history.acceptance is None
        or history.pending is not None
        or request.completion_sequence != len(history.events) - 1
        or request.completion_hash != history.last_hash
        or exact_bytes(history.events[-1].observation) != exact_bytes(history.completed)
    ):
        raise PersistenceError(
            "ROLE_TERMINAL_COMPLETION_MISMATCH", "exact owned completed execution required"
        )


def source_request(history: RoleExecutionHistory) -> TerminalCommandRequest:
    """Private source/publication projection, not request1 public admission."""
    entry, completed = history.acceptance, history.completed
    if entry is None or completed is None:
        raise PersistenceError("ROLE_TERMINAL_INCOMPLETE", "owned completion is unavailable")
    identity = history.execution.execution_id
    reason = (
        completed.decision.reason
        if completed.decision is not None
        else "Original nonterminal live role acceptance observation."
    )
    return TerminalCommandRequest.model_validate(
        {
            "schema_id": "terminal_command_request",
            "schema_version": "1.0.0",
            "command_id": identity,
            "delta_id": identity,
            "event_id": identity,
            "service_id": history.execution.owner_id,
            "reason": reason,
            "intent": {
                "kind": "output2",
                "execution": {
                    "owner_id": history.execution.owner_id,
                    "execution_id": identity,
                    "config_hash": history.execution.profile_hash,
                },
                "candidate": entry.candidate,
                "context": entry.context,
                "policy": history.execution.profile.acceptance,
                "source_receipt_ids": entry.source_receipt_ids,
            },
        }
    )
