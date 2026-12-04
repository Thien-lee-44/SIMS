"""Match a final decision request to the original saved role result."""

from typing import Literal

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.model import OutputKind
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_REQUEST,
    DecisionCommandRequest,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.roles.role_execution_history import RoleExecutionHistory
from incident_platform.state.binding import StateHashRef
from incident_platform.state.final_state import DecisionRecord


class StateRoleFinishRequest(DecisionRecord):
    schema_id: Literal["state_role_finish_request"]
    service_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


def selected_completion(history: RoleExecutionHistory, request: StateRoleFinishRequest) -> None:
    """Check the reference. Load the saved events from the installed history store."""
    if (
        history.execution.service_id != request.service_id
        or history.execution.execution_id != request.execution_id
        or history.completed is None
        or history.acceptance is None
        or history.call_without_result is not None
        or request.completion_sequence != len(history.events) - 1
        or request.completion_hash != history.last_hash
        or write_model_json(history.events[-1].observation) != write_model_json(history.completed)
    ):
        raise PersistenceError(
            "ROLE_DECISION_COMPLETION_MISMATCH", "The original completed run record is required."
        )


def source_request(history: RoleExecutionHistory) -> DecisionCommandRequest:
    """Build the command to save a decision from the checked role history."""
    entry, completed = history.acceptance, history.completed
    if entry is None or completed is None:
        raise PersistenceError("ROLE_DECISION_INCOMPLETE", "The saved completion record is unavailable.")
    identity = history.execution.execution_id
    reason = (
        completed.decision.reason
        if completed.decision is not None
        else "Output check saved before the role decision finished."
    )
    return DecisionCommandRequest.model_validate(
        {
            "schema_id": DECISION_REQUEST,
            "command_id": identity,
            "delta_id": identity,
            "event_id": identity,
            "service_id": history.execution.service_id,
            "reason": reason,
            "intent": {
                "kind": OutputKind.STATE,
                "execution": {
                    "service_id": history.execution.service_id,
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
