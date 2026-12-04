"""Requests, results and delivery records for a rule-based handoff."""

from typing import Final, Literal, Self

from pydantic import model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.policy_handoff import PolicyHandoffProfile, StopExecutionReference
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.state.binding import StateHashRef
from incident_platform.state.final_state import DecisionRecord
from incident_platform.state.policy_handoff_state import (
    PolicyHandoffBinding,
    PolicyHandoffChange,
    PolicyHandoffState,
)

type PolicyHandoffCommandKind = Literal["policy_handoff_command"]
POLICY_HANDOFF_COMMAND_KIND: PolicyHandoffCommandKind = "policy_handoff_command"

type PolicyHandoffPreparationKind = Literal["policy_handoff_preparation"]
POLICY_HANDOFF_PREPARATION_KIND: PolicyHandoffPreparationKind = "policy_handoff_preparation"

type PolicyHandoffOutcomeKind = Literal["policy_handoff_outcome"]
POLICY_HANDOFF_OUTCOME_KIND: PolicyHandoffOutcomeKind = "policy_handoff_outcome"

type PolicyHandoffOutboxKind = Literal["policy_handoff_outbox"]
POLICY_HANDOFF_OUTBOX_KIND: PolicyHandoffOutboxKind = "policy_handoff_outbox"


class PolicyHandoffRequest(DecisionRecord):
    schema_id: PolicyHandoffCommandKind
    command_id: StableId
    execution: StopExecutionReference
    profile: PolicyHandoffProfile


class PolicyHandoffPreparation(DecisionRecord):
    schema_id: PolicyHandoffPreparationKind
    command_id: StableId
    request_hash: StateHashRef
    created_at: UtcTimestamp
    delta: PolicyHandoffChange


HANDOFF_FAILED: Final = "failed"
HANDOFF_CANCELLED: Final = "cancelled"


class PolicyHandoffOutcome(DecisionRecord):
    schema_id: PolicyHandoffOutcomeKind
    command_id: StableId
    request_hash: StateHashRef
    disposition: Literal["committed", "failed", "cancelled"]
    state: PolicyHandoffState | None
    failure_code: StableId | None

    @model_validator(mode="after")
    def _result(self) -> Self:
        if (self.disposition == DECISION_COMMITTED) != (self.state is not None) or (
            self.disposition != DECISION_COMMITTED
        ) != (self.failure_code is not None):
            raise ValueError("Save the exact failure or the committed incident state.")
        return self


class PolicyHandoffOutbox(DecisionRecord):
    schema_id: PolicyHandoffOutboxKind
    event_id: StableId
    command_id: StableId
    state: PolicyHandoffBinding
    observation_id: StableId
    delivery_status: Literal["waiting_for_delivery"]
