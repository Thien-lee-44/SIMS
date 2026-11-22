"""Exact opt-in policy command records, separate from terminal command/assessment1."""

from typing import Literal, Self

from pydantic import model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.policy_handoff import PolicyHandoffProfile, StopExecutionReference
from incident_platform.state.binding import StateHashRef
from incident_platform.state.policy_terminal import (
    PolicyTerminalBinding,
    PolicyTerminalDelta,
    PolicyTerminalState,
)
from incident_platform.state.terminal import TerminalRecord


class PolicyHandoffRequest(TerminalRecord):
    schema_id: Literal["policy_handoff_command"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    execution: StopExecutionReference
    profile: PolicyHandoffProfile


class PolicyHandoffPreparation(TerminalRecord):
    schema_id: Literal["policy_handoff_preparation"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    request_hash: StateHashRef
    created_at: UtcTimestamp
    delta: PolicyTerminalDelta


class PolicyHandoffOutcome(TerminalRecord):
    schema_id: Literal["policy_handoff_outcome"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    request_hash: StateHashRef
    disposition: Literal["committed", "failed", "cancelled"]
    state: PolicyTerminalState | None
    failure_code: StableId | None

    @model_validator(mode="after")
    def _result(self) -> Self:
        if (self.disposition == "committed") != (self.state is not None) or (
            self.disposition != "committed"
        ) != (self.failure_code is not None):
            raise ValueError("policy command outcome must retain exact failure or committed State")
        return self


class PolicyHandoffOutbox(TerminalRecord):
    schema_id: Literal["policy_handoff_outbox"]
    schema_version: Literal["1.0.0"]
    event_id: StableId
    command_id: StableId
    state: PolicyTerminalBinding
    observation_id: StableId
    delivery_status: Literal["pending"]
