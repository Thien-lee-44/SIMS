"""Exact State3 operator commands; submitted records never grant authorization."""

from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, model_validator
from sqlalchemy.engine import Connection

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.common_model import CommonStructuredOutput
from incident_platform.output.full_model import FullStructuredOutput
from incident_platform.persistence.terminal_records import OperatorAuthorization
from incident_platform.state.binding import StateHashRef
from incident_platform.state.policy_terminal import (
    PolicyOperatorAudit,
    PolicyTerminalBinding,
    PolicyTerminalDelta,
    PolicyTerminalState,
)
from incident_platform.state.terminal import TerminalRecord


class PolicyOperatorRequest(TerminalRecord):
    schema_id: Literal["policy_operator_request"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    before: PolicyTerminalBinding
    decision: Literal["accept", "revise", "reject"]
    reason: NonBlankText
    proposed_revision: (
        Annotated[
            FullStructuredOutput | CommonStructuredOutput, Field(discriminator="schema_version")
        ]
        | None
    )

    @model_validator(mode="after")
    def _revision(self) -> Self:
        if (self.decision == "revise") != (self.proposed_revision is not None):
            raise ValueError("only revision retains a separately proposed output")
        return self


class PolicyOperatorAuthorizationPort(Protocol):
    """Installed identity/grant owner, never a submitted authorization flag.

    verify_on must lock/check actual authorization through commit on this connection.
    No network/model work; external-only grants cannot meet atomic revocation semantics.
    """

    def authorize(self, request: PolicyOperatorRequest) -> OperatorAuthorization: ...

    def verify_on(
        self,
        connection: Connection,
        authorization: OperatorAuthorization,
        request: PolicyOperatorRequest,
    ) -> object: ...


class PolicyOperatorPreparation(TerminalRecord):
    schema_id: Literal["policy_operator_preparation"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    request_hash: StateHashRef
    authorization: OperatorAuthorization
    delta: PolicyTerminalDelta


class PolicyOperatorOutcome(TerminalRecord):
    schema_id: Literal["policy_operator_outcome"]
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
            raise ValueError("operator outcome requires exact committed State or failure")
        return self


class PolicyOperatorOutbox(TerminalRecord):
    schema_id: Literal["policy_operator_outbox"]
    schema_version: Literal["1.0.0"]
    event_id: StableId
    command_id: StableId
    state: PolicyTerminalBinding
    operator_audit: PolicyOperatorAudit
    delivery_status: Literal["pending"]
