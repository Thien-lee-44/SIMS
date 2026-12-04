"""Record operator decisions on a policy handoff."""

from typing import Annotated, Final, Literal, Protocol, Self

from pydantic import Field, model_validator
from sqlalchemy.engine import Connection

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.full_model import FullStructuredOutput
from incident_platform.output.reference_output import CommonStructuredOutput
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    OperatorAuthorization,
)
from incident_platform.state.binding import StateHashRef
from incident_platform.state.final_state import DecisionRecord
from incident_platform.state.policy_handoff_state import (
    PolicyHandoffBinding,
    PolicyHandoffChange,
    PolicyHandoffState,
    PolicyOperatorAudit,
)

type PolicyOperatorRequestKind = Literal["policy_operator_request"]
POLICY_OPERATOR_REQUEST_KIND: PolicyOperatorRequestKind = "policy_operator_request"

type PolicyOperatorPreparationKind = Literal["policy_operator_preparation"]
POLICY_OPERATOR_PREPARATION_KIND: PolicyOperatorPreparationKind = "policy_operator_preparation"

type PolicyOperatorOutcomeKind = Literal["policy_operator_outcome"]
POLICY_OPERATOR_OUTCOME_KIND: PolicyOperatorOutcomeKind = "policy_operator_outcome"

type PolicyOperatorOutboxKind = Literal["policy_operator_outbox"]
POLICY_OPERATOR_OUTBOX_KIND: PolicyOperatorOutboxKind = "policy_operator_outbox"


class PolicyOperatorRequest(DecisionRecord):
    schema_id: PolicyOperatorRequestKind
    command_id: StableId
    before: PolicyHandoffBinding
    decision: Literal["accept", "revise", "reject"]
    reason: NonBlankText
    proposed_revision: (
        Annotated[
            FullStructuredOutput | CommonStructuredOutput, Field(discriminator="schema_id")
        ]
        | None
    )

    @model_validator(mode="after")
    def _revision(self) -> Self:
        if (self.decision == "revise") != (self.proposed_revision is not None):
            raise ValueError("Only a revision includes a separate proposed reply.")
        return self


class PolicyOperatorAuthorizationPort(Protocol):
    """Check identity and grants using the installed service.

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


class PolicyOperatorPreparation(DecisionRecord):
    schema_id: PolicyOperatorPreparationKind
    command_id: StableId
    request_hash: StateHashRef
    authorization: OperatorAuthorization
    delta: PolicyHandoffChange


OPERATOR_ACTION_FAILED: Final = "failed"
OPERATOR_ACTION_CANCELLED: Final = "cancelled"


class PolicyOperatorOutcome(DecisionRecord):
    schema_id: PolicyOperatorOutcomeKind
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
            raise ValueError("operator outcome requires exact committed State or failure")
        return self


class PolicyOperatorOutbox(DecisionRecord):
    schema_id: PolicyOperatorOutboxKind
    event_id: StableId
    command_id: StableId
    state: PolicyHandoffBinding
    operator_audit: PolicyOperatorAudit
    delivery_status: Literal["waiting_for_delivery"]
