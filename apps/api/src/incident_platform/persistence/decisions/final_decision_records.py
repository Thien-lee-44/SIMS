"""Requests, decisions and delivery records for final incident changes."""

from typing import Annotated, Final, Literal, Protocol, Self, get_args

from pydantic import AfterValidator, Field, StrictStr, model_validator
from sqlalchemy.engine import Connection

from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.final_decision import (
    DecisionAssessment,
    DecisionViolation,
    SharedReviewRecord,
    StateReviewRecord,
)
from incident_platform.output.full_model import FullStructuredOutput
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.output.reference_output import CommonStructuredOutput
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.final_state import (
    DecisionRecord,
    IncidentDecisionBinding,
    IncidentDecisionChange,
    IncidentDecisionState,
    OperatorAudit,
)

DECISION_COMMITTED: Final = "committed"
DECISION_NOT_FINISHED: Final = "not_finished"


class DecisionExecutionReference(DecisionRecord):
    service_id: StableId
    execution_id: StableId
    config_hash: StateHashRef


class StateReviewIntent(DecisionRecord):
    kind: Literal[OutputKind.STATE]
    execution: DecisionExecutionReference
    candidate: FullStructuredOutput
    context: FullOutputContext
    policy: AcceptancePolicyBundle
    source_receipt_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class SharedReviewIntent(DecisionRecord):
    kind: Literal[OutputKind.WITH_CONTEXT]
    execution: DecisionExecutionReference
    candidate: CommonStructuredOutput
    context: CommonOutputContext
    source_receipt_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class OperatorIntent(DecisionRecord):
    kind: Literal["operator"]
    before: IncidentDecisionBinding
    decision: Literal["accept", "revise", "reject"]
    proposed_revision: (
        Annotated[
            FullStructuredOutput | CommonStructuredOutput, Field(discriminator="schema_id")
        ]
        | None
    )

    @model_validator(mode="after")
    def _revision(self) -> Self:
        if (self.decision == "revise") != (self.proposed_revision is not None):
            raise ValueError("Only an operator revision includes a proposed reply.")
        return self


DecisionRequestKind = Literal["decision_request"]
DECISION_REQUEST: Final = get_args(DecisionRequestKind)[0]


class DecisionCommandRequest(DecisionRecord):
    schema_id: DecisionRequestKind
    command_id: StableId
    delta_id: StableId
    event_id: StableId
    service_id: StableId
    reason: NonBlankText
    intent: Annotated[StateReviewIntent | SharedReviewIntent | OperatorIntent, Field(discriminator="kind")]

    @property
    def before(self) -> StateBinding | IncidentDecisionBinding:
        if isinstance(self.intent, OperatorIntent):
            return self.intent.before
        assert self.intent.context.basis.kind == "state"
        return self.intent.context.basis.state

    @model_validator(mode="after")
    def _active_basis(self) -> Self:
        if not isinstance(self.intent, OperatorIntent):
            ctx = self.intent.context
            if ctx.basis.kind != "state" or self.intent.candidate.basis != ctx.basis:
                raise ValueError("final commands require the exact original State basis")
        return self


class OperatorAuthorization(DecisionRecord):
    """Use the installed permission checker's output for the exact requested action."""

    authorization_id: StableId
    actor_id: StableId
    source_id: StableId
    policy_version: StableId
    request_hash: StateHashRef


class OperatorAuthorizationPort(Protocol):
    """Check operator identity and grants through the installed service.

    verify_on must lock/check its actual database-side authorization on this
    connection until commit. It performs no model/network work. External-only
    authority cannot implement this atomic command contract and is refused.
    """

    def authorize(self, request: DecisionCommandRequest) -> OperatorAuthorization: ...
    def verify_on(
        self,
        connection: Connection,
        authorization: OperatorAuthorization,
        request: DecisionCommandRequest,
    ) -> object: ...


class CommandAcceptance(DecisionRecord):
    outcome: AcceptanceOutcome
    observation: Annotated[StateReviewRecord | SharedReviewRecord, Field(discriminator="kind")]
    violations: tuple[DecisionViolation, ...]
    operator_decision_requested: StrictStr | None


PreparedDecisionKind = Literal["prepared_decision"]
PREPARED_DECISION: Final = get_args(PreparedDecisionKind)[0]


class DecisionCommandPreparation(DecisionRecord):
    schema_id: PreparedDecisionKind
    command_id: StableId
    request_hash: StateHashRef
    delta: IncidentDecisionChange | None
    assessment: DecisionAssessment | None
    acceptance: CommandAcceptance | None
    authorization: OperatorAuthorization | None
    source_material: StrictStr


DecisionResultKind = Literal["decision_result"]
DECISION_RESULT: Final = get_args(DecisionResultKind)[0]


DECISION_REVIEW_CANCELLED: Final = "cancelled"
DECISION_REVIEW_FAILED: Final = "failed"


class DecisionCommandOutcome(DecisionRecord):
    schema_id: DecisionResultKind
    command_id: StableId
    request_hash: StateHashRef
    disposition: Literal["committed", "not_finished", "failed", "cancelled"]
    state: IncidentDecisionState | None
    failure_code: StableId | None

    @model_validator(mode="after")
    def _committed(self) -> Self:
        if (self.disposition == DECISION_COMMITTED) != (self.state is not None):
            raise ValueError("only committed command outcomes contain state with a final decision")
        if (self.disposition in {DECISION_REVIEW_FAILED, DECISION_REVIEW_CANCELLED}) != (self.failure_code is not None):
            raise ValueError("only failed/cancelled commands carry an explicit safe failure code")
        return self


DecisionEventKind = Literal["decision_event"]
DECISION_EVENT: Final = get_args(DecisionEventKind)[0]


class DecisionEventToSend(DecisionRecord):
    schema_id: DecisionEventKind
    event_id: StableId
    command_id: StableId
    state: IncidentDecisionBinding
    decision_id: StableId
    operator_audit: OperatorAudit | None
    delivery_status: Literal["waiting_for_delivery"]


class FinalDecisionRunCheck(Protocol):
    """Check the run and trace against the installed stores.

    On this connection check the recorded run, its settings and the policy,
    exact run/incident/active basis and every observed context counter. Unknown or
    in-flight execution facts reject admission. Commit-time checks must keep
    the locks on the relevant records through commit; no model/network work is allowed.
    The production runner adapter is intentionally a separate integration gate.
    """

    def verify_on(self, connection: Connection, request: DecisionCommandRequest) -> object: ...
