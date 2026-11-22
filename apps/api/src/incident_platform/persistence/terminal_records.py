"""Exact owned terminal-command observations; parsing never produces authority."""

from typing import Annotated, Literal, Protocol, Self

from pydantic import AfterValidator, Field, StrictStr, model_validator
from sqlalchemy.engine import Connection

from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_model import CommonStructuredOutput
from incident_platform.output.full_model import FullStructuredOutput
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.output.terminal import (
    Output2Assessment,
    Output3Assessment,
    TerminalAssessment,
    TerminalViolation,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.terminal import (
    OperatorAudit,
    TerminalBinding,
    TerminalDelta,
    TerminalRecord,
    TerminalState,
)


class TerminalExecutionReference(TerminalRecord):
    owner_id: StableId
    execution_id: StableId
    config_hash: StateHashRef


class Output2Intent(TerminalRecord):
    kind: Literal["output2"]
    execution: TerminalExecutionReference
    candidate: FullStructuredOutput
    context: FullOutputContext
    policy: AcceptancePolicyBundle
    source_receipt_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class Output3Intent(TerminalRecord):
    kind: Literal["output3"]
    execution: TerminalExecutionReference
    candidate: CommonStructuredOutput
    context: CommonOutputContext
    source_receipt_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class OperatorIntent(TerminalRecord):
    kind: Literal["operator"]
    before: TerminalBinding
    decision: Literal["accept", "revise", "reject"]
    proposed_revision: (
        Annotated[
            FullStructuredOutput | CommonStructuredOutput, Field(discriminator="schema_version")
        ]
        | None
    )

    @model_validator(mode="after")
    def _revision(self) -> Self:
        if (self.decision == "revise") != (self.proposed_revision is not None):
            raise ValueError("only operator revision retains a proposed output")
        return self


class TerminalCommandRequest(TerminalRecord):
    schema_id: Literal["terminal_command_request"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    delta_id: StableId
    event_id: StableId
    service_id: StableId
    reason: NonBlankText
    intent: Annotated[Output2Intent | Output3Intent | OperatorIntent, Field(discriminator="kind")]

    @property
    def before(self) -> StateBinding | TerminalBinding:
        if isinstance(self.intent, OperatorIntent):
            return self.intent.before
        assert self.intent.context.basis.kind == "state"
        return self.intent.context.basis.state

    @model_validator(mode="after")
    def _active_basis(self) -> Self:
        if not isinstance(self.intent, OperatorIntent):
            ctx = self.intent.context
            if ctx.basis.kind != "state" or self.intent.candidate.basis != ctx.basis:
                raise ValueError("terminal commands require the exact original State basis")
        return self


class OperatorAuthorization(TerminalRecord):
    """Installed owner output, bound to exact intent; never accepted from a caller."""

    authorization_id: StableId
    actor_id: StableId
    source_id: StableId
    policy_version: StableId
    request_hash: StateHashRef


class OperatorAuthorizationPort(Protocol):
    """Installed authenticated owner, not a caller-supplied grant checker.

    verify_on must lock/check its actual database-side authorization on this
    connection until commit. It performs no model/network work. External-only
    authority cannot implement this atomic command contract and is refused.
    """

    def authorize(self, request: TerminalCommandRequest) -> OperatorAuthorization: ...
    def verify_on(
        self,
        connection: Connection,
        authorization: OperatorAuthorization,
        request: TerminalCommandRequest,
    ) -> object: ...


class CommandAcceptance(TerminalRecord):
    outcome: AcceptanceOutcome
    observation: Annotated[Output2Assessment | Output3Assessment, Field(discriminator="kind")]
    violations: tuple[TerminalViolation, ...]
    operator_decision_requested: StrictStr | None


class TerminalCommandPreparation(TerminalRecord):
    schema_id: Literal["terminal_command_preparation"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    request_hash: StateHashRef
    delta: TerminalDelta | None
    assessment: TerminalAssessment | None
    acceptance: CommandAcceptance | None
    authorization: OperatorAuthorization | None
    source_material: StrictStr


class TerminalCommandOutcome(TerminalRecord):
    schema_id: Literal["terminal_command_outcome"]
    schema_version: Literal["1.0.0"]
    command_id: StableId
    request_hash: StateHashRef
    disposition: Literal["committed", "not_terminal", "failed", "cancelled"]
    state: TerminalState | None
    failure_code: StableId | None

    @model_validator(mode="after")
    def _committed(self) -> Self:
        if (self.disposition == "committed") != (self.state is not None):
            raise ValueError("only committed command outcomes contain terminal State")
        if (self.disposition in {"failed", "cancelled"}) != (self.failure_code is not None):
            raise ValueError("only failed/cancelled commands carry an explicit safe failure code")
        return self


class PendingTerminalEvent(TerminalRecord):
    schema_id: Literal["terminal_outbox_event"]
    schema_version: Literal["1.0.0"]
    event_id: StableId
    command_id: StableId
    state: TerminalBinding
    terminal_decision_id: StableId
    operator_audit: OperatorAudit | None
    delivery_status: Literal["pending"]


class TerminalExecutionOwner(Protocol):
    """Installed execution/trace owner, never an imported archive or verified flag.

    On this connection verify the selected owned execution, frozen config/policy,
    exact run/incident/active basis and every observed context counter. Unknown or
    in-flight execution facts reject admission. Commit-time checks must retain
    the relevant ownership locks through commit; no model/network work is allowed.
    The production runner adapter is intentionally a separate integration gate.
    """

    def verify_on(self, connection: Connection, request: TerminalCommandRequest) -> object: ...
