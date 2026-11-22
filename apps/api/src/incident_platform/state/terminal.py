"""Exact terminal-only State2/Delta2 records; parsed claims grant no command authority."""

from collections.abc import Mapping
from hashlib import sha256
from typing import Annotated, Literal, Self, cast

import rfc8785
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.delta import DeltaActor

TERMINAL_RULES = "terminal-state-transition-r1"
UniqueIds = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class TerminalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _snapshot(cls, value: object) -> object:
        return source_snapshot(value)


class AssessmentReference(TerminalRecord):
    schema_id: Literal["terminal_assessment"]
    schema_version: Literal["1.0.0"]
    assessment_id: StableId
    artifact_hash: StateHashRef


class TerminalDecision(TerminalRecord):
    decision_id: StableId
    basis: StateBinding
    outcome: Literal["accepted_recommendation", "human_handoff"]
    reason: NonBlankText
    assessment: AssessmentReference
    unresolved_conflict_ids: UniqueIds
    mandatory_missing_information_ids: UniqueIds
    unverified_claim_ids: UniqueIds

    @model_validator(mode="after")
    def _supported(self) -> Self:
        if self.outcome == "accepted_recommendation" and self.unverified_claim_ids:
            raise ValueError("an accepted recommendation cannot contain unverified claims")
        return self


class TerminalBinding(TerminalRecord):
    schema_id: Literal["incident_state"]
    schema_version: Literal["2.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class OperatorAuditReference(TerminalRecord):
    schema_id: Literal["terminal_operator_audit"]
    schema_version: Literal["1.0.0"]
    audit_id: StableId
    artifact_hash: StateHashRef


class TerminalState(TerminalRecord):
    schema_id: Literal["incident_state"]
    schema_version: Literal["2.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    active_basis: StateBinding
    terminal: TerminalDecision
    operator_audits: tuple[OperatorAuditReference, ...]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        basis = self.active_basis
        if (self.run_id, self.incident_id) != (basis.run_id, basis.incident_id):
            raise ValueError("terminal State differs from its historical active scope")
        if self.terminal.basis != basis:
            raise ValueError("terminal decision must preserve the original active basis")
        if self.state_version != basis.state_version + 1 + len(self.operator_audits):
            raise ValueError("terminal State requires one finalization and ordered operator deltas")
        if len({audit.audit_id for audit in self.operator_audits}) != len(self.operator_audits):
            raise ValueError("operator audit identities cannot repeat")
        return self


class ProposedOutputReference(TerminalRecord):
    schema_id: Literal["structured_output"]
    schema_version: Literal["2.0.0", "3.0.0"]
    artifact_hash: StateHashRef


class OperatorAudit(TerminalRecord):
    """Historical operator audit claim; only the future command owner authenticates it."""

    schema_id: Literal["terminal_operator_audit"]
    schema_version: Literal["1.0.0"]
    audit_id: StableId
    before: TerminalBinding
    terminal_decision_id: StableId
    actor_id: StableId
    authorization_id: StableId
    authorization_source: StableId
    authorization_policy_version: StableId
    decision: Literal["accept", "revise", "reject"]
    reason: NonBlankText
    created_at: UtcTimestamp
    proposed_revision: ProposedOutputReference | None

    @model_validator(mode="after")
    def _revision(self) -> Self:
        if (self.decision == "revise") != (self.proposed_revision is not None):
            raise ValueError("only a revision carries a separately retained proposed output")
        return self


class FinalizeIncident(TerminalRecord):
    operation: Literal["finalize_incident"]
    decision: TerminalDecision


class RecordOperatorDecision(TerminalRecord):
    operation: Literal["record_operator_decision"]
    audit: OperatorAudit


class TerminalDelta(TerminalRecord):
    schema_id: Literal["state_delta"]
    schema_version: Literal["2.0.0"]
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    before: Annotated[StateBinding | TerminalBinding, Field(discriminator="schema_version")]
    actor: DeltaActor
    cause: NonBlankText
    created_at: UtcTimestamp
    transition_rules_version: Literal["terminal-state-transition-r1"]
    change: Annotated[FinalizeIncident | RecordOperatorDecision, Field(discriminator="operation")]

    @model_validator(mode="after")
    def _position(self) -> Self:
        if self.to_state_version != self.from_state_version + 1:
            raise ValueError("terminal delta versions must be adjacent")
        if (self.run_id, self.incident_id, self.from_state_version) != (
            self.before.run_id,
            self.before.incident_id,
            self.before.state_version,
        ):
            raise ValueError("terminal delta scope differs from its before binding")
        if isinstance(self.change, FinalizeIncident):
            if self.before != self.change.decision.basis or self.actor.kind != "service":
                raise ValueError(
                    "finalization records the installed service at the original active basis"
                )
        elif (
            self.before != self.change.audit.before
            or self.actor.kind != "operator"
            or self.actor.actor_id != self.change.audit.actor_id
            or self.created_at != self.change.audit.created_at
        ):
            raise ValueError("operator delta differs from its authenticated audit observation")
        return self


def parse_terminal[T: TerminalRecord](
    value: object, model: type[T], family: str, version: str
) -> T:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("terminal artifact must be an object")
    check_envelope(document, family, frozenset({version}))
    return model.model_validate(document)


def load_terminal_state(raw: str | bytes) -> TerminalState:
    return parse_terminal(strict_json_loads(raw), TerminalState, "incident_state", "2.0.0")


def load_terminal_delta(raw: str | bytes) -> TerminalDelta:
    return parse_terminal(strict_json_loads(raw), TerminalDelta, "state_delta", "2.0.0")


def canonical_terminal_record(value: TerminalRecord) -> bytes:
    if isinstance(value, TerminalState):
        checked: TerminalRecord = parse_terminal(value, TerminalState, "incident_state", "2.0.0")
    elif isinstance(value, TerminalDelta):
        checked = parse_terminal(value, TerminalDelta, "state_delta", "2.0.0")
    elif isinstance(value, OperatorAudit):
        checked = parse_terminal(value, OperatorAudit, "terminal_operator_audit", "1.0.0")
    else:
        raise TypeError("only registered terminal artifacts have a canonical document")
    document = cast(JsonValue, checked.model_dump(mode="json"))
    # Audit history is a sequence; only explicitly named diagnostic ID sets sort.
    paths = {
        (prefix + (name,))
        for prefix in (("terminal",), ("change", "decision"))
        for name in (
            "unresolved_conflict_ids",
            "mandatory_missing_information_ids",
            "unverified_claim_ids",
        )
    }

    def normalize(item: JsonValue, path: tuple[str, ...] = ()) -> JsonValue:
        if isinstance(item, dict):
            return {name: normalize(child, (*path, name)) for name, child in item.items()}
        if isinstance(item, list):
            values = [normalize(child, (*path, "*")) for child in item]
            if path in paths:
                return sorted(values, key=rfc8785.dumps)
            return values
        return item

    return rfc8785.dumps(normalize(document))


def terminal_hash(value: TerminalRecord) -> StateHashRef:
    return StateHashRef(
        value=sha256(canonical_terminal_record(value)).hexdigest(),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
    )


def bind_terminal_state(state: TerminalState) -> TerminalBinding:
    state = parse_terminal(state, TerminalState, "incident_state", "2.0.0")
    return TerminalBinding(
        schema_id="incident_state",
        schema_version="2.0.0",
        run_id=state.run_id,
        incident_id=state.incident_id,
        state_version=state.state_version,
        state_hash=terminal_hash(state),
    )
