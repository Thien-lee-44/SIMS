"""Exact terminal-only State3/Delta3: system stop provenance, no acceptance coercion."""

from typing import Annotated, Literal, Self, cast

import rfc8785
from pydantic import Field, JsonValue, model_validator

from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.policy_handoff import PolicyHandoffObservation
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.terminal import (
    ProposedOutputReference,
    TerminalRecord,
    parse_terminal,
)

POLICY_TERMINAL_RULES = "system-policy-terminal-r1"


class PolicyTerminalBinding(TerminalRecord):
    schema_id: Literal["incident_state"]
    schema_version: Literal["3.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class PolicyAuditReference(TerminalRecord):
    schema_id: Literal["terminal_operator_audit"]
    schema_version: Literal["2.0.0"]
    audit_id: StableId
    artifact_hash: StateHashRef


class PolicyTerminalState(TerminalRecord):
    schema_id: Literal["incident_state"]
    schema_version: Literal["3.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    active_basis: StateBinding
    terminal_kind: Literal["system_policy_handoff"]
    observation: PolicyHandoffObservation
    operator_audits: tuple[PolicyAuditReference, ...]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        original = self.observation.basis
        if original.kind != "state" or original.state != self.active_basis:
            raise ValueError("State3 requires original State-bound policy provenance")
        if (self.run_id, self.incident_id) != (
            self.active_basis.run_id,
            self.active_basis.incident_id,
        ) or self.state_version != self.active_basis.state_version + 1 + len(self.operator_audits):
            raise ValueError("policy terminal State scope or adjacent history differs")
        if len({a.audit_id for a in self.operator_audits}) != len(self.operator_audits):
            raise ValueError("policy operator history cannot repeat identities")
        return self


class PolicyOperatorAudit(TerminalRecord):
    schema_id: Literal["terminal_operator_audit"]
    schema_version: Literal["2.0.0"]
    audit_id: StableId
    before: PolicyTerminalBinding
    terminal_observation_id: StableId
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
            raise ValueError("only revision retains a separately proposed output")
        return self


class PolicyFinalize(TerminalRecord):
    operation: Literal["finalize_policy_handoff"]
    observation: PolicyHandoffObservation


class PolicyAuditChange(TerminalRecord):
    operation: Literal["record_policy_operator_decision"]
    audit: PolicyOperatorAudit


class PolicyTerminalDelta(TerminalRecord):
    schema_id: Literal["state_delta"]
    schema_version: Literal["3.0.0"]
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    before: Annotated[StateBinding | PolicyTerminalBinding, Field(discriminator="schema_version")]
    actor: DeltaActor
    cause: NonBlankText
    created_at: UtcTimestamp
    transition_rules_version: Literal["system-policy-terminal-r1"]
    change: Annotated[PolicyFinalize | PolicyAuditChange, Field(discriminator="operation")]

    @model_validator(mode="after")
    def _position(self) -> Self:
        if self.to_state_version != self.from_state_version + 1 or (
            self.run_id,
            self.incident_id,
            self.from_state_version,
        ) != (self.before.run_id, self.before.incident_id, self.before.state_version):
            raise ValueError("policy delta requires exact adjacent original scope")
        if isinstance(self.change, PolicyFinalize):
            basis = self.change.observation.basis
            if basis.kind != "state" or basis.state != self.before or self.actor.kind != "service":
                raise ValueError("policy finalization requires a service and exact State basis")
        elif (
            self.before != self.change.audit.before
            or self.actor.kind != "operator"
            or self.actor.actor_id != self.change.audit.actor_id
            or self.created_at != self.change.audit.created_at
        ):
            raise ValueError("operator delta differs from original authenticated audit")
        return self


def policy_bytes(value: TerminalRecord) -> bytes:
    """Complete new document; diagnostic IDs are sets, source/audit order is retained."""
    document = cast(JsonValue, type(value).model_validate(value).model_dump(mode="json"))

    def normalize(item: JsonValue, name: str = "") -> JsonValue:
        if isinstance(item, dict):
            return {key: normalize(child, key) for key, child in item.items()}
        if isinstance(item, list):
            values = [normalize(child) for child in item]
            if name in {"unresolved_conflict_ids", "mandatory_missing_information_ids"}:
                return sorted(values, key=rfc8785.dumps)
            return values
        return item

    return rfc8785.dumps(normalize(document))


def policy_hash(value: TerminalRecord) -> StateHashRef:
    from hashlib import sha256

    return StateHashRef(
        value=sha256(policy_bytes(value)).hexdigest(),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
    )


def bind_policy_terminal(state: PolicyTerminalState) -> PolicyTerminalBinding:
    checked = parse_terminal(state, PolicyTerminalState, "incident_state", "3.0.0")
    return PolicyTerminalBinding(
        schema_id="incident_state",
        schema_version="3.0.0",
        run_id=checked.run_id,
        incident_id=checked.incident_id,
        state_version=checked.state_version,
        state_hash=policy_hash(checked),
    )


def load_policy_terminal_state(raw: str | bytes) -> PolicyTerminalState:
    return parse_terminal(strict_json_loads(raw), PolicyTerminalState, "incident_state", "3.0.0")


def load_policy_terminal_delta(raw: str | bytes) -> PolicyTerminalDelta:
    return parse_terminal(strict_json_loads(raw), PolicyTerminalDelta, "state_delta", "3.0.0")


def apply_policy_terminal_delta(
    state: IncidentState | PolicyTerminalState, delta: PolicyTerminalDelta
) -> PolicyTerminalState:
    """Pure lifecycle consistency only; no ownership/authentication follows from parsing."""
    checked = parse_terminal(delta, PolicyTerminalDelta, "state_delta", "3.0.0")
    if isinstance(state, PolicyTerminalState):
        current = parse_terminal(state, PolicyTerminalState, "incident_state", "3.0.0")
        if not isinstance(
            checked.change, PolicyAuditChange
        ) or checked.before != bind_policy_terminal(current):
            raise ValueError("policy terminal State only accepts its exact next operator audit")
        audit = checked.change.audit
        if audit.terminal_observation_id != current.observation.observation_id:
            raise ValueError("operator audit addresses another policy handoff")
        ref = PolicyAuditReference(
            schema_id="terminal_operator_audit",
            schema_version="2.0.0",
            audit_id=audit.audit_id,
            artifact_hash=policy_hash(audit),
        )
        return PolicyTerminalState.model_validate(
            {
                **current.model_dump(mode="json"),
                "state_version": checked.to_state_version,
                "operator_audits": (*current.operator_audits, ref),
            }
        )
    active = parse_incident_state(source_snapshot(state))
    if not isinstance(checked.change, PolicyFinalize) or checked.before != bind_incident_state(
        active
    ):
        raise ValueError("original active State and policy finalization required")
    observed = checked.change.observation
    if set(observed.unresolved_conflict_ids) != {
        c.conflict_id for c in active.conflicts if c.status == "unresolved"
    } or set(observed.mandatory_missing_information_ids) != {
        m.missing_information_id for m in active.mandatory_missing_information
    }:
        raise ValueError("policy stop cannot drop or invent unresolved State items")
    return PolicyTerminalState(
        schema_id="incident_state",
        schema_version="3.0.0",
        run_id=active.run_id,
        incident_id=active.incident_id,
        state_version=checked.to_state_version,
        active_basis=bind_incident_state(active),
        terminal_kind="system_policy_handoff",
        observation=observed,
        operator_audits=(),
    )


def load_policy_operator_audit(raw: str | bytes) -> PolicyOperatorAudit:
    return parse_terminal(
        strict_json_loads(raw), PolicyOperatorAudit, "terminal_operator_audit", "2.0.0"
    )
