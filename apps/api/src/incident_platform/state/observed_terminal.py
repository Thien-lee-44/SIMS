"""Exact output4 terminal-only State3/Delta3; parsing confers no live authority."""

from hashlib import sha256
from typing import Literal, Self

import rfc8785
from pydantic import model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.full_model import FullRecord
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.model import IncidentState
from incident_platform.state.terminal import UniqueIds


class ObservedAssessmentReference(FullRecord):
    schema_id: Literal["terminal_assessment"]
    schema_version: Literal["2.0.0"]
    assessment_id: StableId
    artifact_hash: StateHashRef


class ObservedTerminalDecision(FullRecord):
    decision_id: StableId
    basis: StateBinding
    outcome: Literal["accepted_recommendation", "human_handoff"]
    reason: NonBlankText
    assessment: ObservedAssessmentReference
    unresolved_conflict_ids: UniqueIds
    mandatory_missing_information_ids: UniqueIds
    unverified_claim_ids: UniqueIds

    @model_validator(mode="after")
    def _supported(self) -> Self:
        if self.outcome == "accepted_recommendation" and (
            self.unverified_claim_ids or self.unresolved_conflict_ids or self.mandatory_missing_information_ids
        ):
            raise ValueError("accepted recommendation cannot discard unresolved or unverified items")
        return self


class ObservedTerminalBinding(FullRecord):
    schema_id: Literal["incident_state"]
    schema_version: Literal["3.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class ObservedTerminalState(FullRecord):
    schema_id: Literal["incident_state"]
    schema_version: Literal["3.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    active_basis: StateBinding
    terminal: ObservedTerminalDecision

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if (self.run_id, self.incident_id, self.state_version) != (
            self.active_basis.run_id, self.active_basis.incident_id, self.active_basis.state_version + 1
        ) or self.terminal.basis != self.active_basis:
            raise ValueError("terminal successor must retain exact adjacent active State")
        return self


class ObservedTerminalDelta(FullRecord):
    schema_id: Literal["state_delta"]
    schema_version: Literal["3.0.0"]
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    before: StateBinding
    actor: DeltaActor
    cause: NonBlankText
    created_at: UtcTimestamp
    transition_rules_version: Literal["observed-terminal-state-transition-r1"]
    operation: Literal["finalize_incident"]
    decision: ObservedTerminalDecision

    @model_validator(mode="after")
    def _position(self) -> Self:
        if self.to_state_version != self.from_state_version + 1 or (
            self.run_id, self.incident_id, self.from_state_version
        ) != (self.before.run_id, self.before.incident_id, self.before.state_version):
            raise ValueError("terminal transition requires exact adjacent State position")
        if self.decision.basis != self.before or self.actor.kind != "service":
            raise ValueError("terminal transition must retain original basis and installed service")
        return self


def canonical_observed_terminal(value: ObservedTerminalState | ObservedTerminalDelta) -> bytes:
    checked = type(value).model_validate(value)
    document = checked.model_dump(mode="json")
    decision = document["terminal"] if isinstance(checked, ObservedTerminalState) else document["decision"]
    for name in ("unresolved_conflict_ids", "mandatory_missing_information_ids", "unverified_claim_ids"):
        decision[name] = sorted(decision[name], key=rfc8785.dumps)
    return rfc8785.dumps(document)


def bind_observed_terminal(state: ObservedTerminalState) -> ObservedTerminalBinding:
    checked = ObservedTerminalState.model_validate(state)
    return ObservedTerminalBinding(schema_id="incident_state", schema_version="3.0.0",
        run_id=checked.run_id, incident_id=checked.incident_id, state_version=checked.state_version,
        state_hash=StateHashRef(value=sha256(canonical_observed_terminal(checked)).hexdigest(),
                               hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1"))


def apply_observed_terminal(state: IncidentState, delta: ObservedTerminalDelta) -> ObservedTerminalState:
    checked = ObservedTerminalDelta.model_validate(delta)
    if checked.before != bind_incident_state(state):
        raise ValueError("terminal transition differs from original active State")
    if set(checked.decision.unresolved_conflict_ids) != {
        item.conflict_id for item in state.conflicts if item.status == "unresolved"
    } or set(checked.decision.mandatory_missing_information_ids) != {
        item.missing_information_id for item in state.mandatory_missing_information
    }:
        raise ValueError("terminal transition cannot drop or invent State items")
    return ObservedTerminalState(schema_id="incident_state", schema_version="3.0.0",
        run_id=state.run_id, incident_id=state.incident_id, state_version=checked.to_state_version,
        active_basis=checked.before, terminal=checked.decision)


def load_observed_terminal_state(raw: str | bytes) -> ObservedTerminalState:
    document = strict_json_loads(raw)
    check_envelope(document, "incident_state", frozenset({"3.0.0"}))
    return ObservedTerminalState.model_validate(document)


def load_observed_terminal_delta(raw: str | bytes) -> ObservedTerminalDelta:
    document = strict_json_loads(raw)
    check_envelope(document, "state_delta", frozenset({"3.0.0"}))
    return ObservedTerminalDelta.model_validate(document)
