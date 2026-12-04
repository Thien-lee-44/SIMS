"""Keep the system handoff reason and any later operator decisions."""

from typing import Annotated, Literal, Self, cast

from pydantic import Field, JsonValue, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.policy_handoff import PolicyHandoffObservation
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.final_state import (
    DecisionRecord,
    ProposedOutputReference,
)
from incident_platform.state.finish_incident import matches_open_items
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState

HANDOFF_CHANGE_RULE = "apply_handoff_policy"
type PolicyHandoffStateKind = Literal["policy_handoff_state"]
POLICY_HANDOFF_STATE_KIND: PolicyHandoffStateKind = "policy_handoff_state"
type PolicyHandoffChangeKind = Literal["policy_handoff_change"]
POLICY_HANDOFF_CHANGE_KIND: PolicyHandoffChangeKind = "policy_handoff_change"
type PolicyOperatorAuditKind = Literal["policy_operator_audit"]
POLICY_OPERATOR_AUDIT_KIND: PolicyOperatorAuditKind = "policy_operator_audit"


class PolicyHandoffBinding(DecisionRecord):
    schema_id: PolicyHandoffStateKind
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class PolicyAuditReference(DecisionRecord):
    schema_id: PolicyOperatorAuditKind
    audit_id: StableId
    artifact_hash: StateHashRef


class PolicyHandoffState(DecisionRecord):
    schema_id: PolicyHandoffStateKind
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    active_basis: StateBinding
    handoff_kind: Literal["system_policy_handoff"]
    observation: PolicyHandoffObservation
    operator_audits: tuple[PolicyAuditReference, ...]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        original = self.observation.basis
        if original.kind != "state" or original.state != self.active_basis:
            raise ValueError("The handoff must refer to the original state.")
        if (self.run_id, self.incident_id) != (
            self.active_basis.run_id,
            self.active_basis.incident_id,
        ) or self.state_version != self.active_basis.state_version + 1 + len(self.operator_audits):
            raise ValueError("policy state with a final decision scope or adjacent history differs")
        if len({a.audit_id for a in self.operator_audits}) != len(self.operator_audits):
            raise ValueError("policy operator history cannot repeat identities")
        return self


class PolicyOperatorAudit(DecisionRecord):
    schema_id: PolicyOperatorAuditKind
    audit_id: StableId
    before: PolicyHandoffBinding
    handoff_observation_id: StableId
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
            raise ValueError("Only a revision includes a separate proposed reply.")
        return self


class PolicyFinalize(DecisionRecord):
    operation: Literal["finalize_policy_handoff"]
    observation: PolicyHandoffObservation


class PolicyAuditChange(DecisionRecord):
    operation: Literal["record_policy_operator_decision"]
    audit: PolicyOperatorAudit


class PolicyHandoffChange(DecisionRecord):
    schema_id: PolicyHandoffChangeKind
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    before: Annotated[StateBinding | PolicyHandoffBinding, Field(discriminator="schema_id")]
    actor: DeltaActor
    cause: NonBlankText
    created_at: UtcTimestamp
    change_rule: Literal["apply_handoff_policy"]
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


def policy_bytes(value: DecisionRecord) -> bytes:
    """Sort sets of issue IDs and keep the order of sources and audit entries."""
    document = cast(JsonValue, type(value).model_validate(value).model_dump(mode="json"))

    def normalize(item: JsonValue, name: str = "") -> JsonValue:
        if isinstance(item, dict):
            return {key: normalize(child, key) for key, child in item.items()}
        if isinstance(item, list):
            values = [normalize(child) for child in item]
            if name in {"unresolved_conflict_ids", "mandatory_missing_information_ids"}:
                return sorted(values, key=write_stable_json)
            return values
        return item

    return write_stable_json(normalize(document))


def policy_hash(value: DecisionRecord) -> StateHashRef:
    return StateHashRef(
        value=hash_bytes(policy_bytes(value)),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
    )


def bind_policy_handoff_state(state: PolicyHandoffState) -> PolicyHandoffBinding:
    checked = PolicyHandoffState.model_validate(state)
    return PolicyHandoffBinding(
        schema_id=POLICY_HANDOFF_STATE_KIND,
        run_id=checked.run_id,
        incident_id=checked.incident_id,
        state_version=checked.state_version,
        state_hash=policy_hash(checked),
    )


def load_policy_handoff_state(raw: str | bytes) -> PolicyHandoffState:
    return PolicyHandoffState.model_validate(strict_json_loads(raw))


def load_policy_handoff_change(raw: str | bytes) -> PolicyHandoffChange:
    return PolicyHandoffChange.model_validate(strict_json_loads(raw))


def apply_policy_handoff_change(
    state: IncidentState | PolicyHandoffState, delta: PolicyHandoffChange
) -> PolicyHandoffState:
    """Apply a recorded handoff or decision after checking its link to state."""
    checked = PolicyHandoffChange.model_validate(delta)
    if isinstance(state, PolicyHandoffState):
        return _record_policy_decision(state, checked)
    return _finish_policy_handoff(state, checked)


def _finish_policy_handoff(state: IncidentState, delta: PolicyHandoffChange) -> PolicyHandoffState:
    active = parse_incident_state(copy_source_values(state))
    change = delta.change
    if (
        not isinstance(change, PolicyFinalize)
        or delta.before != (active_binding := bind_incident_state(active))
    ):
        raise ValueError("original active State and policy finalization required")
    observed = change.observation
    if not matches_open_items(
        active, observed.unresolved_conflict_ids, observed.mandatory_missing_information_ids
    ):
        raise ValueError("policy stop cannot drop or invent unresolved State items")
    return PolicyHandoffState(
        schema_id=POLICY_HANDOFF_STATE_KIND,
        run_id=active.run_id,
        incident_id=active.incident_id,
        state_version=delta.to_state_version,
        active_basis=active_binding,
        handoff_kind="system_policy_handoff",
        observation=observed,
        operator_audits=(),
    )


def _record_policy_decision(
    state: PolicyHandoffState, delta: PolicyHandoffChange
) -> PolicyHandoffState:
    current = PolicyHandoffState.model_validate(state)
    change = delta.change
    if not isinstance(change, PolicyAuditChange) or delta.before != bind_policy_handoff_state(current):
        raise ValueError("policy state with a final decision only accepts its exact next operator audit")
    audit = change.audit
    if audit.handoff_observation_id != current.observation.observation_id:
        raise ValueError("operator audit addresses another policy handoff")
    ref = PolicyAuditReference(
        schema_id=POLICY_OPERATOR_AUDIT_KIND,
        audit_id=audit.audit_id,
        artifact_hash=policy_hash(audit),
    )
    return PolicyHandoffState.model_validate(
        {
            **current.model_dump(mode="json"),
            "state_version": delta.to_state_version,
            "operator_audits": (*current.operator_audits, ref),
        }
    )
