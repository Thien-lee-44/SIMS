"""Final decision records and later operator reviews."""

from typing import Annotated, Literal, Self, cast

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.model import OutputKind
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.delta import DeltaActor

DECISION_CHANGE_RULE = "record_incident_decision"
type DecisionAssessmentKind = Literal["decision_assessment"]
DECISION_ASSESSMENT: DecisionAssessmentKind = "decision_assessment"
type DecisionStateKind = Literal["incident_decision_state"]
DECISION_STATE_KIND: DecisionStateKind = "incident_decision_state"
type DecisionChangeKind = Literal["incident_decision_change"]
DECISION_CHANGE_KIND: DecisionChangeKind = "incident_decision_change"
UniqueIds = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class DecisionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _copy_decision_input(cls, value: object) -> object:
        return copy_source_values(value)


class DecisionAssessmentRef(DecisionRecord):
    schema_id: DecisionAssessmentKind
    assessment_id: StableId
    artifact_hash: StateHashRef


class FinalDecision(DecisionRecord):
    decision_id: StableId
    basis: StateBinding
    outcome: Literal["accepted_recommendation", "human_handoff"]
    reason: NonBlankText
    assessment: DecisionAssessmentRef
    unresolved_conflict_ids: UniqueIds
    mandatory_missing_information_ids: UniqueIds
    unverified_claim_ids: UniqueIds

    @model_validator(mode="after")
    def _supported(self) -> Self:
        if self.outcome == ACCEPTED_RECOMMENDATION and self.unverified_claim_ids:
            raise ValueError("an accepted recommendation cannot contain unverified claims")
        return self


class IncidentDecisionBinding(DecisionRecord):
    schema_id: DecisionStateKind
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class OperatorAuditReference(DecisionRecord):
    schema_id: Literal["operator_decision_audit"]
    audit_id: StableId
    artifact_hash: StateHashRef


class IncidentDecisionState(DecisionRecord):
    schema_id: DecisionStateKind
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    active_basis: StateBinding
    final_decision: FinalDecision
    operator_audits: tuple[OperatorAuditReference, ...]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        basis = self.active_basis
        if (self.run_id, self.incident_id) != (basis.run_id, basis.incident_id):
            raise ValueError("state with a final decision differs from its historical active scope")
        if self.final_decision.basis != basis:
            raise ValueError("The final decision must use the original incident state.")
        if self.state_version != basis.state_version + 1 + len(self.operator_audits):
            raise ValueError("state with a final decision requires one finalization and ordered operator deltas")
        if len({audit.audit_id for audit in self.operator_audits}) != len(self.operator_audits):
            raise ValueError("operator audit identities cannot repeat")
        return self


class ProposedOutputReference(DecisionRecord):
    schema_id: Literal[OutputKind.STATE, OutputKind.WITH_CONTEXT]
    artifact_hash: StateHashRef


class OperatorAudit(DecisionRecord):
    """A record of the operator identity and the reason for their decision."""

    schema_id: Literal["operator_decision_audit"]
    audit_id: StableId
    before: IncidentDecisionBinding
    decision_id: StableId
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
            raise ValueError("A revision needs a proposed reply. Other decisions leave it empty.")
        return self


class FinalizeIncident(DecisionRecord):
    operation: Literal["finalize_incident"]
    decision: FinalDecision


class RecordOperatorDecision(DecisionRecord):
    operation: Literal["record_operator_decision"]
    audit: OperatorAudit


class IncidentDecisionChange(DecisionRecord):
    schema_id: DecisionChangeKind
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    before: Annotated[StateBinding | IncidentDecisionBinding, Field(discriminator="schema_id")]
    actor: DeltaActor
    cause: NonBlankText
    created_at: UtcTimestamp
    change_rule: Literal["record_incident_decision"]
    change: Annotated[FinalizeIncident | RecordOperatorDecision, Field(discriminator="operation")]

    @model_validator(mode="after")
    def _position(self) -> Self:
        if self.to_state_version != self.from_state_version + 1:
            raise ValueError("final delta versions must be adjacent")
        if (self.run_id, self.incident_id, self.from_state_version) != (
            self.before.run_id,
            self.before.incident_id,
            self.before.state_version,
        ):
            raise ValueError("final delta scope differs from its before binding")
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


def load_incident_decision_state(raw: str | bytes) -> IncidentDecisionState:
    return IncidentDecisionState.model_validate(strict_json_loads(raw))


def load_incident_decision_change(raw: str | bytes) -> IncidentDecisionChange:
    return IncidentDecisionChange.model_validate(strict_json_loads(raw))


def decision_record_json_bytes(value: DecisionRecord) -> bytes:
    if isinstance(value, IncidentDecisionState):
        checked: DecisionRecord = IncidentDecisionState.model_validate(value)
    elif isinstance(value, IncidentDecisionChange):
        checked = IncidentDecisionChange.model_validate(value)
    elif isinstance(value, OperatorAudit):
        checked = OperatorAudit.model_validate(value)
    else:
        raise TypeError("Supply a decision state, decision change or operator audit.")
    document = cast(JsonValue, checked.model_dump(mode="json"))
    # Keep audit history in order and sort only the named sets of issue IDs.
    paths = {
        (prefix + (name,))
        for prefix in (("final_decision",), ("change", "decision"))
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
                return sorted(values, key=write_stable_json)
            return values
        return item

    return write_stable_json(normalize(document))


def decision_hash(value: DecisionRecord) -> StateHashRef:
    return StateHashRef(
        value=hash_bytes(decision_record_json_bytes(value)),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
    )


def bind_incident_decision_state(state: IncidentDecisionState) -> IncidentDecisionBinding:
    state = IncidentDecisionState.model_validate(state)
    return IncidentDecisionBinding(
        schema_id=DECISION_STATE_KIND,
        run_id=state.run_id,
        incident_id=state.incident_id,
        state_version=state.state_version,
        state_hash=decision_hash(state),
    )
