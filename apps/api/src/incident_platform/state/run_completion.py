"""Read and apply final decisions backed by a saved assessment."""

from typing import Final, Literal, Self

from pydantic import model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.full_model import FullRecord
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.final_state import UniqueIds
from incident_platform.state.finish_incident import matches_open_items
from incident_platform.state.model import IncidentState

RUN_COMPLETION_RULE: Final = "finish_run_from_checked_output"
type RunCompletionAssessmentKind = Literal["run_completion_assessment"]
RUN_COMPLETION_ASSESSMENT: RunCompletionAssessmentKind = "run_completion_assessment"
type RunCompletionStateKind = Literal["run_completion_state"]
RUN_COMPLETION_STATE_KIND: RunCompletionStateKind = "run_completion_state"
type RunCompletionChangeKind = Literal["run_completion_change"]
RUN_COMPLETION_CHANGE_KIND: RunCompletionChangeKind = "run_completion_change"


class RunCompletionAssessmentRef(FullRecord):
    schema_id: RunCompletionAssessmentKind
    assessment_id: StableId
    artifact_hash: StateHashRef


class RunCompletionDecision(FullRecord):
    decision_id: StableId
    basis: StateBinding
    outcome: Literal["accepted_recommendation", "human_handoff"]
    reason: NonBlankText
    assessment: RunCompletionAssessmentRef
    unresolved_conflict_ids: UniqueIds
    mandatory_missing_information_ids: UniqueIds
    unverified_claim_ids: UniqueIds

    @model_validator(mode="after")
    def _check_open_items(self) -> Self:
        if self.outcome == ACCEPTED_RECOMMENDATION and (
            self.unverified_claim_ids or self.unresolved_conflict_ids or self.mandatory_missing_information_ids
        ):
            raise ValueError("accepted recommendation cannot discard unresolved or unverified items")
        return self


class RunCompletionStateRef(FullRecord):
    schema_id: RunCompletionStateKind
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class RunCompletionState(FullRecord):
    schema_id: RunCompletionStateKind
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    active_basis: StateBinding
    final_decision: RunCompletionDecision

    @model_validator(mode="after")
    def _check_state_link(self) -> Self:
        if (self.run_id, self.incident_id, self.state_version) != (
            self.active_basis.run_id, self.active_basis.incident_id, self.active_basis.state_version + 1
        ) or self.final_decision.basis != self.active_basis:
            raise ValueError("the completed state must follow the linked incident state")
        return self


class RunCompletionChange(FullRecord):
    schema_id: RunCompletionChangeKind
    delta_id: StableId
    run_id: StableId
    incident_id: StableId
    from_state_version: StateVersion
    to_state_version: StateVersion
    before: StateBinding
    actor: DeltaActor
    cause: NonBlankText
    created_at: UtcTimestamp
    change_rule: Literal["finish_run_from_checked_output"]
    operation: Literal["finalize_incident"]
    decision: RunCompletionDecision

    @model_validator(mode="after")
    def _check_state_change(self) -> Self:
        if self.to_state_version != self.from_state_version + 1 or (
            self.run_id, self.incident_id, self.from_state_version
        ) != (self.before.run_id, self.before.incident_id, self.before.state_version):
            raise ValueError("the completion must advance the incident state by one step")
        if self.decision.basis != self.before or self.actor.kind != "service":
            raise ValueError("the completion requires the linked state and a service actor")
        return self


def run_completion_json_bytes(value: RunCompletionState | RunCompletionChange) -> bytes:
    checked = type(value).model_validate(value)
    document = checked.model_dump(mode="json")
    decision = document["final_decision"] if isinstance(checked, RunCompletionState) else document["decision"]
    for name in ("unresolved_conflict_ids", "mandatory_missing_information_ids", "unverified_claim_ids"):
        decision[name] = sorted(decision[name], key=write_stable_json)
    return write_stable_json(document)


def bind_run_completion_state(state: RunCompletionState) -> RunCompletionStateRef:
    checked = RunCompletionState.model_validate(state)
    return RunCompletionStateRef(schema_id=RUN_COMPLETION_STATE_KIND,
        run_id=checked.run_id, incident_id=checked.incident_id, state_version=checked.state_version,
        state_hash=StateHashRef(value=hash_bytes(run_completion_json_bytes(checked)),
                               hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785))


def apply_run_completion(state: IncidentState, delta: RunCompletionChange) -> RunCompletionState:
    checked = RunCompletionChange.model_validate(delta)
    if checked.before != bind_incident_state(state):
        raise ValueError("the completion refers to a different incident state")
    if not matches_open_items(
        state,
        checked.decision.unresolved_conflict_ids,
        checked.decision.mandatory_missing_information_ids,
    ):
        raise ValueError("the completion must keep the open items in the current incident state")
    return RunCompletionState(schema_id=RUN_COMPLETION_STATE_KIND,
        run_id=state.run_id, incident_id=state.incident_id, state_version=checked.to_state_version,
        active_basis=checked.before, final_decision=checked.decision)


def load_run_completion_state(raw: str | bytes) -> RunCompletionState:
    document = strict_json_loads(raw)
    return RunCompletionState.model_validate(document)


def load_run_completion_change(raw: str | bytes) -> RunCompletionChange:
    document = strict_json_loads(raw)
    return RunCompletionChange.model_validate(document)
