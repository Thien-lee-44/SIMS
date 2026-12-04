"""Record when the application stops a run and asks a person to take over."""

from typing import Literal, Self

from pydantic import StrictStr, model_validator

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.reference_output import RAW_EVIDENCE_SCOPE_BASIS, CommonBasis
from incident_platform.state.binding import StateHashRef
from incident_platform.state.final_state import DecisionRecord, UniqueIds

StopReason = Literal[
    "human_authority",
    "sources_exhausted",
    "retrieval_limit",
    "replan_limit",
    "agent_call_limit",
    "step_limit",
    "unknown",
    "blocked",
]


class PolicyHandoffProfile(DecisionRecord):
    schema_id: Literal["system_handoff_profile"]
    policy_id: StableId
    policy_version: StableId
    operator_decision_requested: NonBlankText


class StopExecutionReference(DecisionRecord):
    service_id: StableId
    execution_id: StableId
    event_sequence: NonNegativeInt
    event_hash: StateHashRef


class PolicyHandoffObservation(DecisionRecord):
    """Keep the original inputs and reason when the system asks a person to take over."""

    schema_id: Literal["system_policy_handoff"]
    observation_id: StableId
    basis: CommonBasis
    execution: StopExecutionReference
    profile: PolicyHandoffProfile
    trigger: StopReason
    producer_profile_json: StrictStr
    routing_facts_json: StrictStr
    source_receipt_ids: UniqueIds
    unresolved_conflict_ids: UniqueIds
    mandatory_missing_information_ids: UniqueIds
    provider_calls: NonNegativeInt
    handler_calls: NonNegativeInt
    candidate_status: Literal["not_assessed_by_this_command"]
    semantic_assessment_status: Literal["not_performed"]
    accepted_content: None
    predecessor_status: Literal["saved_in_original_run"]

    @model_validator(mode="after")
    def _check_material_bytes(self) -> Self:
        for raw in (self.producer_profile_json, self.routing_facts_json):
            value = strict_json_loads(raw)
            if not isinstance(value, dict) or write_stable_json(value).decode() != raw:
                raise ValueError("The handoff input must match the stable JSON bytes of its fields.")
        if self.basis.kind == RAW_EVIDENCE_SCOPE_BASIS and (
            self.source_receipt_ids
            or self.unresolved_conflict_ids
            or self.mandatory_missing_information_ids
        ):
            raise ValueError("A handoff based only on evidence cannot include incident state references.")
        return self
