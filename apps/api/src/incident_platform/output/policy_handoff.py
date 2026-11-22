"""Exact system-policy stops, never model outputs or semantic acceptance."""

from typing import Literal, Self

import rfc8785
from pydantic import StrictStr, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.common_model import CommonBasis
from incident_platform.state.binding import StateHashRef
from incident_platform.state.terminal import TerminalRecord, UniqueIds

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


class PolicyHandoffProfile(TerminalRecord):
    schema_id: Literal["system_handoff_profile"]
    schema_version: Literal["1.0.0"]
    capability: Literal["owned-policy-stop-no-assessment-r1"]
    policy_id: StableId
    policy_version: StableId
    operator_decision_requested: NonBlankText


class StopExecutionReference(TerminalRecord):
    owner_id: StableId
    execution_id: StableId
    event_sequence: NonNegativeInt
    event_hash: StateHashRef


class PolicyHandoffObservation(TerminalRecord):
    """An inspected document is not ownership, permission, or semantic approval.

    Raw input uses its genuine ingestion-owned scope and never constructs State.
    Only the explicit adaptive State owner is implemented in this slice.
    """

    schema_id: Literal["system_policy_handoff"]
    schema_version: Literal["1.0.0"]
    observation_id: StableId
    basis: CommonBasis
    execution: StopExecutionReference
    profile: PolicyHandoffProfile
    trigger: StopReason
    producer_profile_json: StrictStr
    derivation_inputs_json: StrictStr
    source_receipt_ids: UniqueIds
    unresolved_conflict_ids: UniqueIds
    mandatory_missing_information_ids: UniqueIds
    provider_calls: NonNegativeInt
    handler_calls: NonNegativeInt
    candidate_status: Literal["not_assessed_by_this_command"]
    semantic_assessment_status: Literal["not_performed"]
    accepted_content: None
    predecessor_status: Literal["retained_in_original_execution"]

    @model_validator(mode="after")
    def _canonical_material(self) -> Self:
        for raw in (self.producer_profile_json, self.derivation_inputs_json):
            value = strict_json_loads(raw)
            if not isinstance(value, dict) or rfc8785.dumps(value).decode() != raw:
                raise ValueError("policy observation requires exact canonical input objects")
        if self.basis.kind == "raw_evidence" and (
            self.source_receipt_ids
            or self.unresolved_conflict_ids
            or self.mandatory_missing_information_ids
        ):
            raise ValueError("raw policy observations cannot import State ledger or C/M identities")
        return self
