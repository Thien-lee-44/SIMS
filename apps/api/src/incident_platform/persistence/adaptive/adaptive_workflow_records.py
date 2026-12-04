"""Describe and check records for an adaptive run."""

import json
from dataclasses import dataclass
from typing import Final, Literal, Self

from pydantic import model_validator

from incident_platform.agents.route_choices import ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.acceptance import ACCEPTANCE_CANCELLED, ACCEPTANCE_FAILED
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy_handoff import PolicyHandoffProfile
from incident_platform.persistence.adaptive.adaptive_run_records import (
    EPISODE_CANCELLED,
    AdaptiveAdmissionProfile,
    AdaptiveHistory,
    RouteAdmitted,
)
from incident_platform.persistence.decisions.final_decision_records import DecisionCommandOutcome
from incident_platform.persistence.decisions.policy_handoff_records import PolicyHandoffOutcome
from incident_platform.persistence.roles.role_execution_records import digest, role_record_id
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.final_state import DecisionRecord

ADAPTIVE_FINISH_REQUEST_KIND: Final = "adaptive_finish_request"


class AdaptiveFinishRequest(DecisionRecord):
    schema_id: Literal["adaptive_finish_request"]
    service_id: StableId
    execution_id: StableId
    completion_sequence: NonNegativeInt
    completion_hash: StateHashRef


class WorkflowSourceBinding(FullRecord):
    sop_resolver_id: StableId
    sop_source_rules: StableId
    digital_twin_access: Literal["installed", "absent"]


class AdaptiveRunSettings(FullRecord):
    schema_id: Literal[RoleRecordKind.WORKFLOW_SETTINGS]
    adaptive: AdaptiveAdmissionProfile
    sources: WorkflowSourceBinding
    policy_handoff: PolicyHandoffProfile


class AdaptiveRunRecord(FullRecord):
    schema_id: Literal[RoleRecordKind.WORKFLOW_RUN]
    execution_id: StableId
    service_id: StableId
    adaptive_execution_id: StableId
    initial_basis: StateBinding
    trace_id: StableId
    source_receipt_ids: tuple[StableId, ...]
    profile: AdaptiveRunSettings
    profile_hash: StateHashRef

    @model_validator(mode="after")
    def _binding(self) -> Self:
        if self.profile_hash != digest(write_model_json(self.profile)):
            raise ValueError("The checksum does not match the saved workflow settings.")
        if self.adaptive_execution_id != adaptive_identity(self.service_id, self.execution_id):
            raise ValueError("The adaptive run ID does not match the saved workflow.")
        if len(set(self.source_receipt_ids)) != len(self.source_receipt_ids):
            raise ValueError("duplicate original source selection")
        return self


def adaptive_identity(service_id: str, workflow_id: str) -> str:
    return role_record_id("workflow-adaptive", json.dumps([service_id, workflow_id]), 0)


B4_RESULT_POLICY_HANDOFF: Final = "policy_handoff"


B4_RESULT_FAILED: Final = "failed"
B4_RESULT_CANCELLED: Final = "cancelled"
B4_RESULT_FINISHED_AFTER_REVIEW: Final = "finished_after_review"
B4_RESULT_UNFINISHED: Final = "unfinished"


@dataclass(frozen=True)
class AdaptiveRunStatus:
    execution: AdaptiveRunRecord
    history: AdaptiveHistory


@dataclass(frozen=True)
class AdaptiveRunResult:
    run_status: AdaptiveRunStatus
    disposition: Literal["ready", "unfinished", "failed", "cancelled", "finished_after_review", "policy_handoff"]
    assessed: DecisionCommandOutcome | None = None
    policy: PolicyHandoffOutcome | None = None


def fallback_disposition(
    history: AdaptiveHistory,
) -> Literal["ready", "unfinished", "failed", "cancelled"]:
    """Build the result from the saved workflow if no completion command result exists."""
    last = history.events[-1].observation if history.events else None
    if isinstance(last, RouteAdmitted) and last.action in (ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF):
        return B4_RESULT_UNFINISHED
    if history.stopped:
        if (
            history.completion is not None
            and history.completion.completed.acceptance.outcome
            not in (ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED)
        ):
            return B4_RESULT_UNFINISHED
        cancelled = (
            getattr(last, "outcome", None) == EPISODE_CANCELLED
            or history.completion is not None
            and history.completion.completed.acceptance.outcome == ACCEPTANCE_CANCELLED
        )
        return B4_RESULT_CANCELLED if cancelled else B4_RESULT_FAILED
    return "ready"
