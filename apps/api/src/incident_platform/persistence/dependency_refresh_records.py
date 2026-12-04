"""Record which sources were read again and how the check ended."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.source_settings import SourceToolProfile


class DependencyRefreshProfile(FullRecord):
    schema_id: Literal["source_dependency_refresh_profile"]
    profile_id: StableId
    sources: SourceToolProfile


class DependencySelection(FullRecord):
    receipt_id: StableId
    resource_id: StableId


class DependencyRefreshPlan(FullRecord):
    schema_id: Literal["source_dependency_refresh_plan"]
    refresh_id: StableId
    service_id: StableId
    parent_reader_id: StableId
    parent_id: StableId
    before: StateBinding
    after: StateBinding
    original_sop_receipt_id: StableId
    sop_resource_id: StableId
    dependencies: tuple[DependencySelection, ...]
    profile: DependencyRefreshProfile

    @model_validator(mode="after")
    def _check_source_selection(self) -> Self:
        if ((self.before.run_id, self.before.incident_id) !=
                (self.after.run_id, self.after.incident_id)
                or self.after.state_version != self.before.state_version + 1):
            raise ValueError("refresh requires an actual adjacent parent State transition")
        if len({d.receipt_id for d in self.dependencies}) != len(self.dependencies):
            raise ValueError("dependency receipt cannot repeat")
        if len({d.resource_id for d in self.dependencies}) != len(self.dependencies):
            raise ValueError("dependency resource cannot be ambiguously selected twice")
        if not {d.resource_id for d in self.dependencies}.issubset(
            {s.resource_id for s in self.profile.sources.digital_twin}
        ) or self.sop_resource_id not in {s.resource_id for s in self.profile.sources.sop}:
            raise ValueError("The refresh uses sources outside the saved list.")
        return self


class RefreshReserved(FullRecord):
    kind: Literal["production_reserved"] = "production_reserved"
    ordinal: NonNegativeInt
    resource_id: StableId
    receipt_id: StableId
    evaluation_id: StableId | None
    query: ContextQuery | None
    evaluation: EvaluationInput | None
    started_at: UtcTimestamp

    @model_validator(mode="after")
    def _kind(self) -> Self:
        if (self.query is None) == (self.evaluation is None):
            raise ValueError("one exact source production selector required")
        if (self.evaluation is None) != (self.evaluation_id is None):
            raise ValueError("SOP production requires its reserved native identity")
        return self


class RefreshObserved(FullRecord):
    kind: Literal["production_observed"] = "production_observed"
    ordinal: NonNegativeInt
    receipt_id: StableId
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt | None
    duration_availability: Literal["measured", "not_observed_on_recovery"]

    @model_validator(mode="after")
    def _measurement(self) -> Self:
        if (self.duration_ms is None) != (self.duration_availability == "not_observed_on_recovery"):
            raise ValueError("unknown production duration cannot be zero-filled")
        return self


class RefreshInterrupted(FullRecord):
    kind: Literal["production_interrupted"] = "production_interrupted"
    ordinal: NonNegativeInt
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt
    failure: Literal["source_error", "cancelled", "commit_outcome_unknown"]


class RefreshCompleted(FullRecord):
    kind: Literal["closure_completed"] = "closure_completed"
    receipt_ids: tuple[StableId, ...]


class DependencyRefreshEvent(FullRecord):
    schema_id: Literal["source_dependency_refresh_event"]
    refresh_id: StableId
    sequence: NonNegativeInt
    previous_hash: StateHashRef
    observation: Annotated[
        RefreshReserved | RefreshObserved | RefreshInterrupted | RefreshCompleted,
        Field(discriminator="kind"),
    ]
