"""Observed compound continuation of one State-based source tool invocation."""

from typing import Literal, Self

from pydantic import model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.experiments.source_tool_model import SourceToolObservation
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.state.binding import StateBinding


class SourceToolPhase(FullRecord):
    phase: Literal["source_count_commit", "current_basis_refresh"]
    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt
    status: Literal["succeeded", "error", "cancelled"]


class SourceToolUpdate(FullRecord):
    schema_id: Literal["source_tool_update"]
    schema_version: Literal["1.0.0"]
    action_id: StableId
    original_receipt_id: StableId
    before: StateBinding
    command_receipt_id: StableId
    after: StateBinding | None
    refresh_receipt_id: StableId | None
    refresh: SourceToolObservation | None
    phases: tuple[SourceToolPhase, ...]
    status: Literal["completed", "failed"]

    @model_validator(mode="after")
    def _phases(self) -> Self:
        names = tuple(p.phase for p in self.phases)
        if names not in (("source_count_commit",), ("source_count_commit", "current_basis_refresh")):
            raise ValueError("compound source phases must be the original ordered prefix")
        if len(self.phases) == 2 and (self.phases[0].status != "succeeded" or self.after is None):
            raise ValueError("refresh requires an actually confirmed successful original command")
        if self.after is not None and self.phases[0].status != "succeeded":
            raise ValueError("confirmed command basis requires a successful command phase")
        if self.after is not None and (
            (self.before.run_id, self.before.incident_id) != (self.after.run_id, self.after.incident_id)
            or self.after.state_version != self.before.state_version + 1
        ):
            raise ValueError("compound source command must retain its exact adjacent State transition")
        if self.refresh is not None:
            artifact = self.refresh.artifact
            if not isinstance(artifact, SopEvaluation | DtContext):
                raise ValueError("raw evidence has no State refresh phase")
            basis = artifact.input.state if isinstance(artifact, SopEvaluation) else artifact.query.state
            if self.after != basis or self.refresh_receipt_id is None:
                raise ValueError("refresh must be distinct owned production at the committed new basis")
        if self.refresh_receipt_id == self.original_receipt_id:
            raise ValueError("new-basis production cannot relabel the original receipt")
        if self.status == "completed" and (
            len(self.phases) != 2 or any(p.status != "succeeded" for p in self.phases)
            or self.after is None or self.refresh is None
        ):
            raise ValueError("completed compound tool requires both actual successful phases")
        if self.status == "failed" and self.phases[-1].status == "succeeded":
            raise ValueError("failed compound tool must retain the failed phase")
        return self
