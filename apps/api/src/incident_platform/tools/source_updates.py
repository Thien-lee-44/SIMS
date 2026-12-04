"""Observed compound continuation of one State-based source tool invocation."""

from typing import Final, Literal, Self

from pydantic import model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.state.binding import StateBinding
from incident_platform.tools.source_contracts import SourceToolObservation

SOURCE_READ_SUCCEEDED: Final = "succeeded"


SOURCE_READ_CANCELLED: Final = "cancelled"


class SourceToolPhase(FullRecord):
    phase: Literal["source_count_commit", "current_basis_refresh"]
    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt
    status: Literal["succeeded", "error", "cancelled"]


SOURCE_UPDATE_COMPLETED: Final = "completed"
SOURCE_UPDATE_FAILED: Final = "failed"


class SourceToolUpdate(FullRecord):
    schema_id: Literal["source_tool_update"]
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
        if len(self.phases) == 2 and (self.phases[0].status != SOURCE_READ_SUCCEEDED or self.after is None):
            raise ValueError("refresh requires an actually confirmed successful original command")
        if self.after is not None and self.phases[0].status != SOURCE_READ_SUCCEEDED:
            raise ValueError("confirmed command basis requires a successful command phase")
        if self.after is not None and (
            (self.before.run_id, self.before.incident_id) != (self.after.run_id, self.after.incident_id)
            or self.after.state_version != self.before.state_version + 1
        ):
            raise ValueError("The source command needs the change between these two incident states.")
        if self.refresh is not None:
            artifact = self.refresh.artifact
            if not isinstance(artifact, SopEvaluation | DtContext):
                raise ValueError("raw evidence has no State refresh phase")
            basis = artifact.input.state if isinstance(artifact, SopEvaluation) else artifact.query.state
            if self.after != basis or self.refresh_receipt_id is None:
                raise ValueError("The new source read must use the saved state and a new record ID.")
        if self.refresh_receipt_id == self.original_receipt_id:
            raise ValueError("new-basis production cannot relabel the original receipt")
        if self.status == SOURCE_UPDATE_COMPLETED and (
            len(self.phases) != 2 or any(p.status != SOURCE_READ_SUCCEEDED for p in self.phases)
            or self.after is None or self.refresh is None
        ):
            raise ValueError("completed compound tool requires both actual successful phases")
        if self.status == SOURCE_UPDATE_FAILED and self.phases[-1].status == SOURCE_READ_SUCCEEDED:
            raise ValueError("Record which step of the tool call failed.")
        return self
