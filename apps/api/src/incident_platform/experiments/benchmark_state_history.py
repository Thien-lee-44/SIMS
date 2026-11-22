"""Exact native active-State artifacts for structural inspection, never write authority."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.store import PostgresStore
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.reconstruction import StateReconstructionService
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.snapshot import load_state_snapshot_json


class ActiveBenchmarkHistory(FullRecord):
    snapshot_json: str
    deltas: Annotated[tuple[StateDelta, ...], Field(max_length=10000)]
    target: StateBinding

    @model_validator(mode="after")
    def _replay(self) -> Self:
        snapshot = load_state_snapshot_json(self.snapshot_json)
        state = replay_state_deltas(snapshot.state, self.deltas, expected_state_hash=self.target.state_hash.value).state
        if bind_incident_state(state) != self.target:
            raise ValueError("native active history does not reconstruct its exact original target")
        return self


async def capture_active_history(store: PostgresStore, snapshot_id: str, target: StateBinding) -> ActiveBenchmarkHistory:
    # The independently installed reader receives a detached selector; neither
    # it nor its returned view may rewrite the caller's protected expected basis.
    expected = StateBinding.model_validate(source_snapshot(target))
    view = await store.load_history(snapshot_id, StateBinding.model_validate(source_snapshot(expected)))
    if view.snapshot_id != snapshot_id or view.target != expected or len(view.records) != 1:
        raise ValueError("actual owner did not retain the requested original history")
    StateReconstructionService(view).reconstruct(snapshot_id, expected)
    snapshot = load_state_snapshot_json(view.records[0].snapshot_json)
    if snapshot.snapshot_id != snapshot_id:
        raise ValueError("actual initial snapshot identity differs")
    return ActiveBenchmarkHistory(snapshot_json=view.records[0].snapshot_json.decode(), deltas=tuple(delta for delta in view.deltas if delta.from_state_version >= snapshot.state.state_version), target=expected)


def uncertain_state_outcome(error: BaseException) -> bool:
    """Safe owner signals, never message-text guesses or a readable-prefix inference."""
    return (isinstance(error, PersistenceError) and error.code in {
        "COMMIT_OUTCOME_UNKNOWN", "STORAGE_CLEANUP_FAILED", "TOOL_SESSION_UNRESOLVED"
    }) or "COMMIT_OUTCOME_UNKNOWN" in getattr(error, "__notes__", ())
