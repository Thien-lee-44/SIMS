"""Read and check the state history saved for a benchmark."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    STORAGE_CLEANUP_FAILED,
    TOOL_SESSION_UNRESOLVED,
    PersistenceError,
)
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.rebuild import StateRebuilder
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.saved_state import load_saved_state_json


class ActiveBenchmarkHistory(FullRecord):
    saved_state_bytes: bytes
    deltas: Annotated[tuple[StateDelta, ...], Field(max_length=10000)]
    target: StateBinding

    @model_validator(mode="after")
    def _replay(self) -> Self:
        state_at_start = load_saved_state_json(self.saved_state_bytes)
        state = replay_state_deltas(state_at_start.state, self.deltas, expected_state_hash=self.target.state_hash.value).state
        if bind_incident_state(state) != self.target:
            raise ValueError("native active history does not reconstruct its exact original target")
        return self


async def read_active_state_history(store: PostgresStore, saved_state_id: str, target: StateBinding) -> ActiveBenchmarkHistory:
    # The independently installed reader receives a detached selector; neither
    # it nor its returned view may rewrite the caller's protected expected basis.
    expected = StateBinding.model_validate(copy_source_values(target))
    view = await store.load_history(saved_state_id, StateBinding.model_validate(copy_source_values(expected)))
    if view.saved_state_id != saved_state_id or view.target != expected or len(view.records) != 1:
        raise ValueError("The store has no saved history for the requested run.")
    StateRebuilder(view).rebuild(saved_state_id, expected)
    state_at_start = load_saved_state_json(view.records[0].state_bytes)
    if state_at_start.saved_state_id != saved_state_id:
        raise ValueError("actual saved starting state ID differs")
    return ActiveBenchmarkHistory(saved_state_bytes=view.records[0].state_bytes, deltas=tuple(delta for delta in view.deltas if delta.from_state_version >= state_at_start.state.state_version), target=expected)


def uncertain_state_outcome(error: BaseException) -> bool:
    """Use explicit signals from the store to tell whether the result is known."""
    return (isinstance(error, PersistenceError) and error.code in {
        COMMIT_OUTCOME_UNKNOWN, STORAGE_CLEANUP_FAILED, TOOL_SESSION_UNRESOLVED
    }) or COMMIT_OUTCOME_UNKNOWN in getattr(error, "__notes__", ())
