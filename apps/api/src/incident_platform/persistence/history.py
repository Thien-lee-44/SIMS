"""Detached exact-request history view; reconstruction does not perform SQL I/O."""

from collections.abc import Sequence
from dataclasses import dataclass

from incident_platform.state.binding import StateBinding
from incident_platform.state.delta import StateDelta
from incident_platform.state.rebuild import (
    CommittedHistoryUnavailable,
    CommittedSavedState,
)


@dataclass(frozen=True)
class PostgresHistoryView:
    saved_state_id: str
    target: StateBinding
    records: tuple[CommittedSavedState, ...]
    deltas: tuple[StateDelta, ...]

    def saved_state_records(self, saved_state_id: str) -> Sequence[CommittedSavedState]:
        if saved_state_id != self.saved_state_id:
            raise CommittedHistoryUnavailable("history view belongs to another request")
        return self.records

    def checkpoint_deltas(self, binding: StateBinding, delta_id: str) -> Sequence[StateDelta]:
        self._scope(binding)
        return tuple(
            delta
            for delta in self.deltas
            if delta.delta_id == delta_id and delta.to_state_version == binding.state_version
        )

    def suffix_deltas(self, root: StateBinding, target: StateBinding) -> Sequence[StateDelta]:
        self._scope(root)
        if target != self.target:
            raise CommittedHistoryUnavailable("history view belongs to another target")
        return tuple(
            delta
            for delta in self.deltas
            if root.state_version < delta.to_state_version <= target.state_version
        )

    def _scope(self, binding: StateBinding) -> None:
        if (binding.run_id, binding.incident_id) != (self.target.run_id, self.target.incident_id):
            raise CommittedHistoryUnavailable("history view crosses its namespace")
