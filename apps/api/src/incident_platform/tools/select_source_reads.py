"""Provide checked source data for one tool call."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.state.binding import StateBinding

if TYPE_CHECKING:
    from incident_platform.persistence.observation_view import VerifiedObservationView


class CurrentSourceReader(Protocol):
    async def load_verified_view(
        self, receipt_ids: tuple[str, ...], basis: StateBinding, *, position: Literal["current"]
    ) -> VerifiedObservationView: ...


class SelectedSourceReads:
    """Read and check the saved source records for one state revision."""

    def __init__(self, store: CurrentSourceReader) -> None:
        self._store = store
        self._view: VerifiedObservationView | None = None

    async def select(
        self, receipt_ids: tuple[str, ...], basis: StateBinding
    ) -> VerifiedObservationView:
        self._view = None
        view = await self._store.load_verified_view(receipt_ids, basis, position="current")
        self._view = view
        return view

    def clear(self) -> None:
        self._view = None

    def load_context(self, reference: DtContextArtifactRef) -> bytes | None:
        if self._view is None:
            return None
        return self._view.evaluation_reader.load_context(reference)
