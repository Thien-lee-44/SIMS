"""Operation-scoped synchronous context ownership backed by actual receipt reads."""

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.state.binding import StateBinding


class SelectedObservationOwner:
    """Installed command dependency; neither candidate bytes nor archives install a view.

    Selection reloads production receipts through the independent store and source
    checks. The view remains bound to n; selecting it never grants n+1 freshness.
    """

    def __init__(self, store: SourceObservationStore) -> None:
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
        return self._view.evaluation_owner.load_context(reference)
