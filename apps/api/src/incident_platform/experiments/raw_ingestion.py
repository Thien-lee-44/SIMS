"""Complete ordered raw selection owned by actual per-attempt canonical ingestion."""

import rfc8785

from incident_platform.contracts.raw_evidence import OwnedEvidenceSelection, RawSelectionKey
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.evidence.loader import dump_evidence
from incident_platform.ingestion.service import InMemoryEvidenceCanonicalStore


class IngestedRawEvidence:
    """Process-local source ownership, never a durable store or hidden State."""

    def __init__(self, store: InMemoryEvidenceCanonicalStore, key: RawSelectionKey) -> None:
        self._store = store
        self._key = RawSelectionKey.model_validate(source_snapshot(key))

    def resolve_selection(self, key: RawSelectionKey) -> OwnedEvidenceSelection | None:
        selected = RawSelectionKey.model_validate(source_snapshot(key))
        if selected != self._key:
            return None
        return OwnedEvidenceSelection(
            RawSelectionKey.model_validate(source_snapshot(self._key)),
            tuple(rfc8785.dumps(dump_evidence(accepted.record))
                  for accepted in self._store.accepted if accepted.delivery.run_id == self._key.run_id),
        )
