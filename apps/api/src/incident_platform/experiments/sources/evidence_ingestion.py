"""Record the accepted raw evidence in delivery order."""


from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.raw_evidence import RawSelectionKey, SelectedEvidence
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.evidence.loader import dump_evidence
from incident_platform.ingestion.service import InMemoryEvidenceStore


class IngestedRawEvidence:
    """Keep the evidence for this run in memory."""

    def __init__(self, store: InMemoryEvidenceStore, key: RawSelectionKey) -> None:
        self._store = store
        self._key = RawSelectionKey.model_validate(copy_source_values(key))

    def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence | None:
        selected = RawSelectionKey.model_validate(copy_source_values(key))
        if selected != self._key:
            return None
        return SelectedEvidence(
            RawSelectionKey.model_validate(copy_source_values(self._key)),
            tuple(write_stable_json(dump_evidence(accepted.record))
                  for accepted in self._store.accepted if accepted.delivery.run_id == self._key.run_id),
        )
