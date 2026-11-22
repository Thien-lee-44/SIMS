"""Detached synchronous source ports loaded from real observation receipts only."""

from collections.abc import Callable
from typing import Literal

from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    DtSnapshotRef,
    EvaluationRef,
)
from incident_platform.digital_twin.context_ports import ContextPolicyProvider
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.persistence.associations import DatabaseSopSources, artifact_identity
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.records import source_document
from incident_platform.sop.evaluation_sources import EvidenceSourceRef, SopSourceRef
from incident_platform.sop.source_context import RetainedEvaluationHistory
from incident_platform.state.binding import StateBinding


class _OwnedPorts:
    def __init__(
        self,
        receipts: tuple[SourceObservationReceipt, ...],
        basis: StateBinding,
        state: bytes,
        snapshots: dict[tuple[str, str], bytes],
    ) -> None:
        self._documents = tuple(
            (
                type(r.reference).model_validate(source_document(r.reference)),
                artifact_identity(r.artifact)[0],
            )
            for r in receipts
        )
        self._basis = StateBinding.model_validate(source_document(basis))
        self._state, self._snapshots = bytes(state), dict(snapshots)

    def load(self, reference: EvaluationRef) -> bytes | None:
        expected = EvaluationRef.model_validate(source_document(reference))
        return next((raw for ref, raw in self._documents if ref == expected), None)

    def load_context(self, reference: DtContextArtifactRef) -> bytes | None:
        expected = DtContextArtifactRef.model_validate(source_document(reference))
        return next((raw for ref, raw in self._documents if ref == expected), None)

    def load_state(self, binding: StateBinding) -> bytes | None:
        expected = StateBinding.model_validate(source_document(binding))
        return self._state if expected == self._basis else None

    def load_snapshot(self, reference: DtSnapshotRef) -> bytes | None:
        expected = DtSnapshotRef.model_validate(source_document(reference))
        return self._snapshots.get((expected.dt_snapshot_id, expected.dt_snapshot_version))


class _CombinedSopSources:
    def __init__(self, readers: tuple[DatabaseSopSources, ...]) -> None:
        self._readers = readers
        self.resolver_id, self.resolver_rules_version = (
            readers[0].resolver_id,
            readers[0].resolver_rules_version,
        )

    @staticmethod
    def _same(values: tuple[bytes | None, ...]) -> bytes | None:
        present = tuple(v for v in values if v is not None)
        if len(set(present)) > 1:
            raise PersistenceError(
                "OBSERVATION_SOURCE_MISMATCH", "inconsistent installed source views"
            )
        return present[0] if present else None

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        expected = SopSourceRef.model_validate(source_document(reference))
        return self._same(tuple(r.sop_json(expected) for r in self._readers))

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        expected = EvidenceSourceRef.model_validate(source_document(reference))
        return self._same(tuple(r.evidence_json(expected) for r in self._readers))

    def history_for(self, state: StateBinding) -> RetainedEvaluationHistory:
        return self._readers[0].history_for(state)


class VerifiedObservationView:
    """Store factory result; receipts record provenance, not ongoing freshness.

    A caller must reload for each fresh verification operation and independently
    check current State after awaits. Historical views stay bound to original n.
    """

    def __init__(
        self,
        *,
        receipts: tuple[SourceObservationReceipt, ...],
        basis: StateBinding,
        state: bytes,
        snapshots: dict[tuple[str, str], bytes],
        readers: tuple[DatabaseSopSources, ...],
        position: Literal["current", "historical"],
        policy: ContextPolicyProvider | None,
        clock: Callable[[], str],
        new_context_id: Callable[[], str],
    ) -> None:
        self.receipt_ids = tuple(r.receipt_id for r in receipts)
        self.basis = StateBinding.model_validate(source_document(basis))
        self.position_at_read = position
        self.evaluation_owner = _OwnedPorts(receipts, basis, state, snapshots)
        self.sop_reader = _CombinedSopSources(readers) if readers else None
        self.context_service = None
        if policy is not None:
            self.context_service = ContextService(
                sources=self.evaluation_owner,
                policy=policy,
                clock=clock,
                new_context_id=new_context_id,
                require_current_access=True,
            )
