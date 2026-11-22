"""Async application composition; archive receipt labels never install an owner."""

from pathlib import Path

from incident_platform.experiments.export import ExportIntegrityError, _export_files
from incident_platform.experiments.paired_archive import (
    VerifiedV3Export,
    _verify_with_receipts,
    _write_v3_export,
)
from incident_platform.experiments.paired_checkpoint import (
    CheckpointConflictError,
    CommittedCheckpoint,
    FileCheckpointStore,
)
from incident_platform.experiments.paired_plan import (
    ExportManifestV2,
    FrozenExecutionPlan,
    ReservedAttempt,
    snapshot_plan,
)
from incident_platform.experiments.paired_runner import AttemptResultV3
from incident_platform.experiments.source_archive import SourceArchiveDependencies
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.tracing.loader import load_trace_record_v3_json
from incident_platform.tracing.model import FinishedEvent, ReceiptClaim, StateResult, TraceRecordV3


def _claims(trace: TraceRecordV3) -> set[str]:
    return {
        event.details.result.commitment.receipt_id
        for event in trace.events
        if isinstance(event, FinishedEvent)
        and isinstance(event.details.result, StateResult)
        and isinstance(event.details.result.commitment, ReceiptClaim)
    }


async def _resolve_receipts(
    store: PostgresStore, ids: set[str],
) -> dict[str, StateCommitReceipt]:
    # Only this installed owner supplies observations. The subsequent synchronous
    # checker independently compares their full binding/delta to archive replay.
    observations: dict[str, StateCommitReceipt] = {}
    for receipt_id in sorted(ids):
        receipt = await store.receipt(receipt_id)
        if receipt is None or receipt.receipt_id != receipt_id:
            raise ExportIntegrityError("State receipt is unavailable from the installed owner")
        observations[receipt_id] = receipt
    return observations


def _archive_receipt_ids(directory: Path) -> set[str]:
    ids: set[str] = set()
    for path in sorted(_export_files(directory)):
        if path.startswith("runs/") and path.endswith("/trace.json"):
            ids.update(_claims(load_trace_record_v3_json((directory / path).read_bytes())))
    return ids


async def verify_durable_v3_export(
    directory: Path, *, store: PostgresStore,
    expected_plan: FrozenExecutionPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
) -> VerifiedV3Export:
    """Read-only verification against installed owners, never execution permission."""
    receipts = await _resolve_receipts(store, _archive_receipt_ids(directory))
    return _verify_with_receipts(
        directory, expected_plan=expected_plan, source_dependencies=source_dependencies,
        _receipts=receipts,
    )


async def write_durable_v3_export(
    directory: Path, *, store: PostgresStore, plan: FrozenExecutionPlan,
    catalog: ValidatedCatalog, attempts: tuple[AttemptResultV3, ...],
    export_id: str, created_at: str, checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None, in_flight: ReservedAttempt | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
) -> ExportManifestV2:
    ids: set[str] = set()
    for attempt in attempts:
        ids.update(_claims(attempt.action_trace))
    receipts = await _resolve_receipts(store, ids)
    return _write_v3_export(
        directory, plan=plan, catalog=catalog, attempts=attempts, export_id=export_id,
        created_at=created_at, checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256, in_flight=in_flight,
        source_dependencies=source_dependencies, _receipts=receipts,
    )


class DurableFileCheckpointStore:
    """Async companion sharing the existing application checkpoint authority/checks.

    Receipt observations exist only during one locked operation. No serialized
    cache, imported bundle, or prior verification can replace a fresh owner read.
    """

    def __init__(
        self, authority_directory: Path, *, store: PostgresStore,
        source_dependencies: SourceArchiveDependencies | None = None,
    ) -> None:
        self.store = store
        self._files = FileCheckpointStore(
            authority_directory, source_dependencies=source_dependencies,
        )

    def _history_receipt_ids(self) -> set[str]:
        ids: set[str] = set()
        for row in self._files._rows():
            directory = Path(row.directory)
            if not directory.is_absolute():
                raise CheckpointConflictError("checkpoint path must be application-selected absolute storage")
            self._files._separate(directory)
            ids.update(_archive_receipt_ids(directory))
        return ids

    async def latest(self, plan: FrozenExecutionPlan) -> CommittedCheckpoint | None:
        checked = snapshot_plan(plan)
        with self._files._exclusive():
            receipts = await _resolve_receipts(self.store, self._history_receipt_ids())
            return self._files._read_history(checked, receipts)

    async def commit(
        self, directory: Path, *, plan: FrozenExecutionPlan,
        parent: CommittedCheckpoint | None,
    ) -> CommittedCheckpoint:
        checked = snapshot_plan(plan)
        with self._files._exclusive():
            self._files._separate(directory.absolute())
            # Cumulative bundles repeat immutable claims. Resolve their union once
            # per locked operation; every bundle still undergoes full reconciliation.
            ids = self._history_receipt_ids() | _archive_receipt_ids(directory)
            receipts = await _resolve_receipts(self.store, ids)
            return self._files._commit_locked(directory, checked, parent, receipts)
