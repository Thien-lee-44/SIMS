"""Check incident state receipts before saving or reading a run archive."""

from pathlib import Path

from incident_platform.experiments.inputs.paired_plan import (
    PairedRunPlan,
    RawAndStateManifest,
    ReservedAttempt,
    copy_run_plan,
)
from incident_platform.experiments.runs.paired_runner import PairedRunAttempt
from incident_platform.experiments.storage.batch_export import ExportIntegrityError, _export_files
from incident_platform.experiments.storage.paired_archive import (
    CheckedRawAndStateExport,
    _save_paired_archive,
    _verify_with_receipts,
)
from incident_platform.experiments.storage.paired_checkpoints import (
    CheckpointConflictError,
    CommittedCheckpoint,
    FileCheckpointStore,
)
from incident_platform.experiments.storage.source_archive import SourceArchiveDependencies
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.tracing.loader import load_raw_and_state_trace_json
from incident_platform.tracing.model import (
    FinishedEvent,
    RawAndStateTrace,
    ReceiptClaim,
    StateResult,
)


def _claims(trace: RawAndStateTrace) -> set[str]:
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
    # Only this installed source reader supplies observations. The subsequent synchronous
    # checker independently compares their full binding/delta to archive replay.
    observations: dict[str, StateCommitReceipt] = {}
    for receipt_id in sorted(ids):
        receipt = await store.receipt(receipt_id)
        if receipt is None or receipt.receipt_id != receipt_id:
            raise ExportIntegrityError("The state change record is missing from the installed store.")
        observations[receipt_id] = receipt
    return observations


def _archive_receipt_ids(directory: Path) -> set[str]:
    ids: set[str] = set()
    for path in sorted(_export_files(directory)):
        if path.startswith("runs/") and path.endswith("/trace.json"):
            ids.update(_claims(load_raw_and_state_trace_json((directory / path).read_bytes())))
    return ids


async def check_saved_state_results(
    directory: Path, *, store: PostgresStore,
    expected_plan: PairedRunPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
) -> CheckedRawAndStateExport:
    """Check saved records against the installed readers."""
    receipts = await _resolve_receipts(store, _archive_receipt_ids(directory))
    return _verify_with_receipts(
        directory, expected_plan=expected_plan, source_dependencies=source_dependencies,
        _receipts=receipts,
    )


async def save_state_results(
    directory: Path, *, store: PostgresStore, plan: PairedRunPlan,
    catalog: ValidatedCatalog, attempts: tuple[PairedRunAttempt, ...],
    export_id: str, created_at: str, checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None, in_flight: ReservedAttempt | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    checkpoint: bool = False,
) -> RawAndStateManifest:
    ids: set[str] = set()
    for attempt in attempts:
        ids.update(_claims(attempt.action_trace))
    receipts = await _resolve_receipts(store, ids)
    return _save_paired_archive(
        directory, plan=plan, catalog=catalog, attempts=attempts, export_id=export_id,
        created_at=created_at, checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256, in_flight=in_flight,
        source_dependencies=source_dependencies, _receipts=receipts, final=not checkpoint,
    )


class DurableFileCheckpointStore:
    """Async companion sharing the existing application checkpoint authority/checks.

    Receipt observations exist only during one locked operation. No serialized
    cache, imported bundle, or prior verification can replace reading the original state again.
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

    async def latest(self, plan: PairedRunPlan) -> CommittedCheckpoint | None:
        checked = copy_run_plan(plan)
        with self._files._exclusive():
            receipts = await _resolve_receipts(self.store, self._history_receipt_ids())
            return self._files._read_history(checked, receipts)

    async def commit(
        self, directory: Path, *, plan: PairedRunPlan,
        parent: CommittedCheckpoint | None,
    ) -> CommittedCheckpoint:
        checked = copy_run_plan(plan)
        with self._files._exclusive():
            self._files._separate(directory.absolute())
            # Cumulative bundles repeat immutable claims. Resolve their union once
            # per locked operation; each bundle still goes through all source and result checks.
            ids = self._history_receipt_ids() | _archive_receipt_ids(directory)
            receipts = await _resolve_receipts(self.store, ids)
            return self._files._commit_locked(directory, checked, parent, receipts)
