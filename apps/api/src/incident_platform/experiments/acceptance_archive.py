"""Explicit async archive profile requiring fresh installed acceptance authority."""

import asyncio
import tempfile
from pathlib import Path

from incident_platform.experiments.acceptance_revalidation import revalidate_observed_acceptance
from incident_platform.experiments.durable_archive import _archive_receipt_ids, _resolve_receipts
from incident_platform.experiments.export import MANIFEST_PATH, ExportIntegrityError, _export_files
from incident_platform.experiments.full_acceptance import FullAcceptanceBinding
from incident_platform.experiments.paired_archive import (
    VerifiedV3Export,
    _publish,
    _source_records,
    _verify_with_receipts,
    _write_v3_export,
)
from incident_platform.experiments.paired_checkpoint import CommittedCheckpoint
from incident_platform.experiments.paired_plan import (
    ExportManifestV2,
    FrozenExecutionPlan,
    ReservedAttempt,
)
from incident_platform.experiments.paired_runner import AttemptResultV3
from incident_platform.experiments.records import load_trace_record_json
from incident_platform.experiments.source_archive import SourceArchiveDependencies
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.scenario.catalog import ValidatedCatalog


async def verify_acceptance_export(
    directory: Path, *, acceptance: FullAcceptanceBinding,
    expected_plan: FrozenExecutionPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    store: PostgresStore | None = None,
) -> VerifiedV3Export:
    return await _verify_acceptance_export(
        directory, acceptance=acceptance, expected_plan=expected_plan,
        source_dependencies=source_dependencies, store=store,
    )


async def _verify_acceptance_export(
    directory: Path, *, acceptance: FullAcceptanceBinding,
    expected_plan: FrozenExecutionPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    store: PostgresStore | None = None,
    _checked_runs: set[tuple[tuple[str, bytes], ...]] | None = None,
    _receipts: dict[str, StateCommitReceipt] | None = None,
) -> VerifiedV3Export:
    """Recompute current checks, preserving all original results and runtime usage.

    The private memo is operation-local and only skips byte-identical cumulative
    attempts. Public callers must not reuse it across fresh verification operations.
    """
    receipts = _receipts
    if receipts is None and store is not None:
        receipts = await _resolve_receipts(store, _archive_receipt_ids(directory))
    verified = _verify_with_receipts(
        directory, expected_plan=expected_plan, source_dependencies=source_dependencies,
        _receipts=receipts, _acceptance=acceptance,
    )
    configs = {c.config_id: c for c in verified.configs}
    for attempt in verified.attempts:
        config = configs[attempt.record.config_id]
        binding = acceptance.snapshot(config)
        own = f"runs/{attempt.record.run_id}/"
        key = tuple(sorted((p, raw) for p, raw in verified.content.items()
                           if p.startswith(own) or p == f"configs/{config.config_id}.json"
                           or p == f"sources/{config.config_id}.json"))
        if _checked_runs is not None and key in _checked_runs:
            continue
        observed = attempt.acceptance
        if observed is None:
            raise ExportIntegrityError("pinned archive lacks acceptance observation")
        request = attempt.artifacts.reasoning_input
        if request is not None:
            execution = load_trace_record_json(verified.content[own + "execution.json"])
            records = _source_records(attempt.record, execution, config, attempt.planned_scenario)
            await revalidate_observed_acceptance(
                observed, binding=binding, request=request, records=records,
                state=None if attempt.state_history is None else attempt.state_history.current_state,
                candidate=attempt.artifacts.raw_output,
            )
        if _checked_runs is not None:
            _checked_runs.add(key)
    return verified


async def write_acceptance_export(
    directory: Path, *, acceptance: FullAcceptanceBinding,
    plan: FrozenExecutionPlan, catalog: ValidatedCatalog,
    attempts: tuple[AttemptResultV3, ...], export_id: str, created_at: str,
    checkpoint_sequence: int = 0, parent_manifest_sha256: str | None = None,
    in_flight: ReservedAttempt | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    store: PostgresStore | None = None,
) -> ExportManifestV2:
    # Materialize detached exact bytes before any assessor callback. Only freshly
    # verified staging bytes may reach the final immutable directory.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".acceptance-", dir=directory.parent) as temp:
        staged = Path(temp) / "bundle"
        receipts = None
        if store is not None:
            from incident_platform.experiments.durable_archive import _claims
            ids = {value for attempt in attempts for value in _claims(attempt.action_trace)}
            receipts = await _resolve_receipts(store, ids)
        manifest = _write_v3_export(
            staged, plan=plan, catalog=catalog, attempts=attempts, export_id=export_id,
            created_at=created_at, checkpoint_sequence=checkpoint_sequence,
            parent_manifest_sha256=parent_manifest_sha256, in_flight=in_flight,
            source_dependencies=source_dependencies, _receipts=receipts, _acceptance=acceptance,
        )
        files = {path: (staged / path).read_bytes() for path in _export_files(staged)}

        def same_bytes(path: Path) -> None:
            if _export_files(path) != set(files) or any(
                (path / key).read_bytes() != value for key, value in files.items()
            ):
                raise ExportIntegrityError("acceptance publication bytes changed")

        try:
            verified = await verify_acceptance_export(
                staged, acceptance=acceptance, expected_plan=plan,
                source_dependencies=source_dependencies, store=store,
            )
            if verified.manifest != manifest or verified.content != {
                path: raw for path, raw in files.items() if path != MANIFEST_PATH
            }:
                raise ExportIntegrityError("acceptance staging changed during fresh verification")
        except (Exception, asyncio.CancelledError) as original:
            # Keep the actual original observations for investigation, without any
            # checkpoint receipt or permission to resume from this quarantine.
            retained = directory.with_name(directory.name + ".unaccepted")
            try:
                _publish(retained, files, same_bytes)
            except (Exception, asyncio.CancelledError) as retention_error:  # noqa: BLE001 - preserve original acceptance failure
                original.add_note("unaccepted observation retention failed: " + type(retention_error).__name__)
            raise
        _publish(directory, files, same_bytes)
        return manifest


class AcceptanceFileCheckpointStore:
    """Fresh acceptance per locked checkpoint operation, never a persisted verdict cache."""

    def __init__(
        self, authority_directory: Path, *, acceptance: FullAcceptanceBinding,
        source_dependencies: SourceArchiveDependencies | None = None,
        store: PostgresStore | None = None,
    ) -> None:
        from incident_platform.experiments.paired_checkpoint import FileCheckpointStore
        self.acceptance, self.store = acceptance, store
        self._files = FileCheckpointStore(authority_directory, source_dependencies=source_dependencies)

    async def _verified_directories(
        self, plan: FrozenExecutionPlan, extra: Path | None = None,
    ) -> dict[Path, tuple[VerifiedV3Export, bytes]]:
        directories = {Path(row.directory) for row in self._files._rows()}
        if extra is not None:
            directories.add(extra.absolute())
        memo: set[tuple[tuple[str, bytes], ...]] = set()
        receipt_ids: set[str] = set()
        for directory in directories:
            if not directory.is_absolute():
                raise ExportIntegrityError("checkpoint path must be absolute")
            self._files._separate(directory)
            receipt_ids.update(_archive_receipt_ids(directory))
        receipts = None if self.store is None else await _resolve_receipts(self.store, receipt_ids)
        results = {}
        for directory in sorted(directories):
            if not directory.is_absolute():
                raise ExportIntegrityError("checkpoint path must be absolute")
            self._files._separate(directory)
            manifest = (directory / MANIFEST_PATH).read_bytes()
            verified = await _verify_acceptance_export(
                directory, acceptance=self.acceptance, expected_plan=plan,
                source_dependencies=self._files._source_dependencies, store=self.store,
                _checked_runs=memo, _receipts=receipts,
            )
            results[directory] = (verified, manifest)
        return results

    @staticmethod
    def _retained(
        directory: Path, snapshots: dict[Path, tuple[VerifiedV3Export, bytes]],
    ) -> VerifiedV3Export:
        verified, manifest = snapshots[directory]
        files = {**verified.content, MANIFEST_PATH: manifest}
        if _export_files(directory) != set(files) or any(
            (directory / path).read_bytes() != raw for path, raw in files.items()
        ):
            raise ExportIntegrityError("checkpoint changed during fresh acceptance verification")
        return verified

    async def latest(self, plan: FrozenExecutionPlan) -> "CommittedCheckpoint | None":
        from incident_platform.experiments.paired_plan import snapshot_plan
        checked = snapshot_plan(plan)
        with self._files._exclusive():
            snapshots = await self._verified_directories(checked)
            return self._files._read_history(
                checked, verify=lambda path: self._retained(path, snapshots),
            )

    async def commit(
        self, directory: Path, *, plan: FrozenExecutionPlan,
        parent: "CommittedCheckpoint | None",
    ) -> "CommittedCheckpoint":
        from incident_platform.experiments.paired_plan import snapshot_plan
        checked = snapshot_plan(plan)
        with self._files._exclusive():
            snapshots = await self._verified_directories(checked, directory)
            return self._files._commit_locked(
                directory, checked, parent, verify=lambda path: self._retained(path, snapshots),
            )
