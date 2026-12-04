"""Save and check run records against the installed acceptance rules."""

import tempfile
from pathlib import Path

from incident_platform.experiments.inputs.paired_plan import (
    PairedRunPlan,
    RawAndStateManifest,
    ReservedAttempt,
)
from incident_platform.experiments.runs.paired_runner import PairedRunAttempt
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    ExportIntegrityError,
    _export_files,
)
from incident_platform.experiments.storage.check_saved_acceptance import (
    check_saved_acceptance_again,
)
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
from incident_platform.experiments.storage.paired_archive import (
    PAIRED_RESULT_KIND,
    CheckedRawAndStateExport,
    _save_paired_archive,
    _source_records,
    _verify_with_receipts,
)
from incident_platform.experiments.storage.paired_checkpoints import CommittedCheckpoint
from incident_platform.experiments.storage.publish_files import (
    publish_inspected_files,
    save_checked_final_result,
)
from incident_platform.experiments.storage.run_records import load_trace_record_json
from incident_platform.experiments.storage.source_archive import SourceArchiveDependencies
from incident_platform.experiments.storage.state_archive import (
    _archive_receipt_ids,
    _resolve_receipts,
)
from incident_platform.output.full_acceptance import FullAcceptanceBinding
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.scenario.catalog import ValidatedCatalog


async def verify_acceptance_export(
    directory: Path, *, acceptance: FullAcceptanceBinding,
    expected_plan: PairedRunPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    store: PostgresStore | None = None,
) -> CheckedRawAndStateExport:
    return await _verify_acceptance_export(
        directory, acceptance=acceptance, expected_plan=expected_plan,
        source_dependencies=source_dependencies, store=store,
    )


async def _verify_acceptance_export(
    directory: Path, *, acceptance: FullAcceptanceBinding,
    expected_plan: PairedRunPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    store: PostgresStore | None = None,
    _checked_runs: set[tuple[tuple[str, bytes], ...]] | None = None,
    _receipts: dict[str, StateCommitReceipt] | None = None,
) -> CheckedRawAndStateExport:
    """Run the checks again and keep the original results and usage.

    The check reuses identical bytes only within one operation and skips repeated
    attempts. Keep this cache within one check.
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
        binding = acceptance.check_for_run(config)
        run_prefix = f"runs/{attempt.record.run_id}/"
        key = tuple(sorted((p, raw) for p, raw in verified.content.items()
                           if p.startswith(run_prefix) or p == f"configs/{config.config_id}.json"
                           or p == f"sources/{config.config_id}.json"))
        if _checked_runs is not None and key in _checked_runs:
            continue
        observed = attempt.acceptance
        if observed is None:
            raise ExportIntegrityError("pinned archive lacks acceptance observation")
        request = attempt.artifacts.reasoning_input
        if request is not None:
            execution = load_trace_record_json(verified.content[run_prefix + "execution.json"])
            records = _source_records(attempt.record, execution, config, attempt.planned_scenario)
            await check_saved_acceptance_again(
                observed, binding=binding, request=request, records=records,
                state=None if attempt.state_history is None else attempt.state_history.current_state,
                candidate=attempt.artifacts.raw_output,
            )
        if _checked_runs is not None:
            _checked_runs.add(key)
    return verified


async def save_acceptance_archive(
    directory: Path, *, acceptance: FullAcceptanceBinding,
    plan: PairedRunPlan, catalog: ValidatedCatalog,
    attempts: tuple[PairedRunAttempt, ...], export_id: str, created_at: str,
    checkpoint_sequence: int = 0, parent_manifest_sha256: str | None = None,
    in_flight: ReservedAttempt | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    store: PostgresStore | None = None,
    checkpoint: bool = False,
) -> RawAndStateManifest:
    # Copy the exact bytes before calling the assessor. Check that copy again before saving it.
    if not checkpoint and in_flight is not None:
        raise ExportIntegrityError("an unfinished reservation belongs in a checkpoint")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".acceptance-", dir=directory.parent) as temp:
        staged = Path(temp) / "bundle"
        receipts = None
        if store is not None:
            from incident_platform.experiments.storage.state_archive import _claims
            ids = {value for attempt in attempts for value in _claims(attempt.action_trace)}
            receipts = await _resolve_receipts(store, ids)
        manifest = _save_paired_archive(
            staged, plan=plan, catalog=catalog, attempts=attempts, export_id=export_id,
            created_at=created_at, checkpoint_sequence=checkpoint_sequence,
            parent_manifest_sha256=parent_manifest_sha256, in_flight=in_flight,
            source_dependencies=source_dependencies, _receipts=receipts, _acceptance=acceptance,
        )
        files = {path: (staged / path).read_bytes() for path in _export_files(staged)}

        async def inspect(path: Path) -> RawAndStateManifest:
            verified = await verify_acceptance_export(
                path, acceptance=acceptance, expected_plan=plan,
                source_dependencies=source_dependencies, store=store,
            )
            if verified.manifest != manifest or verified.content != {
                path: raw for path, raw in files.items() if path != MANIFEST_PATH
            }:
                raise ExportIntegrityError("acceptance staging changed while checking the saved inputs")
            return verified.manifest

        if checkpoint:
            return await publish_inspected_files(directory, files, inspect)
        return await save_checked_final_result(
            directory, files, inspect, kind=PAIRED_RESULT_KIND, entry=MANIFEST_PATH,
        )


class AcceptanceFileCheckpointStore:
    """Check acceptance while holding the checkpoint lock."""

    def __init__(
        self, authority_directory: Path, *, acceptance: FullAcceptanceBinding,
        source_dependencies: SourceArchiveDependencies | None = None,
        store: PostgresStore | None = None,
    ) -> None:
        from incident_platform.experiments.storage.paired_checkpoints import FileCheckpointStore
        self.acceptance, self.store = acceptance, store
        self._files = FileCheckpointStore(authority_directory, source_dependencies=source_dependencies)

    async def _verified_directories(
        self, plan: PairedRunPlan, extra: Path | None = None,
    ) -> dict[Path, tuple[CheckedRawAndStateExport, bytes]]:
        directories = {Path(row.directory) for row in self._files._rows()}
        if extra is not None:
            directories.add(extra.absolute())
        memo: set[tuple[tuple[str, bytes], ...]] = set()
        receipt_ids: set[str] = set()
        for directory in directories:
            if not directory.is_absolute():
                raise ExportIntegrityError("checkpoint path must be absolute")
            self._files._separate(directory)
            marker = directory / FINAL_RESULT_NAME
            if marker.exists() or marker.is_symlink():
                raise ExportIntegrityError("a final result cannot replace a checkpoint")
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
    def _check_saved_sources(
        directory: Path, checked_exports: dict[Path, tuple[CheckedRawAndStateExport, bytes]],
    ) -> CheckedRawAndStateExport:
        verified, manifest = checked_exports[directory]
        files = {**verified.content, MANIFEST_PATH: manifest}
        if _export_files(directory) != set(files) or any(
            (directory / path).read_bytes() != raw for path, raw in files.items()
        ):
            raise ExportIntegrityError("checkpoint changed while checking acceptance")
        return verified

    async def latest(self, plan: PairedRunPlan) -> "CommittedCheckpoint | None":
        from incident_platform.experiments.inputs.paired_plan import copy_run_plan
        checked = copy_run_plan(plan)
        with self._files._exclusive():
            checked_exports = await self._verified_directories(checked)
            return self._files._read_history(
                checked, verify=lambda path: self._check_saved_sources(path, checked_exports),
            )

    async def commit(
        self, directory: Path, *, plan: PairedRunPlan,
        parent: "CommittedCheckpoint | None",
    ) -> "CommittedCheckpoint":
        from incident_platform.experiments.inputs.paired_plan import copy_run_plan
        checked = copy_run_plan(plan)
        with self._files._exclusive():
            checked_exports = await self._verified_directories(checked, directory)
            return self._files._commit_locked(
                directory, checked, parent, verify=lambda path: self._check_saved_sources(path, checked_exports),
            )
