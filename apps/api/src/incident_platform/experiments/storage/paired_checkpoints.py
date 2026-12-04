"""Save receipts that prove where a paired run can resume."""

import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.paired_plan import PairedRunPlan, copy_run_plan
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    ExportIntegrityError,
    _export_files,
    _json_bytes,
)
from incident_platform.experiments.storage.paired_archive import (
    CheckedRawAndStateExport,
    _verify_with_receipts,
)
from incident_platform.experiments.storage.run_records import Sha256Hex
from incident_platform.experiments.storage.source_archive import SourceArchiveDependencies
from incident_platform.inference.model import NonNegativeInt
from incident_platform.persistence.records import StateCommitReceipt


class CheckpointConflictError(ExportIntegrityError):
    """A stale writer, uncertain publication, or foreign authority namespace."""


@dataclass(frozen=True)
class CommittedCheckpoint:
    directory: Path
    manifest_sha256: str
    sequence: int
    verified: CheckedRawAndStateExport


class CheckpointStore(Protocol):
    """Trusted application port; archive inspection never implements this authority."""

    def latest(self, plan: PairedRunPlan) -> CommittedCheckpoint | None: ...

    def commit(
        self, directory: Path, *, plan: PairedRunPlan, parent: CommittedCheckpoint | None
    ) -> CommittedCheckpoint: ...


class _StoreRecord(BaseModel):
    """Database row for a saved checkpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    sequence: NonNegativeInt
    directory: str
    manifest_sha256: Sha256Hex
    parent_manifest_sha256: Sha256Hex | None
    plan: PairedRunPlan


@contextmanager
def exclusive_checkpoint_directory(root: Path) -> Iterator[None]:
    lock = root / ".coordinator.lock"
    # Inventory checks links/junctions before creating even our private lock.
    _export_files(root)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise CheckpointConflictError(
            "checkpoint namespace has an active or uncertain writer"
        ) from exc
    try:
        os.fsync(descriptor)
        yield
    finally:
        os.close(descriptor)
        lock.unlink()



class FileCheckpointStore:
    def __init__(
        self, authority_directory: Path, *,
        source_dependencies: SourceArchiveDependencies | None = None,
    ) -> None:
        self._source_dependencies = source_dependencies
        self._root = authority_directory.absolute()
        self._root.mkdir(parents=True, exist_ok=True)

    def _exclusive(self) -> AbstractContextManager[None]:
        return exclusive_checkpoint_directory(self._root)

    def latest(self, plan: PairedRunPlan) -> CommittedCheckpoint | None:
        checked = copy_run_plan(plan)
        with self._exclusive():
            return self._read_history(checked)

    def commit(
        self, directory: Path, *, plan: PairedRunPlan, parent: CommittedCheckpoint | None
    ) -> CommittedCheckpoint:
        checked = copy_run_plan(plan)
        with self._exclusive():
            return self._commit_locked(directory, checked, parent)

    def _commit_locked(
        self, directory: Path, checked: PairedRunPlan,
        parent: CommittedCheckpoint | None,
        receipts: dict[str, StateCommitReceipt] | None = None,
        verify: Callable[[Path], CheckedRawAndStateExport] | None = None,
    ) -> CommittedCheckpoint:
        current = self._read_history(checked, receipts, verify)
        if _identity(current) != _identity(parent):
            raise CheckpointConflictError(
                "checkpoint parent is stale or belongs to another store"
            )
        resolved = directory.absolute()
        self._separate(resolved)
        verified = verify(resolved) if verify is not None else _verify_with_receipts(
            resolved, expected_plan=checked, source_dependencies=self._source_dependencies,
            _receipts=receipts, checkpoint=True,
        )
        digest = hash_bytes((resolved / MANIFEST_PATH).read_bytes())
        _check_progress(current, verified)
        sequence = verified.manifest.checkpoint_sequence
        row = _StoreRecord(
            sequence=sequence,
            directory=str(resolved),
            manifest_sha256=digest,
            parent_manifest_sha256=current.manifest_sha256 if current is not None else None,
            plan=checked,
        )
        temporary = self._root / f".{sequence:08d}.partial"
        target = self._root / f"{sequence:08d}.commit"
        if target.exists():
            raise CheckpointConflictError("checkpoint receipt already exists")
        try:
            with temporary.open("xb") as stream:
                stream.write(_json_bytes(row.model_dump(mode="json", exclude_unset=True)))
                stream.flush()
                os.fsync(stream.fileno())
            temporary.rename(target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return CommittedCheckpoint(resolved, digest, sequence, verified)

    def _separate(self, directory: Path) -> None:
        authority = self._root.resolve()
        bundle = directory.resolve()
        if authority.is_relative_to(bundle) or bundle.is_relative_to(authority):
            raise CheckpointConflictError(
                "application checkpoint authority must be outside the bundle"
            )

    def _rows(self) -> list[_StoreRecord]:
        files = _export_files(self._root) - {".coordinator.lock"}
        expected = {f"{i:08d}.commit" for i in range(len(files))}
        if files != expected:
            raise CheckpointConflictError(
                "checkpoint storage has a gap, partial or unregistered record"
            )
        return [
            _StoreRecord.model_validate(
                strict_json_loads((self._root / f"{index:08d}.commit").read_bytes())
            ) for index in range(len(files))
        ]

    def _read_history(
        self, plan: PairedRunPlan,
        receipts: dict[str, StateCommitReceipt] | None = None,
        verify: Callable[[Path], CheckedRawAndStateExport] | None = None,
    ) -> CommittedCheckpoint | None:
        previous: CommittedCheckpoint | None = None
        for index, row in enumerate(self._rows()):
            if (
                row.sequence != index
                or row.plan != plan
                or row.parent_manifest_sha256
                != (previous.manifest_sha256 if previous is not None else None)
            ):
                raise CheckpointConflictError(
                    "The checkpoint does not match the saved plan or earlier checkpoints."
                )
            directory = Path(row.directory)
            if not directory.is_absolute():
                raise CheckpointConflictError(
                    "Set an absolute checkpoint path in the application settings."
                )
            self._separate(directory)
            digest = hash_bytes((directory / MANIFEST_PATH).read_bytes())
            if digest != row.manifest_sha256:
                raise CheckpointConflictError(
                    "bundle differs from its independently committed receipt"
                )
            verified = verify(directory) if verify is not None else _verify_with_receipts(
                directory, expected_plan=plan, source_dependencies=self._source_dependencies,
                _receipts=receipts, checkpoint=True,
            )
            _check_progress(previous, verified)
            previous = CommittedCheckpoint(directory, digest, index, verified)
        return previous


def _identity(checkpoint: CommittedCheckpoint | None) -> tuple[int, str] | None:
    return None if checkpoint is None else (checkpoint.sequence, checkpoint.manifest_sha256)


def _check_progress(previous: CommittedCheckpoint | None, current: CheckedRawAndStateExport) -> None:
    manifest = current.manifest
    if previous is None:
        if manifest.checkpoint_sequence != 0 or current.attempts or manifest.in_flight is not None:
            raise CheckpointConflictError(
                "authority begins with the complete unexecuted saved matrix"
            )
        return
    prior = previous.verified
    if manifest.checkpoint_sequence != previous.sequence + 1 or (
        manifest.parent_manifest_sha256 != previous.manifest_sha256
    ):
        raise CheckpointConflictError(
            "checkpoint does not extend its independently committed parent"
        )
    if manifest.plan != prior.manifest.plan or manifest.config_refs != prior.manifest.config_refs:
        raise CheckpointConflictError("checkpoint changed its saved expected matrix")
    for path, data in prior.content.items():
        if current.content.get(path) != data:
            raise CheckpointConflictError("checkpoint rewrote or dropped a committed artifact")
    old_runs = prior.manifest.runs
    if manifest.runs[: len(old_runs)] != old_runs:
        raise CheckpointConflictError("checkpoint dropped or reordered actual attempts")
    new = current.attempts[len(prior.attempts) :]
    reservation = prior.manifest.in_flight
    if reservation is None:
        if new or manifest.in_flight is None:
            raise CheckpointConflictError("Save a new reservation before dispatching.")
    else:
        if len(new) != 1 or manifest.in_flight is not None:
            raise CheckpointConflictError(
                "uncertain reserved execution cannot be silently cleared/repeated"
            )
        record = new[0].record
        if (record.run_id, record.trace_id, record.config_id, record.retry_of_run_id) != (
            reservation.run_id,
            reservation.trace_id,
            reservation.config_id,
            reservation.retry_of_run_id,
        ):
            raise CheckpointConflictError(
                "The saved result does not match the reserved attempt."
            )
