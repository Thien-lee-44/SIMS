"""Save and check the progress records used to resume a run."""

import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    _export_files,
    _json_bytes,
)
from incident_platform.experiments.storage.paired_checkpoints import (
    CheckpointConflictError,
    exclusive_checkpoint_directory,
)
from incident_platform.experiments.storage.run_records import Sha256Hex
from incident_platform.inference.model import NonNegativeInt


@dataclass(frozen=True)
class SavedRunCheckpoint[ExportT]:
    directory: Path
    manifest_sha256: str
    sequence: int
    verified: ExportT


@dataclass(frozen=True)
class CheckpointBytes:
    sequence: int
    parent: str | None
    content: dict[str, bytes]


class _Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    sequence: NonNegativeInt
    directory: str
    manifest_sha256: Sha256Hex
    parent_manifest_sha256: Sha256Hex | None
    plan_sha256: Sha256Hex


def checkpoint_identity(value: SavedRunCheckpoint[object] | None) -> tuple[int, str] | None:
    return (value.sequence, value.manifest_sha256) if value is not None else None


class RunCheckpointStore[PlanT, ExportT]:
    """Only this installed directory grants continuation, not imported manifests."""

    def __init__(self, authority_directory: Path, *,
        plan_bytes: Callable[[PlanT], bytes], verify: Callable[[Path, PlanT], Awaitable[ExportT]],
        metadata: Callable[[ExportT], CheckpointBytes],
        progress: Callable[[SavedRunCheckpoint[ExportT] | None, ExportT], None],
    ) -> None:
        self._root = authority_directory.absolute()
        self._root.mkdir(parents=True, exist_ok=True)
        self._plan_bytes, self._verify, self._metadata, self._progress = plan_bytes, verify, metadata, progress

    def _separate(self, directory: Path) -> None:
        authority, bundle = self._root.resolve(), directory.resolve()
        if authority.is_relative_to(bundle) or bundle.is_relative_to(authority):
            raise CheckpointConflictError("checkpoint authority must remain outside imported bundles")

    async def latest(self, plan: PlanT) -> SavedRunCheckpoint[ExportT] | None:
        with exclusive_checkpoint_directory(self._root):
            return await self._read(plan)

    async def _read(self, plan: PlanT) -> SavedRunCheckpoint[ExportT] | None:
        files = _export_files(self._root) - {".coordinator.lock"}
        if files != {f"{i:08d}.commit" for i in range(len(files))}:
            raise CheckpointConflictError("the saved progress has a missing, incomplete or unknown record")
        previous: SavedRunCheckpoint[ExportT] | None = None
        digest = hash_bytes(self._plan_bytes(plan))
        for index in range(len(files)):
            row = _Receipt.model_validate(strict_json_loads((self._root / f"{index:08d}.commit").read_bytes()))
            if (row.sequence != index or row.plan_sha256 != digest or row.parent_manifest_sha256
                != (previous.manifest_sha256 if previous is not None else None)):
                raise CheckpointConflictError("the saved progress does not match the plan and earlier records")
            directory = Path(row.directory)
            if not directory.is_absolute():
                raise CheckpointConflictError("set an absolute path for saving run progress")
            self._separate(directory)
            verified = await self._verify(directory, plan)
            if hash_bytes(self._metadata(verified).content[MANIFEST_PATH]) != row.manifest_sha256:
                raise CheckpointConflictError("the archive does not match the separately saved progress")
            self._progress(previous, verified)
            previous = SavedRunCheckpoint(directory, row.manifest_sha256, index, verified)
        return previous

    async def commit(self, directory: Path, *, plan: PlanT,
                     parent: SavedRunCheckpoint[ExportT] | None) -> SavedRunCheckpoint[ExportT]:
        return await self._commit_verified(directory, plan=plan, parent=parent)

    async def _commit_verified(self, directory: Path, *, plan: PlanT,
            parent: SavedRunCheckpoint[ExportT] | None,
            read_current_checkpoint: Callable[[], SavedRunCheckpoint[ExportT]] | None = None,
            verify_candidate: Callable[[Path, PlanT], Awaitable[ExportT]] | None = None) -> SavedRunCheckpoint[ExportT]:
        with exclusive_checkpoint_directory(self._root):
            current = await self._read(plan) if read_current_checkpoint is None else read_current_checkpoint()
            if checkpoint_identity(current) != checkpoint_identity(parent):
                raise CheckpointConflictError("checkpoint writer has a stale/foreign parent")
            directory = directory.absolute()
            self._separate(directory)
            verifier = self._verify if verify_candidate is None else verify_candidate
            verified = await verifier(directory, plan)
            self._progress(current, verified)
            if read_current_checkpoint is not None:
                # Check the previous checkpoint again after awaiting its verification.
                read_current_checkpoint()
            metadata = self._metadata(verified)
            if read_current_checkpoint is not None and (
                _export_files(directory) != set(metadata.content)
                or any((directory / path).read_bytes() != raw for path, raw in metadata.content.items())
            ):
                raise CheckpointConflictError("the archive changed before progress was saved")
            digest = hash_bytes(metadata.content[MANIFEST_PATH])
            row = _Receipt(sequence=metadata.sequence, directory=str(directory), manifest_sha256=digest,
                parent_manifest_sha256=metadata.parent,
                plan_sha256=hash_bytes(self._plan_bytes(plan)))
            temporary = self._root / f".{row.sequence:08d}.partial"
            target = self._root / f"{row.sequence:08d}.commit"
            if target.exists():
                raise CheckpointConflictError("this step already has a saved progress record")
            try:
                with temporary.open("xb") as stream:
                    stream.write(_json_bytes(row.model_dump(mode="json")))
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.rename(target)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            return SavedRunCheckpoint(directory, digest, row.sequence, verified)
