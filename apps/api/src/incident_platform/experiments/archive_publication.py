"""Immutable async-inspected publication with unaccepted observation retention."""

import asyncio
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path

from incident_platform.experiments.export import ExportIntegrityError, _export_files
from incident_platform.experiments.paired_archive import _publish


async def publish_inspected_files[T](directory: Path, files: dict[str, bytes],
                                    inspect: Callable[[Path], Awaitable[T]]) -> T:
    retained_bytes = dict(files)

    def same_bytes(path: Path) -> None:
        if _export_files(path) != set(retained_bytes) or any(
            (path / key).read_bytes() != value for key, value in retained_bytes.items()
        ):
            raise ExportIntegrityError("publication bytes changed during independent inspection")

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".role-inspection-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "bundle"
        _publish(staging, retained_bytes, same_bytes)
        try:
            verified = await inspect(staging)
            same_bytes(staging)
        except (Exception, asyncio.CancelledError) as original:
            try:
                _publish(directory.with_name(directory.name + ".unaccepted"), retained_bytes, same_bytes)
            except (Exception, asyncio.CancelledError) as retention_error:  # noqa: BLE001 - original failure wins
                original.add_note("unaccepted observation retention failed: " + type(retention_error).__name__)
            raise
        _publish(directory, retained_bytes, same_bytes)
        return verified
