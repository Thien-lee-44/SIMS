"""Publish the final result apart from the files used to resume a batch."""

from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

from incident_platform.experiments.storage.publish_files import save_checked_final_result


async def promote_completed_archive[T](
    directory: Path,
    files: Mapping[str, bytes],
    inspect: Callable[[Path], Awaitable[T]],
    *,
    kind: str,
    entry: str,
) -> T:
    """Check the saved bytes again before promoting a completed result."""
    return await save_checked_final_result(
        directory, files, inspect, kind=kind, entry=entry, reuse_if_equal=True,
    )
