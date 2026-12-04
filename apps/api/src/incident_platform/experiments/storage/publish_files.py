"""Check and move complete archives into place as one directory."""

import asyncio
import os
import shutil
import stat
import tempfile
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from io import BufferedReader
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes, hash_file
from incident_platform.common.files import open_file_for_reading, write_new_file
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME, FinalResult


class ExportExistsError(FileExistsError):
    """The archive target already holds files."""


class ExportIntegrityError(ValueError):
    """The files do not form one consistent, fully indexed archive."""


def check_archive_entry(path: Path) -> int:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise ExportIntegrityError(f"{path.name}: linked export entries are not allowed")
    return info.st_mode


def _list_files(directory: Path) -> set[str]:
    if not stat.S_ISDIR(check_archive_entry(directory)):
        raise ExportIntegrityError("the export root must be an ordinary directory")
    found: set[str] = set()
    folders_to_read = [directory]
    while folders_to_read:
        for path in sorted(folders_to_read.pop().iterdir()):
            mode = check_archive_entry(path)
            if (
                path.parent == directory and path.name.casefold() == FINAL_RESULT_NAME
                and (path.name != FINAL_RESULT_NAME or not stat.S_ISREG(mode))
            ):
                raise ExportIntegrityError("the final result record must be an ordinary file")
            if stat.S_ISDIR(mode):
                folders_to_read.append(path)
            elif stat.S_ISREG(mode):
                found.add(path.relative_to(directory).as_posix())
            else:
                raise ExportIntegrityError(f"{path.name}: export entry is not a regular file")
    return found


def _read_file[T](path: Path, read: Callable[[BufferedReader], T]) -> T:
    with os.fdopen(open_file_for_reading(path), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ExportIntegrityError("final result member must be an ordinary file")
        value = read(stream)
        after = path.lstat()
        if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
            raise ExportIntegrityError("final result changed during inspection")
    return value


def _check_final_result(
    directory: Path,
    names: set[str],
    *,
    expected_kind: str | None,
    expected_entry: str | None,
) -> FinalResult | None:
    if FINAL_RESULT_NAME not in names:
        return None
    raw = _read_file(directory / FINAL_RESULT_NAME, lambda stream: stream.read())
    try:
        result = FinalResult.model_validate(strict_json_loads(raw))
    except (InvalidJsonError, TypeError, ValueError):
        raise ExportIntegrityError("invalid final result record") from None
    if expected_kind is not None and result.kind != expected_kind:
        raise ExportIntegrityError("the final result is for another kind of run")
    if expected_entry is not None and result.entry != expected_entry:
        raise ExportIntegrityError("the final result names a different entry file")
    if result.files.keys() != names - {FINAL_RESULT_NAME}:
        raise ExportIntegrityError("final result files differ from the saved list")
    for name, digest in result.files.items():
        if _read_file(directory / name, lambda stream: hash_file(stream)) != digest:
            raise ExportIntegrityError("final result file hash differs")
    return result


def load_final_result(
    directory: Path, *, expected_kind: str | None = None, expected_entry: str | None = None,
) -> FinalResult | None:
    """Check the common file list. Earlier archives have no common record."""
    return _check_final_result(
        directory, _list_files(directory), expected_kind=expected_kind, expected_entry=expected_entry,
    )


def list_archive_files(
    directory: Path, *, expected_kind: str | None = None, expected_entry: str | None = None,
    allow_final: bool = False,
) -> set[str]:
    """List every file unless the caller accepts a checked final result record."""
    names = _list_files(directory)
    if allow_final or expected_kind is not None or expected_entry is not None:
        _check_final_result(directory, names, expected_kind=expected_kind, expected_entry=expected_entry)
        names.discard(FINAL_RESULT_NAME)
    return names


def require_empty_archive(directory: Path) -> None:
    if not (directory.exists() or directory.is_symlink()):
        return
    if not stat.S_ISDIR(check_archive_entry(directory)) or any(directory.iterdir()):
        raise ExportExistsError(f"export target is not an empty directory: {directory.name}")


@contextmanager
def _stage_archive(directory: Path, files: Mapping[str, bytes]) -> Iterator[Path]:
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.partial-", dir=directory.parent))
    try:
        for relative, data in files.items():
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            write_new_file(target, data)
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _move_archive(
    staging: Path, directory: Path, check_target: Callable[[Path], None],
    *, reuse: FinalResult | None = None,
) -> None:
    # A second writer can reach the target while the archive is under review.
    if not _new_target(directory, check_target, reuse):
        return
    try:
        if directory.exists():
            directory.rmdir()
        staging.rename(directory)
    except OSError:
        if reuse is None or not _matches_final_result(directory, reuse):
            raise


def _matches_final_result(directory: Path, result: FinalResult) -> bool:
    record = directory / FINAL_RESULT_NAME
    return (
        directory.is_dir()
        and record.is_file()
        and load_final_result(directory) == result
        and _read_file(record, lambda stream: stream.read()) == _final_record_bytes(result)
    )


def _new_target(
    directory: Path, check_target: Callable[[Path], None], accepted: FinalResult | None,
) -> bool:
    try:
        check_target(directory)
    except FileExistsError:
        if accepted is None or not _matches_final_result(directory, accepted):
            raise
        return False
    return True


def save_archive_files[T](
    directory: Path,
    files: Mapping[str, bytes],
    inspect: Callable[[Path], T],
    *,
    check_target: Callable[[Path], None] = require_empty_archive,
) -> T:
    check_target(directory)
    saved = dict(files)
    if FINAL_RESULT_NAME in saved:
        raise ExportIntegrityError("a checkpoint cannot include a final result record")
    with _stage_archive(directory, saved) as staging:
        checked = inspect(staging)
        check_archive_bytes(staging, saved)
        _move_archive(staging, directory, check_target)
        return checked


def _make_final_result(files: Mapping[str, bytes], kind: str, entry: str) -> FinalResult:
    return FinalResult(
        schema_id="final_run_result", kind=kind, entry=entry,
        hash_algorithm="sha-256", file_count=len(files),
        files={name: hash_bytes(data) for name, data in files.items()},
    )


def _final_record_bytes(result: FinalResult) -> bytes:
    return write_stable_json(result.model_dump(mode="json"))


def _add_final_result(staging: Path, result: FinalResult) -> None:
    write_new_file(staging / FINAL_RESULT_NAME, _final_record_bytes(result))
    load_final_result(staging, expected_kind=result.kind, expected_entry=result.entry)


def save_final_result[T](
    directory: Path, files: Mapping[str, bytes], inspect: Callable[[Path], T], *,
    kind: str, entry: str, check_target: Callable[[Path], None] = require_empty_archive,
    reuse_if_equal: bool = False,
) -> T:
    """Save the original files and the checked final record in one move."""
    saved = dict(files)
    result = _make_final_result(saved, kind, entry)
    reuse = result if reuse_if_equal else None
    _new_target(directory, check_target, reuse)
    with _stage_archive(directory, saved) as staging:
        checked = inspect(staging)
        _add_final_result(staging, result)
        _move_archive(staging, directory, check_target, reuse=reuse)
        return checked


async def publish_inspected_files[T](
    directory: Path, files: Mapping[str, bytes], inspect: Callable[[Path], Awaitable[T]],
) -> T:
    return await _save_checked_archive(directory, dict(files), inspect, final=None)


async def save_checked_final_result[T](
    directory: Path, files: Mapping[str, bytes], inspect: Callable[[Path], Awaitable[T]], *,
    kind: str, entry: str, check_target: Callable[[Path], None] = require_empty_archive,
    reuse_if_equal: bool = False,
) -> T:
    """Wait for the run's checks before saving its final record."""
    saved = dict(files)
    result = _make_final_result(saved, kind, entry)
    return await _save_checked_archive(
        directory, saved, inspect, final=result, check_target=check_target,
        reuse=result if reuse_if_equal else None,
    )


async def _save_checked_archive[T](
    directory: Path, saved_bytes: dict[str, bytes], inspect: Callable[[Path], Awaitable[T]], *,
    final: FinalResult | None, check_target: Callable[[Path], None] = require_empty_archive,
    reuse: FinalResult | None = None,
) -> T:
    _new_target(directory, check_target, reuse)
    if FINAL_RESULT_NAME in saved_bytes:
        raise ExportIntegrityError("The final result record must come from outside the archive.")

    def same_bytes(path: Path) -> None:
        check_archive_bytes(path, saved_bytes)

    with _stage_archive(directory, saved_bytes) as staging:
        same_bytes(staging)
        try:
            verified = await inspect(staging)
            if final is None:
                same_bytes(staging)
            else:
                _add_final_result(staging, final)
        except (Exception, asyncio.CancelledError) as original:
            try:
                save_archive_files(
                    directory.with_name(directory.name + ".unaccepted"), saved_bytes, same_bytes,
                )
            # Keep the original failure if saving its observation also fails.
            except (Exception, asyncio.CancelledError) as save_error:  # noqa: BLE001
                original.add_note("Could not save the observation from the failed run: " + type(save_error).__name__)
            raise
        _move_archive(staging, directory, check_target, reuse=reuse)
        return verified


def check_archive_bytes(
    directory: Path, files: Mapping[str, bytes], *, allow_final: bool = False,
) -> None:
    names = list_archive_files(directory, allow_final=allow_final)
    if names != files.keys() or any(
        (directory / name).read_bytes() != expected for name, expected in files.items()
    ):
        raise ExportIntegrityError("publication bytes changed during independent inspection")
