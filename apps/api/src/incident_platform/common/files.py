"""Basic file operations used by more than one reader or writer."""

import os
from pathlib import Path


def open_file_for_reading(path: Path) -> int:
    """Open the last path entry without following a link or waiting on a pipe.

    The caller closes the descriptor and checks the file type before reading.
    """
    return os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)


def write_new_file(path: Path, data: bytes) -> None:
    """Write bytes to a new file and flush them to disk."""
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
