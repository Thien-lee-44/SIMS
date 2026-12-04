"""Read checked JSON records and write experiment files to a new run folder."""

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from incident_platform.common.files import write_new_file
from incident_platform.common.json_data import formatted_json_bytes
from incident_platform.contracts.strict_json import strict_json_loads

# Scientific records contain nested arrays; readers check JSON and each input group below.
type Record = dict[str, Any]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_object(path: Path) -> Record:
    value = strict_json_loads(path.read_bytes())
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path.name}")
    return cast(Record, value)


def read_records(path: Path) -> list[Record]:
    value = strict_json_loads(path.read_bytes())
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"Expected a list of JSON objects: {path.name}")
    return cast(list[Record], value)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = formatted_json_bytes(value)
    strict_json_loads(data)
    write_new_file(path, data)


def make_run_folder(path: Path) -> Path:
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path
