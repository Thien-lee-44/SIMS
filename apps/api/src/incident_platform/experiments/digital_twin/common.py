"""Strict file reading, stable checksums, and secret-free saved records."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from incident_platform.common.json_data import object_from_pairs
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads

from .paths import input_plan_directory, repository_root

# JSON enters at file/API interfaces and is checked by the receiving component.
JsonObject = dict[str, Any]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _pairs(items: list[tuple[str, Any]]) -> JsonObject:
    return object_from_pairs(
        items, duplicate_key_error=lambda key: ValueError(f"Duplicate JSON key: {key}")
    )


def _bad_number(value: str) -> None:
    raise ValueError(f"Non-finite JSON value: {value}")


def parse_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_bad_number)


def load_json(path: Path) -> Any:
    try:
        return strict_json_loads(path.read_text(encoding="utf-8-sig"))
    except InvalidJsonError as exc:
        raise ValueError(str(exc)) from exc


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[JsonObject]:
    if not path.exists():
        return []
    result = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = strict_json_loads(line)
        except InvalidJsonError as exc:
            raise ValueError(f"Invalid JSON record in {path.name} at line {number}") from exc
        if not isinstance(item, dict):
            raise TypeError(f"Expected JSON object in {path.name} at line {number}")
        result.append(item)
    return result


def append_jsonl(path: Path, value: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(
            json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        )
        output.flush()
        os.fsync(output.fileno())


def write_jsonl(path: Path, rows: list[JsonObject]) -> None:
    """Install the whole predeclared schedule atomically before any API call."""
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            )
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def write_gzip_json(path: Path, value: Any) -> None:
    """A cancelled write must not leave a cache entry that looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with temporary.open("wb") as output:
        output.write(gzip.compress(payload, mtime=0))
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def recover_incomplete_tail(path: Path) -> JsonObject | None:
    """Save an unfinished last write; never alter a complete JSONL record."""
    if not path.exists():
        return None
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return None
    cut = data.rfind(b"\n") + 1
    fragment = data[cut:]
    try:
        value = parse_json(fragment.decode("utf-8"))
        if not isinstance(value, dict):
            raise TypeError("A saved run record must be an object")
    except (ValueError, TypeError, UnicodeError):
        digest = hashlib.sha256(fragment).hexdigest()
        saved = path.parent / "recovery" / (path.name + "." + digest + ".partial")
        saved.parent.mkdir(exist_ok=True)
        saved.write_bytes(fragment)
        with path.open("r+b") as stream:
            stream.truncate(cut)
            stream.flush()
            os.fsync(stream.fileno())
        return {
            "file": path.name,
            "recovery_file": saved.relative_to(path.parent).as_posix(),
            "fragment_sha256": digest,
            "removed_unfinished_bytes": len(fragment),
        }
    with path.open("ab") as stream:
        stream.write(b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": path.name, "added_final_newline": True, "removed_unfinished_bytes": 0}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value: Any) -> str:
    import rfc8785

    return hashlib.sha256(rfc8785.dumps(value)).hexdigest()


def project_hash(root: Path) -> str:
    entries: list[list[str]] = []
    code = Path(__file__).resolve().parent
    for path in sorted(code.glob("*.py")):
        entries.append(["code/" + path.name, sha256_file(path)])
    plan = input_plan_directory()
    manifest = load_json(plan / "core_sources.json")
    for item in manifest["files"]:
        source = repository_root() / "apps/api/src" / item["path"]
        entries.append(["core/" + item["path"], sha256_file(source)])
    for relative in ("common/environment.py", "common/files.py"):
        source = repository_root() / "apps/api/src/incident_platform" / relative
        entries.append(["core/incident_platform/" + relative, sha256_file(source)])
    for folder in ("data/inputs", "data/answers"):
        for path in sorted((root / folder).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".tmp"}:
                continue
            entries.append([path.relative_to(root).as_posix(), sha256_file(path)])
    for name in ("requirements.in", "requirements.lock", "encoder.json", "core_sources.json"):
        entries.append(["plan/" + name, sha256_file(plan / name)])
    return json_hash(entries)


class Redactor:
    """Remove secret values before any record is written."""

    def __init__(self, secrets: list[str] | tuple[str, ...] = ()) -> None:
        self.secrets = tuple(value for value in secrets if value)

    def text(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)(bearer\s+)[^\s\"']+", r"\1[REDACTED]", value)
        return value

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, tuple):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if str(key).lower() in {
                    "api_key",
                    "authorization",
                    "access_token",
                    "bearer_token",
                    "password",
                    "secret",
                }:
                    result[key] = "[REDACTED]"
                else:
                    result[key] = self.value(item)
            return result
        return value
