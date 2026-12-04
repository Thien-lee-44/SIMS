"""Detached storage values; types and checksums are not authentication tokens."""

import json
from dataclasses import dataclass

from pydantic import BaseModel, TypeAdapter, ValidationError

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.state.binding import StateBinding
from incident_platform.state.delta import StateDelta

_ID = TypeAdapter(StableId)


def checked_id(value: str) -> str:
    try:
        return _ID.validate_python(value)
    except ValidationError as exc:
        raise PersistenceError(
            "INVALID_STORAGE_ID", "storage identifier must match the approved Id shape"
        ) from exc


def document_bytes(value: BaseModel) -> bytes:
    return json.dumps(
        value.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def checked_bytes(raw: bytes, checksum: str) -> bytes:
    if hash_bytes(raw) != checksum:
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "saved bytes differ from their storage checksum"
        )
    return raw


@dataclass(frozen=True)
class StateCommitReceipt:
    receipt_id: str
    before: StateBinding
    after: StateBinding
    delta: StateDelta


@dataclass(frozen=True)
class SavedArtifact:
    artifact_id: str
    run_id: str | None
    schema_id: str
    document: bytes
    storage_sha256: str


def source_document(value: object) -> object:
    try:
        return copy_source_values(value)
    except SourceCopyError as exc:
        raise PersistenceError(
            "INVALID_STORAGE_SOURCE", "original source attributes cannot be discarded"
        ) from exc
