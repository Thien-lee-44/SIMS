"""Private original raw canonical store for restartable B1 campaign ingestion.

This implements the existing run-scoped evidence registration semantics without
creating State. Its application-owned append-only directory is separate from
exported artifacts and from source-read receipts. It supports process restart,
not recovery of an uncertain ingestion acknowledgment or arbitrary archive import.
"""

import asyncio
import os
from hashlib import sha256
from pathlib import Path
from typing import Literal

import rfc8785
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from incident_platform.contracts.raw_evidence import (
    OwnedEvidenceSelection,
    RawSelectionKey,
)
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.experiments.export import _export_files
from incident_platform.experiments.paired_checkpoint import (
    CheckpointConflictError,
    exclusive_checkpoint_directory,
)
from incident_platform.experiments.records import Sha256Hex
from incident_platform.inference.model import NonNegativeInt
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceRegistration,
    validated_evidence_identity,
)


class _RawCanonicalRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    schema_id: Literal["owned_raw_canonical_row"]
    schema_version: Literal["1.0.0"]
    sequence: NonNegativeInt
    parent_sha256: Sha256Hex | None
    selection: RawSelectionKey
    record: dict[str, JsonValue]
    delivery: EvidenceDelivery

    @model_validator(mode="before")
    @classmethod
    def _original_attributes(cls, value: object) -> object:
        # Preserve source guards while the JSON-value reader retains arrays.
        source_snapshot(value)
        return value


class OwnedRawEvidenceStore:
    """The actual canonical ingestion sink and read owner for one original run.

    Parsing a source receipt or exported canonical record cannot populate this
    store. Only actual EvidenceIngestionService registration publishes a row.
    Original rows are independently checked on every read, including duplicates.
    """

    def __init__(self, authority_directory: Path, selection: RawSelectionKey, *, create: bool = True) -> None:
        self._root = authority_directory.absolute()
        self._selection = RawSelectionKey.model_validate(selection)
        if type(create) is not bool:
            raise TypeError("raw authority creation mode must be an explicit boolean")
        self._read_only = not create
        if any(parent.is_symlink() for parent in (self._root, *self._root.parents)):
            raise CheckpointConflictError("raw canonical authority cannot contain symbolic links")
        if create:
            self._root.mkdir(parents=True, exist_ok=True)
        elif not self._root.is_dir() or not (self._root / "selection.json").is_file():
            raise CheckpointConflictError("original raw canonical authority is unavailable")
        with exclusive_checkpoint_directory(self._root):
            header = self._root / "selection.json"
            if header.exists():
                if RawSelectionKey.model_validate(strict_json_loads(header.read_bytes())) != self._selection:
                    raise CheckpointConflictError("raw canonical store belongs to another selection")
            else:
                if not create:
                    raise CheckpointConflictError("original raw canonical selection is unavailable")
                if _export_files(self._root) != {".coordinator.lock"}:
                    raise CheckpointConflictError("raw canonical store has no original selection")
                self._publish("selection.json", rfc8785.dumps(self._selection.model_dump(mode="json")))
            self._read()

    def _publish(self, name: str, raw: bytes) -> None:
        target = self._root / name
        temporary = self._root / (name + ".pending")
        if target.exists():
            raise CheckpointConflictError("original raw canonical row already exists")
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(target)

    def _read(self) -> tuple[list[tuple[str, AcceptedEvidence]], str | None]:
        files = _export_files(self._root) - {".coordinator.lock", "selection.json"}
        if files != {f"{index:08d}.evidence" for index in range(len(files))}:
            raise CheckpointConflictError("raw canonical journal has a gap or uncertain publication")
        if RawSelectionKey.model_validate(strict_json_loads(
            (self._root / "selection.json").read_bytes(),
        )) != self._selection:
            raise CheckpointConflictError("raw canonical selection changed")
        values = []
        identities: set[str] = set()
        previous = None
        for index in range(len(files)):
            raw = (self._root / f"{index:08d}.evidence").read_bytes()
            row = _RawCanonicalRow.model_validate(strict_json_loads(raw))
            if rfc8785.dumps(row.model_dump(mode="json")) != raw:
                raise CheckpointConflictError("raw canonical row differs from its original normalized bytes")
            if row.sequence != index or row.parent_sha256 != previous or row.selection != self._selection:
                raise CheckpointConflictError("raw canonical journal differs from original selection/chain")
            record, identity = validated_evidence_identity(parse_evidence(row.record))
            if row.delivery.run_id != self._selection.run_id or record.evidence_id in identities:
                raise CheckpointConflictError("raw canonical identity was repeated or changed")
            identities.add(record.evidence_id)
            values.append((identity, AcceptedEvidence(record, row.delivery)))
            previous = sha256(raw).hexdigest()
        return values, previous

    @property
    def accepted(self) -> tuple[AcceptedEvidence, ...]:
        with exclusive_checkpoint_directory(self._root):
            values, _ = self._read()
            return tuple(value for _, value in values)

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        # A cancelled await may leave original storage work unsettled. The
        # separately reserved ingestion journal prevents its blind redispatch.
        if self._read_only:
            raise CheckpointConflictError("read-only raw owner cannot register evidence")
        return await asyncio.to_thread(self._register, accepted, identity)

    def _register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        if self._read_only:
            raise CheckpointConflictError("read-only raw owner cannot register evidence")
        record, computed = validated_evidence_identity(accepted.record)
        delivery = EvidenceDelivery.model_validate(accepted.delivery)
        if computed != identity or delivery.run_id != self._selection.run_id:
            raise CheckpointConflictError("raw canonical registration differs from original run/content")
        with exclusive_checkpoint_directory(self._root):
            values, previous = self._read()
            for prior_identity, original in values:
                if original.record.evidence_id == record.evidence_id:
                    return EvidenceRegistration(
                        "duplicate" if prior_identity == identity else "conflict", original,
                    )
            original = AcceptedEvidence(record, delivery)
            row = _RawCanonicalRow(
                schema_id="owned_raw_canonical_row", schema_version="1.0.0",
                sequence=len(values), parent_sha256=previous, selection=self._selection,
                record=dump_evidence(record), delivery=delivery,
            )
            self._publish(f"{len(values):08d}.evidence", rfc8785.dumps(row.model_dump(mode="json")))
            return EvidenceRegistration("accepted", original)

    def resolve_selection(self, key: RawSelectionKey) -> OwnedEvidenceSelection | None:
        selected = RawSelectionKey.model_validate(key)
        if selected != self._selection:
            return None
        return OwnedEvidenceSelection(
            selected, tuple(rfc8785.dumps(dump_evidence(value.record)) for value in self.accepted),
        )
