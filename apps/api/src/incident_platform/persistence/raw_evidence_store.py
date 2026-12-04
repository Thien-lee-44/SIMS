"""Save raw evidence for one run so a new process can read it.

The store checks the rows it saved. A saved export or source receipt
does not count as evidence intake."""

import asyncio
from pathlib import Path

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.files import write_new_file
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.raw_evidence import (
    RawSelectionKey,
    SelectedEvidence,
)
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.experiments.storage.batch_export import _export_files
from incident_platform.experiments.storage.paired_checkpoints import (
    CheckpointConflictError,
    exclusive_checkpoint_directory,
)
from incident_platform.experiments.storage.run_records import Sha256Hex
from incident_platform.inference.model import NonNegativeInt
from incident_platform.ingestion.service import (
    REGISTRATION_ACCEPTED,
    REGISTRATION_CONFLICT,
    REGISTRATION_DUPLICATE,
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceRegistration,
    validated_evidence_identity,
)


class _SavedEvidenceRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    sequence: NonNegativeInt
    parent_sha256: Sha256Hex | None
    selection: RawSelectionKey
    record: dict[str, JsonValue]
    delivery: EvidenceDelivery

    @model_validator(mode="before")
    @classmethod
    def _check_record_values(cls, value: object) -> object:
        # Check the object before validation can hide extra fields.
        copy_source_values(value)
        return value


class RawEvidenceFileStore:
    """Write evidence at intake and check the saved records on every read."""

    def __init__(self, authority_directory: Path, selection: RawSelectionKey, *, create: bool = True) -> None:
        self._root = authority_directory.absolute()
        self._selection = RawSelectionKey.model_validate(selection)
        if type(create) is not bool:
            raise TypeError("raw authority creation mode must be an explicit boolean")
        self._read_only = not create
        if any(parent.is_symlink() for parent in (self._root, *self._root.parents)):
            raise CheckpointConflictError("The evidence storage path contains a symbolic link.")
        if create:
            self._root.mkdir(parents=True, exist_ok=True)
        elif not self._root.is_dir() or not (self._root / "selection.json").is_file():
            raise CheckpointConflictError("The evidence store for this run is missing.")
        with exclusive_checkpoint_directory(self._root):
            header = self._root / "selection.json"
            if header.exists():
                if RawSelectionKey.model_validate(strict_json_loads(header.read_bytes())) != self._selection:
                    raise CheckpointConflictError("The evidence store belongs to another selection.")
            else:
                if not create:
                    raise CheckpointConflictError("The saved evidence selection is missing.")
                if _export_files(self._root) != {".coordinator.lock"}:
                    raise CheckpointConflictError("The evidence folder has files but no saved selection.")
                self._publish("selection.json", write_stable_json(self._selection.model_dump(mode="json")))
            self._read()

    def _publish(self, name: str, raw: bytes) -> None:
        target = self._root / name
        temporary = self._root / (name + ".writing")
        if target.exists():
            raise CheckpointConflictError("A record already exists at this position.")
        write_new_file(temporary, raw)
        temporary.rename(target)

    def _read(self) -> tuple[list[tuple[str, AcceptedEvidence]], str | None]:
        files = _export_files(self._root) - {".coordinator.lock", "selection.json"}
        if files != {f"{index:08d}.evidence" for index in range(len(files))}:
            raise CheckpointConflictError("The saved evidence has a missing row or an unfinished write.")
        if RawSelectionKey.model_validate(strict_json_loads(
            (self._root / "selection.json").read_bytes(),
        )) != self._selection:
            raise CheckpointConflictError("The saved evidence selection changed.")
        values = []
        identities: set[str] = set()
        previous = None
        for index in range(len(files)):
            raw = (self._root / f"{index:08d}.evidence").read_bytes()
            row = _SavedEvidenceRow.model_validate(strict_json_loads(raw))
            if write_stable_json(row.model_dump(mode="json")) != raw:
                raise CheckpointConflictError("A saved row differs from the bytes written at intake.")
            if row.sequence != index or row.parent_sha256 != previous or row.selection != self._selection:
                raise CheckpointConflictError("A row broke the source checks for the selection, order or parent digest.")
            record, identity = validated_evidence_identity(parse_evidence(row.record))
            if row.delivery.run_id != self._selection.run_id or record.evidence_id in identities:
                raise CheckpointConflictError("The saved evidence ID is repeated or the row belongs to another run.")
            identities.add(record.evidence_id)
            values.append((identity, AcceptedEvidence(record, row.delivery)))
            previous = hash_bytes(raw)
        return values, previous

    @property
    def accepted(self) -> tuple[AcceptedEvidence, ...]:
        with exclusive_checkpoint_directory(self._root):
            values, _ = self._read()
            return tuple(value for _, value in values)

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        # The write can finish after cancellation. The delivery log prevents a repeat.
        if self._read_only:
            raise CheckpointConflictError("The evidence store was opened for reading.")
        return await asyncio.to_thread(self._register, accepted, identity)

    def _register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        if self._read_only:
            raise CheckpointConflictError("The evidence store was opened for reading.")
        record, computed = validated_evidence_identity(accepted.record)
        delivery = EvidenceDelivery.model_validate(accepted.delivery)
        if computed != identity or delivery.run_id != self._selection.run_id:
            raise CheckpointConflictError("The evidence does not match the run or the supplied comparison value.")
        with exclusive_checkpoint_directory(self._root):
            values, previous = self._read()
            for prior_identity, original in values:
                if original.record.evidence_id == record.evidence_id:
                    return EvidenceRegistration(
                        REGISTRATION_DUPLICATE if prior_identity == identity else REGISTRATION_CONFLICT, original,
                    )
            original = AcceptedEvidence(record, delivery)
            row = _SavedEvidenceRow(
                sequence=len(values), parent_sha256=previous, selection=self._selection,
                record=dump_evidence(record), delivery=delivery,
            )
            self._publish(f"{len(values):08d}.evidence", write_stable_json(row.model_dump(mode="json")))
            return EvidenceRegistration(REGISTRATION_ACCEPTED, original)

    def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence | None:
        selected = RawSelectionKey.model_validate(key)
        if selected != self._selection:
            return None
        return SelectedEvidence(
            selected, tuple(write_stable_json(dump_evidence(value.record)) for value in self.accepted),
        )
