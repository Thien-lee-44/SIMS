"""Private application-owned source journal, separate from exported receipts.

Recovery requires this installed authority AND the original canonical evidence
owner. It never submits ingestion, retrieves DT again, or promotes imported JSON
to permission. Unsettled operations remain blocked. As with the native file
checkpoint owner this supports process restart, not hostile-storage protection
or a claim of power-loss durability.
"""

import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import rfc8785
from pydantic import BaseModel, ConfigDict, JsonValue, StrictInt, TypeAdapter, model_validator

from incident_platform.contracts.raw_evidence import (
    Digest,
    RawEvidenceOwner,
    RawEvidenceScope,
    RawSourceError,
    canonical_raw_document,
    raw_documents_equal,
)
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.dev30_source_binding import Dev30SourceBinding
from incident_platform.experiments.dev30_source_ingestion import (
    Dev30CaseIngestion,
    accepted_evidence_bytes,
)
from incident_platform.experiments.dev30_source_observations import (
    Dev30ObservedSources,
    Dev30SourceReadReceipt,
    _install_state_observed_sources,
    install_raw_observed_sources,
    install_state_observed_sources,
)
from incident_platform.experiments.export import _export_files
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError, exclusive_checkpoint_directory
from incident_platform.experiments.source_tool_model import source_tool_operation
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.scheduler import EvidenceSink, EvidenceSubmission, SubmissionResult


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    schema_id: Literal["owned_dev30_source_event"] = "owned_dev30_source_event"
    schema_version: Literal["1.0.0"] = "1.0.0"
    sequence: StrictInt
    parent_sha256: Digest | None
    operation: Literal["bind", "submit", "ack", "read", "result", "deliver"]
    payload: dict[str, JsonValue]

    @model_validator(mode="before")
    @classmethod
    def _original_attributes(cls, value: object) -> object:
        # Check attributes/cycles without converting JSON arrays to tuples.
        source_snapshot(value)
        return value


def _event_bytes(event: _Event) -> bytes:
    checked = _Event.model_validate(event)
    return rfc8785.dumps(checked.model_dump(mode="json"))


class _NeverSubmit:
    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        raise RawSourceError("DEV30_RECOVERY_REPLAY_DENIED", "recovery never repeats original ingestion")


def _never_allocate() -> str:
    raise RawSourceError("DEV30_RECOVERY_REPLAY_DENIED", "verification cannot allocate another source read identity")


def _json(value: object) -> dict[str, JsonValue]:
    return TypeAdapter(dict[str, JsonValue]).validate_python(value)


def _identity(context: RunContext) -> tuple[str, str, str, int | None]:
    return context.run_id, context.trace_id, context.incident_id, context.state_version


@contextmanager
def _read_only_source_snapshot(root: Path) -> Iterator[dict[str, bytes]]:
    """Read an unchanged original namespace without creating a reader lock."""
    def snapshot() -> dict[str, bytes]:
        names = _export_files(root)
        if ".coordinator.lock" in names:
            raise CheckpointConflictError("checkpoint namespace has an active or uncertain writer")
        content = {name: (root / name).read_bytes() for name in names}
        if _export_files(root) != names:
            raise CheckpointConflictError("source checkpoint namespace changed while reading")
        return content

    original = snapshot()
    yield original
    if snapshot() != original:
        raise CheckpointConflictError("source checkpoint bytes changed while reading")


class OwnedDev30SourceCheckpoint:
    """Explicit private ownership port; no artifact-directory recovery fallback."""

    def __init__(self, *, authority_directory: Path, artifact_directory: Path,
                 binding: Dev30SourceBinding, ingestion_context: RunContext,
                 create: bool = True) -> None:
        self.authority_directory = authority_directory.absolute()
        self.artifact_directory = artifact_directory.absolute()
        authority, artifact = self.authority_directory.resolve(), self.artifact_directory.resolve()
        if authority == artifact or authority in artifact.parents or artifact in authority.parents:
            raise RawSourceError("DEV30_CHECKPOINT_NAMESPACE", "private source authority must be separate from artifacts")
        for directory in (self.authority_directory, self.artifact_directory):
            if any(parent.is_symlink() for parent in (directory, *directory.parents)):
                raise RawSourceError("DEV30_CHECKPOINT_NAMESPACE", "source checkpoint paths cannot contain symbolic links")
        binding._recheck()
        self.binding = binding
        self.ingestion_context = RunContext.model_validate(ingestion_context)
        if type(create) is not bool:
            raise TypeError("source authority creation mode must be an explicit boolean")
        self._read_only = not create
        if create:
            self.authority_directory.mkdir(parents=True, exist_ok=True)
            self.artifact_directory.mkdir(parents=True, exist_ok=True)
        elif not self.authority_directory.is_dir() or not self.artifact_directory.is_dir():
            raise RawSourceError("DEV30_OWNER_UNAVAILABLE", "original source checkpoint directories are unavailable")
        self._events, self._head = self._read_original()
        self._capture: Dev30CaseIngestion | None = None
        if self._events:
            self._verify_binding(self._events[0].payload)
        elif not create:
            raise RawSourceError("DEV30_OWNER_UNAVAILABLE", "original source journal is unavailable")

    def _binding(self) -> dict[str, JsonValue]:
        return _json({"case_id": self.binding.case_id, "dt_mode": self.binding.dt_mode,
            "scenario_id": self.binding.scenario_id, "scenario_version": self.binding.scenario_version,
            "source_profile_sha256": self.binding.source_profile_sha256,
            "replay_origin": self.binding.replay_origin,
            "ingestion_context": self.ingestion_context.model_dump(mode="json")})

    def _verify_binding(self, payload: dict[str, JsonValue]) -> None:
        expected = self._binding()
        if set(payload) != {*expected, "expected_sha256"} or any(payload[key] != value for key, value in expected.items()):
            raise RawSourceError("DEV30_CHECKPOINT_BINDING", "private source journal belongs to another original run/case")
        TypeAdapter(tuple[Digest, ...]).validate_python(payload["expected_sha256"])

    def _read_original(self) -> tuple[list[_Event], str | None]:
        if self._read_only:
            with _read_only_source_snapshot(self.authority_directory) as content:
                return self._read(content)
        with exclusive_checkpoint_directory(self.authority_directory):
            return self._read()

    def _read(self, content: dict[str, bytes] | None = None) -> tuple[list[_Event], str | None]:
        files = set(content) if content is not None else _export_files(self.authority_directory)
        names = sorted(path for path in files if path != ".coordinator.lock")
        events: list[_Event] = []
        head: str | None = None
        for sequence, name in enumerate(names):
            if name != f"{sequence:08d}.event":
                raise RawSourceError("DEV30_CHECKPOINT_UNSETTLED", "source journal has a gap or uncertain publication")
            raw = content[name] if content is not None else (self.authority_directory / name).read_bytes()
            event = _Event.model_validate(strict_json_loads(raw))
            if event.sequence != sequence or event.parent_sha256 != head or _event_bytes(event) != raw:
                raise RawSourceError("DEV30_CHECKPOINT_INTEGRITY", "source journal sequence or original bytes changed")
            events.append(event)
            head = hashlib.sha256(raw).hexdigest()
        self._validate(events)
        return events, head

    def _validate(self, events: list[_Event]) -> None:
        """Validate every transition, including events unrelated to this basis."""
        next_submission = 0
        submitted: int | None = None
        active_read: str | None = None
        result = False
        seen: set[str] = set()
        for index, event in enumerate(events):
            data = event.payload
            if index == 0:
                if event.operation != "bind":
                    raise RawSourceError("DEV30_CHECKPOINT_INTEGRITY", "journal lacks original binding")
                self._verify_binding(data)
                continue
            valid = False
            if event.operation == "submit":
                valid = submitted is None and active_read is None and type(data.get("index")) is int and data.get("index") == next_submission and set(data) == {"index", "original_sha256"}
                if valid:
                    TypeAdapter(Digest).validate_python(data["original_sha256"])
                    submitted = next_submission
            elif event.operation == "ack":
                valid = submitted is not None and type(data.get("index")) is int and data.get("index") == submitted and set(data) == {"index", "status", "detail", "original"}
                valid = valid and data.get("status") in ("accepted", "duplicate", "rejected") and isinstance(data.get("detail"), dict)
                if valid:
                    next_submission += 1
                    submitted = None
            elif event.operation == "read":
                identity = data.get("receipt_id")
                valid = submitted is None and active_read is None and isinstance(identity, str) and identity not in seen and set(data) == {"receipt_id", "context", "basis", "resource_id", "operation"}
                if valid and isinstance(identity, str):
                    active_read, result = identity, False
                    seen.add(identity)
            elif event.operation == "result":
                receipt = Dev30SourceReadReceipt.model_validate(data)
                valid = active_read == receipt.receipt_id and not result
                if valid:
                    reserved = events[index - 1]
                    valid = reserved.operation == "read" and reserved.payload == _json({
                        "receipt_id": receipt.receipt_id, "context": receipt.context.model_dump(mode="json"),
                        "basis": receipt.basis.model_dump(mode="json"), "resource_id": receipt.observation.resource_id,
                        "operation": next((name for name in ("source.sop.evaluate", "source.sop.missing", "source.dt.retrieve")
                                           if source_tool_operation(name) == receipt.observation.operation), None)})
                    valid = valid and receipt.case_id == self.binding.case_id and receipt.dt_mode == self.binding.dt_mode and receipt.source_profile_sha256 == self.binding.source_profile_sha256
                result = valid
            elif event.operation == "deliver":
                valid = active_read is not None and result and data.get("receipt_id") == active_read and isinstance(data.get("action_id"), str) and set(data) == {"receipt_id", "action_id"}
                if valid:
                    active_read, result = None, False
            if not valid:
                raise RawSourceError("DEV30_CHECKPOINT_INTEGRITY", "source journal transition differs from original lifecycle")

    def _append(self, operation: Literal["bind", "submit", "ack", "read", "result", "deliver"], payload: dict[str, JsonValue]) -> None:
        if self._read_only:
            raise RawSourceError("DEV30_CHECKPOINT_READ_ONLY", "inspection cannot append original source operations")
        with exclusive_checkpoint_directory(self.authority_directory):
            events, head = self._read()
            if head != self._head:
                raise RawSourceError("DEV30_CHECKPOINT_STALE", "another source owner advanced the private journal")
            event = _Event(sequence=len(events), parent_sha256=head, operation=operation, payload=payload)
            self._validate([*events, event])
            raw = _event_bytes(event)
            target = self.authority_directory / f"{len(events):08d}.event"
            with target.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            self._events, self._head = [*events, event], hashlib.sha256(raw).hexdigest()

    def ingestion(self, context: RunContext, sink: EvidenceSink) -> Dev30CaseIngestion:
        if self._events or self._capture is not None or context != self.ingestion_context:
            raise RawSourceError("DEV30_INGESTION_UNSETTLED", "original ingestion may only be installed once; use verified recovery")
        self._capture = Dev30CaseIngestion(self.binding, context, sink, journal=self)
        return self._capture

    def bind_ingestion(self, binding: Dev30SourceBinding, context: RunContext, expected: tuple[bytes, ...]) -> None:
        if self._events or binding != self.binding or context != self.ingestion_context:
            raise RawSourceError("DEV30_CHECKPOINT_BINDING", "source journal cannot replace original ingestion")
        self._append("bind", self._binding() | {"expected_sha256": [hashlib.sha256(raw).hexdigest() for raw in expected]})

    def reserve_submission(self, index: int, original: bytes) -> None:
        self._append("submit", {"index": index, "original_sha256": hashlib.sha256(original).hexdigest()})

    def acknowledge_submission(self, index: int, result: SubmissionResult, original: AcceptedEvidence | None) -> None:
        self._append("ack", _json({"index": index, "status": result.status, "detail": result.detail,
            "original": strict_json_loads(accepted_evidence_bytes(original)) if original is not None else None}))

    def _settled_capture(self) -> Dev30CaseIngestion:
        events, head = self._read_original()
        if not events or head != self._head:
            raise RawSourceError("DEV30_CHECKPOINT_STALE", "original source journal is absent or changed")
        if events[-1].operation not in ("ack", "deliver"):
            raise RawSourceError("DEV30_CHECKPOINT_UNSETTLED", "original ingestion/read/delivery is not settled")
        capture = Dev30CaseIngestion(self.binding, self.ingestion_context, _NeverSubmit())
        expected = [hashlib.sha256(raw).hexdigest() for raw in capture._expected_bytes]
        if events[0].payload["expected_sha256"] != expected:
            raise RawSourceError("DEV30_CHECKPOINT_BINDING", "original pinned delivery bytes changed")
        outcomes = []
        for event in events:
            if event.operation == "submit":
                index = TypeAdapter(int).validate_python(event.payload["index"])
                if index >= len(expected) or event.payload["original_sha256"] != expected[index]:
                    raise RawSourceError("DEV30_CHECKPOINT_BINDING", "retained delivery differs from pinned original")
            elif event.operation == "ack":
                status_adapter: TypeAdapter[Literal["accepted", "duplicate", "rejected"]] = TypeAdapter(
                    # TypeAdapter accepts a type form, including this exact Literal schema.
                    cast(Any, Literal["accepted", "duplicate", "rejected"])
                )
                status = status_adapter.validate_python(event.payload["status"])
                detail = TypeAdapter(dict[str, object]).validate_python(event.payload["detail"])
                original = event.payload["original"]
                outcomes.append((SubmissionResult(status, detail), rfc8785.dumps(original) if original is not None else None))
        capture._restore_acknowledged(tuple(outcomes))
        return capture

    def verify_current(self) -> None:
        self.binding._recheck()
        _, head = self._read_original()
        if head != self._head:
            raise RawSourceError("DEV30_CHECKPOINT_STALE", "private source journal changed after installation")

    def reserve_read(self, receipt_id: str, context: RunContext, basis: CommonBasis, resource_id: str, operation: str) -> None:
        self._settled_capture()
        if (context.run_id, context.incident_id) != (self.ingestion_context.run_id, self.ingestion_context.incident_id):
            raise RawSourceError("DEV30_CHECKPOINT_BINDING", "source read belongs to another original run")
        self._append("read", _json({"receipt_id": receipt_id, "context": context.model_dump(mode="json"),
            "basis": basis.model_dump(mode="json"), "resource_id": resource_id, "operation": operation}))

    def record_read(self, receipt: Dev30SourceReadReceipt) -> None:
        self._append("result", receipt.model_dump(mode="json"))

    def deliver_read(self, receipt_id: str, action_id: str) -> None:
        self._append("deliver", {"receipt_id": receipt_id, "action_id": action_id})
        self._export_receipts((Dev30SourceReadReceipt.model_validate(self._events[-2].payload),))

    async def _restore(self, owner: Dev30ObservedSources) -> Dev30ObservedSources:
        receipts = tuple(Dev30SourceReadReceipt.model_validate(event.payload) for event in self._events if event.operation == "result")
        selected = tuple(receipt for receipt in receipts if _identity(receipt.context) == _identity(owner.context))
        await owner._restore_owned_receipts(selected)
        self.verify_current()
        self._export_receipts(selected)
        return owner

    def _export_receipts(self, selected: tuple[Dev30SourceReadReceipt, ...]) -> None:
        # Inspection verifies exact original exports; it cannot create them.
        if self._read_only:
            with _read_only_source_snapshot(self.artifact_directory) as content:
                for receipt in selected:
                    name = hashlib.sha256(receipt.receipt_id.encode()).hexdigest() + ".json"
                    if name not in content:
                        raise RawSourceError("DEV30_RECEIPT_EXPORT_UNAVAILABLE", "inspection cannot recreate a missing original export")
                    if content[name] != canonical_raw_document(receipt):
                        raise RawSourceError("DEV30_RECEIPT_EXPORT_CONFLICT", "retained receipt export changed")
            return
        with exclusive_checkpoint_directory(self.artifact_directory):
            for receipt in selected:
                name = hashlib.sha256(receipt.receipt_id.encode()).hexdigest() + ".json"
                path = self.artifact_directory / name
                raw = canonical_raw_document(receipt)
                if path.exists():
                    if path.read_bytes() != raw:
                        raise RawSourceError("DEV30_RECEIPT_EXPORT_CONFLICT", "retained receipt export changed")
                else:
                    with path.open("xb") as stream:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())

    async def recover_raw(self, *, context: RunContext, evidence: RawEvidenceOwner,
                          scope: RawEvidenceScope, new_id: Callable[[], str]) -> Dev30ObservedSources:
        capture = self._settled_capture()
        owner = await install_raw_observed_sources(binding=self.binding, context=context, ingestion=capture,
            evidence=evidence, scope=scope, new_id=new_id, checkpoint=self)
        return await self._restore(owner)

    async def recover_state(self, *, context: RunContext, store: PostgresStore,
                            new_id: Callable[[], str]) -> Dev30ObservedSources:
        capture = self._settled_capture()
        owner = await install_state_observed_sources(binding=self.binding, context=context, ingestion=capture,
            store=store, new_id=new_id, checkpoint=self)
        return await self._restore(owner)

    async def verify_original_receipts(
        self, receipts: tuple[Dev30SourceReadReceipt, ...], *, store: PostgresStore | None = None,
        evidence: RawEvidenceOwner | None = None, raw_scope: RawEvidenceScope | None = None,
    ) -> None:
        """Verify historical original observations; return no current read capability.

        The complete supplied inventory must equal the private delivered journal,
        including earlier role bases. Historical State is resolved from its real
        canonical owner; a later terminal commit does not rewrite earlier reads.
        Partial/uncertain ingestion is not a source-ready verification result.
        """
        capture = self._settled_capture()
        originals = tuple(Dev30SourceReadReceipt.model_validate(event.payload)
                          for event in self._events if event.operation == "result")
        if tuple(canonical_raw_document(value) for value in receipts) != tuple(
            canonical_raw_document(value) for value in originals
        ):
            raise RawSourceError("DEV30_READ_UNOWNED", "archive differs from the complete original delivered source inventory")
        if (store is None) == (evidence is None):
            raise RawSourceError("DEV30_RECOVERY_CONFLICT", "verification requires exactly one canonical representation owner")
        if not originals:
            # No receipt asserts a State basis. Complete ingestion is checked
            # above; native failure/terminal ownership is verified separately.
            if evidence is not None:
                if raw_scope is None:
                    raise RawSourceError("DEV30_RECOVERY_CONFLICT", "empty raw source inventory needs its explicit original scope")
                await install_raw_observed_sources(binding=self.binding, context=self.ingestion_context,
                    ingestion=capture, evidence=evidence, scope=raw_scope, new_id=_never_allocate, checkpoint=self)
            elif store is not None:
                for expected in capture.expected_evidence:
                    actual = await store.evidence(self.ingestion_context.run_id, expected.record.evidence_id)
                    if actual is None or accepted_evidence_bytes(actual) != accepted_evidence_bytes(expected):
                        raise RawSourceError("DEV30_EVIDENCE_MISMATCH", "canonical evidence differs from original ingestion")
            self.verify_current()
            return
        groups: dict[tuple[str, str, str, int | None], list[Dev30SourceReadReceipt]] = {}
        for receipt in originals:
            groups.setdefault(_identity(receipt.context), []).append(receipt)
        for selected in groups.values():
            first = selected[0]
            if isinstance(first.basis, BoundRawBasis):
                if evidence is None or store is not None or (raw_scope is not None and not raw_documents_equal(raw_scope, first.basis.scope)):
                    raise RawSourceError("DEV30_RECOVERY_CONFLICT", "raw historical receipts require their original canonical raw owner")
                owner = await install_raw_observed_sources(binding=self.binding, context=first.context,
                    ingestion=capture, evidence=evidence, scope=first.basis.scope,
                    new_id=_never_allocate, checkpoint=self)
            else:
                if store is None or evidence is not None or raw_scope is not None:
                    raise RawSourceError("DEV30_RECOVERY_CONFLICT", "State historical receipts require their original canonical State owner")
                owner = await _install_state_observed_sources(binding=self.binding, context=first.context,
                    ingestion=capture, store=store, new_id=_never_allocate, checkpoint=self,
                    historical_basis=first.basis.state)
            await owner._restore_owned_receipts(tuple(selected))
        self.verify_current()

    async def verify_failed_receipts(self, receipts: tuple[Dev30SourceReadReceipt, ...]) -> None:
        """Inspect an original failed prefix without granting settled/source-ready status.

        The independent native attempt owner must first authenticate the failed
        outcome. A produced result can survive before delivery/publication; an
        exported failed prefix cannot invent, skip, reorder or alter such reads.
        This path deliberately leaves pending reservations and rejected ingestion
        untouched and must never be used to resume or accept reasoning output.
        """
        self.verify_current()
        originals = tuple(Dev30SourceReadReceipt.model_validate(event.payload)
                          for event in self._events if event.operation == "result")
        if len(receipts) > len(originals) or tuple(canonical_raw_document(value) for value in receipts) != tuple(
            canonical_raw_document(value) for value in originals[:len(receipts)]
        ):
            raise RawSourceError("DEV30_READ_UNOWNED", "failed archive differs from its original produced source prefix")
        self.verify_current()
