"""Record source requests and replies so a run can recover saved work."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, JsonValue, StrictInt, TypeAdapter, model_validator

from incident_platform.common.content_hash import hash_bytes, saved_content_hasher
from incident_platform.common.files import write_new_file
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.raw_evidence import (
    EVIDENCE_DELIVERY_UNCONFIRMED,
    SOURCE_EVIDENCE_MISMATCH,
    SOURCE_READ_NOT_SAVED,
    SOURCE_RECOVERY_MISMATCH,
    Digest,
    RawEvidenceReader,
    RawEvidenceScope,
    RawSourceError,
    raw_documents_equal,
    raw_record_json_bytes,
)
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.sources.case_sources import CaseSources
from incident_platform.experiments.sources.ingestion import (
    CaseEvidenceIngestion,
    accepted_evidence_bytes,
)
from incident_platform.experiments.sources.source_reads import (
    CaseSourceRead,
    CaseSourceReader,
    _install_state_observed_sources,
    install_raw_observed_sources,
    install_state_observed_sources,
)
from incident_platform.experiments.storage.batch_export import _export_files
from incident_platform.experiments.storage.paired_checkpoints import (
    CheckpointConflictError,
    exclusive_checkpoint_directory,
)
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.output.reference_output import CommonBasis, RawEvidenceScopeBasis
from incident_platform.persistence.errors import SOURCE_LOG_MISSING
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSender,
    EvidenceSubmission,
    SubmissionResult,
)
from incident_platform.tools.source_contracts import source_tool_operation


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    schema_id: Literal["case_source_event"] = "case_source_event"
    sequence: StrictInt
    parent_sha256: Digest | None
    operation: Literal["bind", "submit", "ack", "read", "result", "deliver"]
    payload: dict[str, JsonValue]

    @model_validator(mode="before")
    @classmethod
    def _original_attributes(cls, value: object) -> object:
        # Check attributes/cycles without converting JSON arrays to tuples.
        copy_source_values(value)
        return value


def _event_bytes(event: _Event) -> bytes:
    checked = _Event.model_validate(event)
    return write_stable_json(checked.model_dump(mode="json"))


class _NeverSubmit:
    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        raise RawSourceError("SOURCE_RECOVERY_READ_ONLY", "recovery never repeats original ingestion")


def _never_allocate() -> str:
    raise RawSourceError("SOURCE_RECOVERY_READ_ONLY", "verification cannot allocate another source read identity")


def _json(value: object) -> dict[str, JsonValue]:
    return TypeAdapter(dict[str, JsonValue]).validate_python(value)


def _identity(context: RunContext) -> tuple[str, str, str, int | None]:
    return context.run_id, context.trace_id, context.incident_id, context.state_version


@contextmanager
def read_unchanged_source_files(root: Path) -> Iterator[dict[str, bytes]]:
    """Read an unchanged original namespace without creating a reader lock."""
    def read_source_files() -> dict[str, bytes]:
        names = _export_files(root)
        if ".coordinator.lock" in names:
            raise CheckpointConflictError("checkpoint namespace has an active or uncertain writer")
        content = {name: (root / name).read_bytes() for name in names}
        if _export_files(root) != names:
            raise CheckpointConflictError("source checkpoint namespace changed while reading")
        return content

    original = read_source_files()
    yield original
    if read_source_files() != original:
        raise CheckpointConflictError("source checkpoint bytes changed while reading")


class CaseSourceLog:
    """Read and write through the installed source record store. Recover from that store."""

    def __init__(self, *, authority_directory: Path, artifact_directory: Path,
                 binding: CaseSources, ingestion_context: RunContext,
                 create: bool = True) -> None:
        self.authority_directory = authority_directory.absolute()
        self.artifact_directory = artifact_directory.absolute()
        authority, artifact = self.authority_directory.resolve(), self.artifact_directory.resolve()
        if authority == artifact or authority in artifact.parents or artifact in authority.parents:
            raise RawSourceError("SOURCE_LOG_PATH_INVALID", "private source authority must be separate from artifacts")
        for directory in (self.authority_directory, self.artifact_directory):
            if any(parent.is_symlink() for parent in (directory, *directory.parents)):
                raise RawSourceError("SOURCE_LOG_PATH_INVALID", "source checkpoint paths cannot contain symbolic links")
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
            raise RawSourceError(SOURCE_LOG_MISSING, "original source checkpoint directories are unavailable")
        self._events, self._head = self._read_original()
        if self._events:
            self._verify_binding(self._events[0].payload)
        elif not create:
            raise RawSourceError(SOURCE_LOG_MISSING, "original source log is unavailable")
        self._event_hashes = (
            tuple(saved_content_hasher.start(_event_bytes(event)).digest() for event in self._events)
            if create
            else ()
        )

    def _binding(self) -> dict[str, JsonValue]:
        return _json({"case_id": self.binding.case_id, "dt_mode": self.binding.dt_mode,
            "scenario_id": self.binding.scenario_id, "scenario_input_id": self.binding.scenario_input_id,
            "source_profile_sha256": self.binding.source_profile_sha256,
            "replay_origin": self.binding.replay_origin,
            "ingestion_context": self.ingestion_context.model_dump(mode="json")})

    def _verify_binding(self, payload: dict[str, JsonValue]) -> None:
        expected = self._binding()
        if set(payload) != {*expected, "expected_sha256"} or any(payload[key] != value for key, value in expected.items()):
            raise RawSourceError("SOURCE_LOG_SCOPE_MISMATCH", "private source log belongs to another original run/case")
        TypeAdapter(tuple[Digest, ...]).validate_python(payload["expected_sha256"])

    def _read_original(self) -> tuple[list[_Event], str | None]:
        if self._read_only:
            with read_unchanged_source_files(self.authority_directory) as content:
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
                raise RawSourceError("SOURCE_LOG_INCOMPLETE", "source log has a gap or uncertain publication")
            raw = content[name] if content is not None else (self.authority_directory / name).read_bytes()
            event = _Event.model_validate(strict_json_loads(raw))
            if event.sequence != sequence or event.parent_sha256 != head or _event_bytes(event) != raw:
                raise RawSourceError("SOURCE_LOG_DAMAGED", "source log sequence or original bytes changed")
            events.append(event)
            head = hash_bytes(raw)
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
                    raise RawSourceError("SOURCE_LOG_DAMAGED", "the source log has no saved input link")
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
                valid = valid and data.get("status") in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE, SUBMISSION_REJECTED) and isinstance(data.get("detail"), dict)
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
                receipt = CaseSourceRead.model_validate(data)
                valid = active_read == receipt.receipt_id and not result
                if valid:
                    reserved = events[index - 1]
                    valid = reserved.operation == "read" and reserved.payload == _json({
                        "receipt_id": receipt.receipt_id, "context": receipt.context.model_dump(mode="json"),
                        "basis": receipt.basis.model_dump(mode="json"), "resource_id": receipt.observation.resource_id,
                        "operation": next((name for name in (SOP_CHECK_TOOL, SOP_MISSING_FACTS_TOOL, DIGITAL_TWIN_SOURCE_TOOL)
                                           if source_tool_operation(name) == receipt.observation.operation), None)})
                    valid = valid and receipt.case_id == self.binding.case_id and receipt.dt_mode == self.binding.dt_mode and receipt.source_profile_sha256 == self.binding.source_profile_sha256
                result = valid
            elif event.operation == "deliver":
                valid = active_read is not None and result and data.get("receipt_id") == active_read and isinstance(data.get("action_id"), str) and set(data) == {"receipt_id", "action_id"}
                if valid:
                    active_read, result = None, False
            if not valid:
                raise RawSourceError("SOURCE_LOG_DAMAGED", "source log transition differs from original lifecycle")

    def _append(self, operation: Literal["bind", "submit", "ack", "read", "result", "deliver"], payload: dict[str, JsonValue]) -> None:
        if self._read_only:
            raise RawSourceError("SOURCE_LOG_READ_ONLY", "inspection cannot append original source operations")
        with exclusive_checkpoint_directory(self.authority_directory):
            events, head = self._read()
            if head != self._head:
                raise RawSourceError("SOURCE_LOG_CHANGED", "Another source reader added a record to the read history.")
            event = _Event(sequence=len(events), parent_sha256=head, operation=operation, payload=payload)
            self._validate([*events, event])
            raw = _event_bytes(event)
            target = self.authority_directory / f"{len(events):08d}.event"
            write_new_file(target, raw)
            digest = saved_content_hasher.start(raw)
            self._event_hashes += (digest.digest(),)
            self._events, self._head = [*events, event], digest.hexdigest()

    def ingestion(self, context: RunContext, sender: EvidenceSender) -> CaseEvidenceIngestion:
        if self._events or context != self.ingestion_context:
            raise RawSourceError(EVIDENCE_DELIVERY_UNCONFIRMED, "original ingestion may only be installed once; use verified recovery")
        # A successful setup saves a bind event. The caller supplies the evidence intake service.
        return CaseEvidenceIngestion(self.binding, context, sender, ingestion_log=self)

    def bind_ingestion(self, binding: CaseSources, context: RunContext, expected: tuple[bytes, ...]) -> None:
        if self._events or binding != self.binding or context != self.ingestion_context:
            raise RawSourceError("SOURCE_LOG_SCOPE_MISMATCH", "source log cannot replace original ingestion")
        self._append("bind", self._binding() | {"expected_sha256": [hash_bytes(raw) for raw in expected]})

    def reserve_submission(self, index: int, original: bytes) -> None:
        self._append("submit", {"index": index, "original_sha256": hash_bytes(original)})

    def acknowledge_submission(self, index: int, result: SubmissionResult, original: AcceptedEvidence | None) -> None:
        self._append("ack", _json({"index": index, "status": result.status, "detail": result.detail,
            "original": strict_json_loads(accepted_evidence_bytes(original)) if original is not None else None}))

    def _read_saved_ingestion(self) -> CaseEvidenceIngestion:
        events, head = self._read_original()
        if not events or head != self._head:
            raise RawSourceError("SOURCE_LOG_CHANGED", "original source log is absent or changed")
        if events[-1].operation not in ("ack", "deliver"):
            raise RawSourceError("SOURCE_LOG_INCOMPLETE", "original ingestion/read/delivery is not settled")
        ingestion = CaseEvidenceIngestion(self.binding, self.ingestion_context, _NeverSubmit())
        expected = [hash_bytes(raw) for raw in ingestion._expected_bytes]
        if events[0].payload["expected_sha256"] != expected:
            raise RawSourceError("SOURCE_LOG_SCOPE_MISMATCH", "original pinned delivery bytes changed")
        outcomes = []
        for event in events:
            if event.operation == "submit":
                index = TypeAdapter(int).validate_python(event.payload["index"])
                if index >= len(expected) or event.payload["original_sha256"] != expected[index]:
                    raise RawSourceError("SOURCE_LOG_SCOPE_MISMATCH", "saved delivery differs from pinned original")
            elif event.operation == "ack":
                status_adapter: TypeAdapter[Literal["accepted", "duplicate", "rejected"]] = TypeAdapter(
                    # TypeAdapter accepts a type form, including this exact Literal schema.
                    cast(Any, Literal["accepted", "duplicate", "rejected"])
                )
                status = status_adapter.validate_python(event.payload["status"])
                detail = TypeAdapter(dict[str, object]).validate_python(event.payload["detail"])
                original = event.payload["original"]
                outcomes.append((SubmissionResult(status, detail), write_stable_json(original) if original is not None else None))
        ingestion._restore_acknowledged(tuple(outcomes))
        return ingestion

    def _read_current_head(self) -> str | None:
        if self._read_only:
            return self._read_original()[1]
        with exclusive_checkpoint_directory(self.authority_directory):
            names = _export_files(self.authority_directory)
            names.discard(".coordinator.lock")
            checked_hashes = self._event_hashes
            if not checked_hashes or len(names) != len(checked_hashes):
                return self._read()[1]

            binding_bytes = b""
            for sequence, checked_hash in enumerate(checked_hashes):
                name = f"{sequence:08d}.event"
                if name not in names:
                    return self._read()[1]
                raw = (self.authority_directory / name).read_bytes()
                if saved_content_hasher.start(raw).digest() != checked_hash:
                    return self._read()[1]
                if sequence == 0:
                    binding_bytes = raw

            # The events are unchanged. Check that the source reader still matches them.
            binding_event = _Event.model_validate(strict_json_loads(binding_bytes))
            self._verify_binding(binding_event.payload)
            return checked_hashes[-1].hex()

    def verify_current(self) -> None:
        self.binding._recheck()
        head = self._read_current_head()
        if head != self._head:
            raise RawSourceError("SOURCE_LOG_CHANGED", "The source read history changed after it was opened.")

    def reserve_read(self, receipt_id: str, context: RunContext, basis: CommonBasis, resource_id: str, operation: str) -> None:
        self._read_saved_ingestion()
        if (context.run_id, context.incident_id) != (self.ingestion_context.run_id, self.ingestion_context.incident_id):
            raise RawSourceError("SOURCE_LOG_SCOPE_MISMATCH", "source read belongs to another original run")
        self._append("read", _json({"receipt_id": receipt_id, "context": context.model_dump(mode="json"),
            "basis": basis.model_dump(mode="json"), "resource_id": resource_id, "operation": operation}))

    def record_read(self, receipt: CaseSourceRead) -> None:
        self._append("result", receipt.model_dump(mode="json"))

    def deliver_read(self, receipt_id: str, action_id: str) -> None:
        self._append("deliver", {"receipt_id": receipt_id, "action_id": action_id})
        self._export_receipts((CaseSourceRead.model_validate(self._events[-2].payload),))

    async def _restore(self, reader: CaseSourceReader) -> CaseSourceReader:
        receipts = tuple(CaseSourceRead.model_validate(event.payload) for event in self._events if event.operation == "result")
        selected = tuple(receipt for receipt in receipts if _identity(receipt.context) == _identity(reader.context))
        await reader._restore_saved_reads(selected)
        self.verify_current()
        self._export_receipts(selected)
        return reader

    def _export_receipts(self, selected: tuple[CaseSourceRead, ...]) -> None:
        # Inspection verifies exact original exports; it cannot create them.
        if self._read_only:
            with read_unchanged_source_files(self.artifact_directory) as content:
                for receipt in selected:
                    name = hash_bytes(receipt.receipt_id.encode()) + ".json"
                    if name not in content:
                        raise RawSourceError("SOURCE_RECEIPT_MISSING", "inspection cannot recreate a missing original export")
                    if content[name] != raw_record_json_bytes(receipt):
                        raise RawSourceError("SOURCE_RECEIPT_CHANGED", "saved receipt export changed")
            return
        with exclusive_checkpoint_directory(self.artifact_directory):
            for receipt in selected:
                name = hash_bytes(receipt.receipt_id.encode()) + ".json"
                path = self.artifact_directory / name
                raw = raw_record_json_bytes(receipt)
                if path.exists():
                    if path.read_bytes() != raw:
                        raise RawSourceError("SOURCE_RECEIPT_CHANGED", "saved receipt export changed")
                else:
                    write_new_file(path, raw)

    async def recover_raw(self, *, context: RunContext, evidence: RawEvidenceReader,
                          scope: RawEvidenceScope, new_id: Callable[[], str]) -> CaseSourceReader:
        ingestion = self._read_saved_ingestion()
        reader = await install_raw_observed_sources(binding=self.binding, context=context, ingestion=ingestion,
            evidence=evidence, scope=scope, new_id=new_id, checkpoint=self)
        return await self._restore(reader)

    async def recover_state(self, *, context: RunContext, store: PostgresStore,
                            new_id: Callable[[], str]) -> CaseSourceReader:
        ingestion = self._read_saved_ingestion()
        reader = await install_state_observed_sources(binding=self.binding, context=context, ingestion=ingestion,
            store=store, new_id=new_id, checkpoint=self)
        return await self._restore(reader)

    async def verify_original_receipts(
        self, receipts: tuple[CaseSourceRead, ...], *, store: PostgresStore | None = None,
        evidence: RawEvidenceReader | None = None, raw_scope: RawEvidenceScope | None = None,
    ) -> None:
        """Verify historical original observations; return no current read capability.

        The complete supplied inventory must equal the internal log of delivered reports,
        including earlier role bases. Historical State is resolved from its real
        state store. A later completion does not rewrite earlier reads.
        Partial/uncertain ingestion is not a source-ready verification result.
        """
        ingestion = self._read_saved_ingestion()
        originals = tuple(CaseSourceRead.model_validate(event.payload)
                          for event in self._events if event.operation == "result")
        if tuple(raw_record_json_bytes(value) for value in receipts) != tuple(
            raw_record_json_bytes(value) for value in originals
        ):
            raise RawSourceError(SOURCE_READ_NOT_SAVED, "archive differs from the complete original delivered source inventory")
        if (store is None) == (evidence is None):
            raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "Verification requires exactly one original input reader.")
        if not originals:
            # No receipt asserts a State basis. Complete ingestion is checked
            # above; the original failure or completion record is checked separately.
            if evidence is not None:
                if raw_scope is None:
                    raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "empty raw source inventory needs its explicit original scope")
                await install_raw_observed_sources(binding=self.binding, context=self.ingestion_context,
                    ingestion=ingestion, evidence=evidence, scope=raw_scope, new_id=_never_allocate, checkpoint=self)
            elif store is not None:
                for expected in ingestion.expected_evidence:
                    actual = await store.evidence(self.ingestion_context.run_id, expected.record.evidence_id)
                    if actual is None or accepted_evidence_bytes(actual) != accepted_evidence_bytes(expected):
                        raise RawSourceError(SOURCE_EVIDENCE_MISMATCH, "accepted evidence differs from original ingestion")
            self.verify_current()
            return
        groups: dict[tuple[str, str, str, int | None], list[CaseSourceRead]] = {}
        for receipt in originals:
            groups.setdefault(_identity(receipt.context), []).append(receipt)
        for selected in groups.values():
            first = selected[0]
            if isinstance(first.basis, RawEvidenceScopeBasis):
                if evidence is None or store is not None or (raw_scope is not None and not raw_documents_equal(raw_scope, first.basis.scope)):
                    raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "Checking earlier raw evidence reads requires the original evidence store.")
                reader = await install_raw_observed_sources(binding=self.binding, context=first.context,
                    ingestion=ingestion, evidence=evidence, scope=first.basis.scope,
                    new_id=_never_allocate, checkpoint=self)
            else:
                if store is None or evidence is not None or raw_scope is not None:
                    raise RawSourceError(SOURCE_RECOVERY_MISMATCH, "Checking earlier state reads requires the original state store.")
                reader = await _install_state_observed_sources(binding=self.binding, context=first.context,
                    ingestion=ingestion, store=store, new_id=_never_allocate, checkpoint=self,
                    historical_basis=first.basis.state)
            await reader._restore_saved_reads(tuple(selected))
        self.verify_current()

    async def verify_failed_receipts(self, receipts: tuple[CaseSourceRead, ...]) -> None:
        """Inspect an original failed prefix without granting settled/source-ready status.

        The independent run store must first confirm the failed
        outcome. A produced result can survive before delivery/publication; an
        exported failed prefix cannot invent, skip, reorder or alter such reads.
        This path leaves unfinished submissions and rejected reports
        untouched and must never be used to resume or accept reasoning output.
        """
        self.verify_current()
        originals = tuple(CaseSourceRead.model_validate(event.payload)
                          for event in self._events if event.operation == "result")
        if len(receipts) > len(originals) or tuple(raw_record_json_bytes(value) for value in receipts) != tuple(
            raw_record_json_bytes(value) for value in originals[:len(receipts)]
        ):
            raise RawSourceError(SOURCE_READ_NOT_SAVED, "failed archive differs from its original produced source prefix")
        self.verify_current()
