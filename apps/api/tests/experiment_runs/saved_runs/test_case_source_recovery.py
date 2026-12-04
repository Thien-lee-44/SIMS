"""Check recovery from the saved record of source reads."""

import asyncio
import json
import os
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import cast
from weakref import ref

import pytest
import rfc8785

from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
)
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.evidence_ingestion import IngestedRawEvidence
from incident_platform.experiments.sources.ingestion import CaseEvidenceIngestion
from incident_platform.experiments.sources.source_check import _state_session
from incident_platform.experiments.sources.source_read_log import CaseSourceLog
from incident_platform.experiments.sources.source_reads import (
    CaseSourceReader,
    install_raw_observed_sources,
    install_state_observed_sources,
)
from incident_platform.inference.model import RunContext, SourceToolKind, ToolDeclaration
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.scheduler import (
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    SubmissionResult,
)
from incident_platform.sop.location_models import RawCaseSopEvaluation
from incident_platform.sop.source_profile import reuse_case_source_checks
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.model import ToolExecution
from incident_platform.tools.source_contracts import SourceToolSelection

ROOT = Path(__file__).resolve().parents[5]
CASE = "smoke-in-corridor-complete-evidence"


def ids(prefix: str = "source") -> Callable[[], str]:
    sequence = count()
    return lambda: f"{prefix}-{next(sequence)}"


def checkpoint(path: Path, mode: DigitalTwinCondition = "on", *, state: bool = False) -> CaseSourceLog:
    context = RunContext(run_id="source-run", incident_id="source-incident", trace_id="source-trace",
                         state_version=0 if state else None, role=None)
    return CaseSourceLog(authority_directory=path / "authority", artifact_directory=path / "artifacts",
        binding=load_case_sources(ROOT, CASE, mode), ingestion_context=context)


async def raw(path: Path, mode: DigitalTwinCondition = "on") -> tuple[CaseSourceLog, CaseSourceReader, IngestedRawEvidence, RawEvidenceScope]:
    original = checkpoint(path, mode)
    evidence_store = InMemoryEvidenceStore()
    ingestion = original.ingestion(original.ingestion_context, EvidenceIngestionService(evidence_store))
    for submission in ingestion._expected:
        await ingestion.submit(submission)
    key = RawSelectionKey(run_id=original.ingestion_context.run_id, incident_id=original.ingestion_context.incident_id,
                          selection_id="complete", selection_policy_id="original-ingestion")
    evidence = IngestedRawEvidence(evidence_store, key)
    scope = bind_raw_evidence(key, evidence)
    reader = await install_raw_observed_sources(binding=original.binding, context=original.ingestion_context,
        ingestion=ingestion, evidence=evidence, scope=scope, new_id=ids(), checkpoint=original)
    return original, reader, evidence, scope


async def read(reader: CaseSourceReader, name: str, resource: str, *, deliver: bool = True) -> None:
    definition = reader.registry.resolve(ToolDeclaration(name=name, source_kind=SourceToolKind.CASE))
    assert definition is not None
    result = await definition.handler(reader.context, SourceToolSelection(resource_id=resource))
    if deliver:
        await reader.consume(ToolExecution("original-action", "succeeded", result, None, True))


def test_saved_source_selection_blocks_new_ingestion_after_the_reader_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with reuse_case_source_checks():
        log = checkpoint(tmp_path)
        sender = EvidenceIngestionService(InMemoryEvidenceStore())

        def fail_before_bind(*_values: object) -> None:
            raise OSError("bind could not start")

        with monkeypatch.context() as patch:
            patch.setattr(log, "bind_ingestion", fail_before_bind)
            with pytest.raises(OSError, match="bind could not start"):
                log.ingestion(log.ingestion_context, sender)
        assert not list(log.authority_directory.glob("*.event"))

        ingestion = log.ingestion(log.ingestion_context, sender)
        ingestion_ref = ref(ingestion)
        del ingestion
        assert ingestion_ref() is None
        assert len(list(log.authority_directory.glob("*.event"))) == 1
        with pytest.raises(RawSourceError) as error:
            log.ingestion(log.ingestion_context, sender)
        assert error.value.code == "EVIDENCE_DELIVERY_UNCONFIRMED"


@pytest.mark.parametrize("mode", ["on", "off"])
async def test_restart_loads_saved_source_reads_without_new_reads_or_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: DigitalTwinCondition,
) -> None:
    original, reader, evidence, scope = await raw(tmp_path, mode)
    if mode == "on":
        await read(reader, DIGITAL_TWIN_SOURCE_TOOL, "dt-location-0")
    await read(reader, SOP_MISSING_FACTS_TOOL, "sop-main")
    receipts = reader.source_receipts
    assert len(tuple(original.artifact_directory.glob("*.json"))) == len(receipts)
    monkeypatch.setattr("incident_platform.digital_twin.raw_context.RawContextService.retrieve",
                        lambda *_: pytest.fail("recovery must not retrieve a new context"))
    monkeypatch.setattr(CaseEvidenceIngestion, "submit", lambda *_: pytest.fail("recovery must not replay ingestion"))
    monkeypatch.setattr("incident_platform.experiments.sources.case_sources.load_incident_state_json",
                        lambda *_: pytest.fail("raw recovery must not load State"))
    monkeypatch.setattr("incident_platform.sop.location_evaluation.load_incident_state_json",
                        lambda *_: pytest.fail("raw recovery must not load State"))
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("raw recovery must not construct State"))
    recovered = await checkpoint(tmp_path, mode).recover_raw(context=reader.context, evidence=evidence,
        scope=scope, new_id=lambda: pytest.fail("recovery must keep original read IDs"))
    assert recovered.source_receipts == receipts
    assert recovered.delivered_receipt_ids == reader.delivered_receipt_ids
    for receipt in receipts:
        assert await recovered.verify_receipt(receipt.receipt_id) == receipt
    if mode == "off":
        artifact = recovered.source_receipts[-1].observation.artifact
        assert isinstance(artifact, RawCaseSopEvaluation)
        assert len(artifact.steps) == 8 and recovered.context_references == ()
        assert artifact.steps[1].applicability == SOP_APPLICABILITY_UNKNOWN


async def test_recovery_allows_new_reads_and_blocks_the_old_reader(tmp_path: Path) -> None:
    original, reader, evidence, scope = await raw(tmp_path)
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    reopened = checkpoint(tmp_path)
    recovered = await reopened.recover_raw(context=reader.context, evidence=evidence, scope=scope, new_id=ids("next"))
    await read(recovered, SOP_MISSING_FACTS_TOOL, "sop-main")
    assert len(recovered.delivered_receipt_ids) == 2
    with pytest.raises(RawSourceError, match="source read history changed") as error:
        await reader.verify_basis(reader.basis, reader.evidence_sources)
    assert error.value.code == "SOURCE_LOG_CHANGED"
    with pytest.raises(RawSourceError):
        original.ingestion(original.ingestion_context, EvidenceIngestionService(InMemoryEvidenceStore()))


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("same_size_middle_file", "SOURCE_LOG_DAMAGED"),
        ("missing_middle_file", "SOURCE_LOG_INCOMPLETE"),
        ("different_valid_last_file", "SOURCE_LOG_CHANGED"),
        ("extra_file", "SOURCE_LOG_INCOMPLETE"),
    ],
)
async def test_checking_source_history_rejects_changed_records(
    tmp_path: Path, change: str, code: str,
) -> None:
    source_log, reader, _, _ = await raw(tmp_path, "off")
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    source_log.verify_current()
    files = sorted(source_log.authority_directory.glob("*.event"))
    if change == "extra_file":
        (source_log.authority_directory / "extra.event").write_bytes(b"{}")
    elif change == "missing_middle_file":
        files[1].unlink()
    elif change == "same_size_middle_file":
        path = files[1]
        original = path.read_bytes()
        before = path.stat()
        event = json.loads(original)
        old_hash = event["payload"]["original_sha256"]
        event["payload"]["original_sha256"] = ("1" if old_hash[0] == "0" else "0") + old_hash[1:]
        changed = rfc8785.dumps(event)
        assert len(changed) == len(original)
        path.write_bytes(changed)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert path.stat().st_mtime_ns == before.st_mtime_ns
    else:
        path = files[-1]
        event = json.loads(path.read_bytes())
        assert event["operation"] == "deliver"
        event["payload"]["action_id"] = "different-action"
        path.write_bytes(rfc8785.dumps(event))

    with pytest.raises(RawSourceError) as error:
        source_log.verify_current()
    assert error.value.code == code


async def test_two_restart_writers_cannot_reserve_the_same_prefix(tmp_path: Path) -> None:
    _, reader, _, _ = await raw(tmp_path)
    first, second = checkpoint(tmp_path), checkpoint(tmp_path)
    first.reserve_read("first-reservation", reader.context, reader.basis, "sop-main", SOP_CHECK_TOOL)
    with pytest.raises(RawSourceError) as error:
        second.reserve_read("second-reservation", reader.context, reader.basis, "sop-main", SOP_CHECK_TOOL)
    assert error.value.code == "SOURCE_LOG_CHANGED"


async def test_recovery_cannot_reuse_original_artifact_or_receipt_ids(tmp_path: Path) -> None:
    _, reader, evidence, scope = await raw(tmp_path)
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    receipt = reader.source_receipts[0]
    recovered = await checkpoint(tmp_path).recover_raw(context=reader.context, evidence=evidence, scope=scope,
        new_id=lambda: receipt.receipt_id)
    with pytest.raises(RawSourceError) as error:
        await read(recovered, SOP_MISSING_FACTS_TOOL, "sop-main")
    assert error.value.code == "SOURCE_READ_ID_REUSED"


@pytest.mark.parametrize("stage", ["read", "result"])
async def test_uncertain_or_undelivered_read_cannot_be_resumed(tmp_path: Path, stage: str) -> None:
    original, reader, evidence, scope = await raw(tmp_path)
    if stage == "read":
        original.reserve_read("reserved-only", reader.context, reader.basis, "sop-main", SOP_CHECK_TOOL)
    else:
        await read(reader, SOP_CHECK_TOOL, "sop-main", deliver=False)
    saved = checkpoint(tmp_path)
    await saved.verify_failed_receipts(reader.source_receipts)
    # Recording an original failed prefix must not clear the unconfirmed source read.
    with pytest.raises(RawSourceError) as error:
        await saved.recover_raw(context=reader.context, evidence=evidence, scope=scope, new_id=ids())
    assert error.value.code == "SOURCE_LOG_INCOMPLETE"


async def test_cancelled_delivery_is_saved_without_retry(tmp_path: Path) -> None:
    class Cancelled:
        calls = 0

        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.calls += 1
            raise asyncio.CancelledError

    original = checkpoint(tmp_path)
    sender = Cancelled()
    ingestion = original.ingestion(original.ingestion_context, sender)
    with pytest.raises(asyncio.CancelledError):
        await ingestion.submit(ingestion._expected[0])
    with pytest.raises(RawSourceError):
        checkpoint(tmp_path).ingestion(original.ingestion_context, sender)
    with pytest.raises(RawSourceError) as error:
        checkpoint(tmp_path)._read_saved_ingestion()
    assert error.value.code == "SOURCE_LOG_INCOMPLETE" and sender.calls == 1


async def test_saved_rejections_grant_no_source_access(tmp_path: Path) -> None:
    class Rejected:
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            return SubmissionResult(SUBMISSION_REJECTED, {"code": "ORIGINAL_REJECTION"})

    original = checkpoint(tmp_path)
    ingestion = original.ingestion(original.ingestion_context, Rejected())
    for submission in ingestion._expected:
        assert await ingestion.submit(submission) == SubmissionResult(SUBMISSION_REJECTED, {"code": "ORIGINAL_REJECTION"})
    await checkpoint(tmp_path).verify_failed_receipts(())
    with pytest.raises(RawSourceError) as error:
        checkpoint(tmp_path)._read_saved_ingestion()
    assert error.value.code == "EVIDENCE_DELIVERY_INCOMPLETE"


async def test_recovery_rejects_exports_and_a_rebuilt_empty_source_store(tmp_path: Path) -> None:
    original, reader, _, scope = await raw(tmp_path)
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    with pytest.raises(RawSourceError):
        CaseSourceLog(authority_directory=original.artifact_directory,
            artifact_directory=tmp_path / "other-exports", binding=original.binding,
            ingestion_context=original.ingestion_context)
    empty = IngestedRawEvidence(InMemoryEvidenceStore(), scope.selection)
    with pytest.raises(RawSourceError):
        await checkpoint(tmp_path).recover_raw(context=reader.context, evidence=empty, scope=scope, new_id=ids())


async def test_saved_dt_permission_is_rechecked_on_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, reader, evidence, scope = await raw(tmp_path)
    await read(reader, DIGITAL_TWIN_SOURCE_TOOL, "dt-location-0")
    monkeypatch.setattr("incident_platform.sop.source_check_inputs.RawReplayPolicy.authorize", lambda *_: None)
    with pytest.raises(RawSourceError) as error:
        await checkpoint(tmp_path).recover_raw(context=reader.context, evidence=evidence, scope=scope, new_id=ids())
    assert error.value.code == "SOURCE_READ_DENIED"


async def test_recovery_rejects_wrong_cases_conditions_and_partial_history(tmp_path: Path) -> None:
    original, _, _, _ = await raw(tmp_path)
    with pytest.raises(RawSourceError):
        checkpoint(tmp_path, "off")
    with pytest.raises(RawSourceError):
        CaseSourceLog(authority_directory=original.authority_directory,
            artifact_directory=original.artifact_directory,
            binding=load_case_sources(ROOT, "smoke-near-power-panel-complete-evidence", DIGITAL_TWIN_ON),
            ingestion_context=original.ingestion_context)
    (original.authority_directory / "99999999.event").write_bytes(b"{")
    with pytest.raises(RawSourceError):
        checkpoint(tmp_path)


class ReadOnlyState:
    def __init__(self, state: IncidentState, records: tuple[AcceptedEvidence, ...]) -> None:
        self.state, self.records = state, records
        self.original = state

    async def current_state(self, run_id: str, incident_id: str) -> IncidentState | None:
        return self.state if (run_id, incident_id) == (self.state.run_id, self.state.incident_id) else None

    async def evidence(self, run_id: str, evidence_id: str) -> AcceptedEvidence | None:
        return next((record for record in self.records
                     if (record.delivery.run_id, record.record.evidence_id) == (run_id, evidence_id)), None)

    async def evidence_many(
        self, run_id: str, evidence_ids: tuple[str, ...],
    ) -> tuple[AcceptedEvidence | None, ...]:
        return tuple([await self.evidence(run_id, evidence_id) for evidence_id in evidence_ids])

    async def state_at(self, binding: StateBinding) -> IncidentState:
        assert binding == bind_incident_state(self.original)
        return self.original


@pytest.mark.parametrize("mode", ["on", "off"])
async def test_state_recovery_reverifies_real_current_basis_without_state_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: DigitalTwinCondition,
) -> None:
    original = checkpoint(tmp_path, mode, state=True)
    context = original.ingestion_context
    session = _state_session(context.run_id, context.incident_id, original.binding.replay_origin)
    ingestion = original.ingestion(context, session)
    for submission in ingestion._expected:
        await ingestion.submit(submission)
    before = session.current_state
    current = context.model_copy(update={"state_version": before.state_version})
    store = ReadOnlyState(before, ingestion.expected_evidence)
    reader = await install_state_observed_sources(binding=original.binding, context=current, ingestion=ingestion,
        store=cast(PostgresStore, store), new_id=ids(), checkpoint=original)
    if mode == "on":
        await read(reader, DIGITAL_TWIN_SOURCE_TOOL, "dt-location-0")
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    monkeypatch.setattr("incident_platform.digital_twin.context_service.ContextService.retrieve",
                        lambda *_: pytest.fail("recovery must not issue a DT retrieval"))
    recovered = await checkpoint(tmp_path, mode, state=True).recover_state(context=current,
        store=cast(PostgresStore, store), new_id=lambda: pytest.fail("recovery cannot allocate source IDs"))
    assert recovered.source_receipts == reader.source_receipts
    assert session.current_state == before and store.state == before
    store.state = before.model_copy(update={"state_version": before.state_version + 1})
    # Historical archive verification uses the original saved basis; it
    # Recovery checks earlier results against the state used for each read.
    historical = CaseSourceLog(authority_directory=original.authority_directory,
        artifact_directory=original.artifact_directory, binding=original.binding,
        ingestion_context=original.ingestion_context, create=False)
    await historical.verify_original_receipts(reader.source_receipts, store=cast(PostgresStore, store))
    with pytest.raises(RawSourceError):
        await historical.verify_original_receipts(reader.source_receipts[:-1], store=cast(PostgresStore, store))
    with pytest.raises(RawSourceError):
        await checkpoint(tmp_path, mode, state=True).recover_state(context=current, store=cast(PostgresStore, store), new_id=ids())


async def test_read_only_source_open_cannot_create_authority_or_append_new_reads(tmp_path: Path) -> None:
    binding = load_case_sources(ROOT, CASE, DIGITAL_TWIN_OFF)
    context = RunContext(run_id="source-run", incident_id="source-incident", trace_id="source-trace", state_version=None, role=None)
    missing = tmp_path / "missing"
    with pytest.raises(RawSourceError):
        CaseSourceLog(authority_directory=missing / "authority", artifact_directory=missing / "artifacts",
            binding=binding, ingestion_context=context, create=False)
    assert not missing.exists()
    original, reader, evidence, scope = await raw(tmp_path / "existing", "off")
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    inspector = CaseSourceLog(authority_directory=original.authority_directory,
        artifact_directory=original.artifact_directory, binding=original.binding,
        ingestion_context=original.ingestion_context, create=False)
    await inspector.verify_original_receipts(reader.source_receipts, evidence=evidence, raw_scope=scope)
    recovered = await inspector.recover_raw(context=reader.context, evidence=evidence, scope=scope, new_id=ids("inspection"))
    with pytest.raises(RawSourceError) as error:
        await read(recovered, SOP_CHECK_TOOL, "sop-main")
    assert error.value.code == "SOURCE_LOG_READ_ONLY"


async def test_read_only_source_replay_never_locks_and_refuses_writer_or_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.experiments.sources import source_read_log as module
    from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError

    original, reader, evidence, scope = await raw(tmp_path)
    await read(reader, SOP_CHECK_TOOL, "sop-main")
    receipt = reader.source_receipts[0]

    def reopen():
        return CaseSourceLog(
            authority_directory=original.authority_directory,
            artifact_directory=original.artifact_directory,
            binding=original.binding, ingestion_context=original.ingestion_context, create=False,
        )

    events = {path: path.read_bytes() for path in original.authority_directory.iterdir()}
    exports = {path: path.read_bytes() for path in original.artifact_directory.iterdir()}
    with monkeypatch.context() as mocked:
        def no_lock(*_args):
            pytest.fail("read-only source replay must not acquire even a transient writer lock")

        mocked.setattr(module, "exclusive_checkpoint_directory", no_lock)
        opened = reopen()
        replay = await opened.recover_raw(context=reader.context, evidence=evidence, scope=scope,
            new_id=lambda: pytest.fail("inspection cannot allocate a new read"))
        assert await replay.verify_receipt(receipt.receipt_id) == receipt
        assert {path: path.read_bytes() for path in original.authority_directory.iterdir()} == events
        assert {path: path.read_bytes() for path in original.artifact_directory.iterdir()} == exports

    with module.exclusive_checkpoint_directory(original.authority_directory):
        with pytest.raises(CheckpointConflictError, match="active or uncertain writer"):
            reopen()
        with pytest.raises(CheckpointConflictError, match="active or uncertain writer"):
            checkpoint(tmp_path)
        with pytest.raises(CheckpointConflictError, match="active or uncertain writer"):
            original.verify_current()
        assert (original.authority_directory / ".coordinator.lock").is_file()

    with monkeypatch.context() as mocked:
        event_path = next(iter(events))
        read_bytes = Path.read_bytes
        reads = 0

        def changed_on_repeat(path):
            nonlocal reads
            data = read_bytes(path)
            if path == event_path:
                reads += 1
                if reads == 2:
                    return data + b"\n"
            return data

        mocked.setattr(Path, "read_bytes", changed_on_repeat)
        with pytest.raises(CheckpointConflictError, match="source checkpoint bytes changed"):
            reopen()

    export_path = next(iter(exports))
    export_path.unlink()
    with pytest.raises(RawSourceError) as missing:
        await reopen().recover_raw(context=reader.context, evidence=evidence, scope=scope,
            new_id=lambda: pytest.fail("inspection cannot allocate a new read"))
    assert missing.value.code == "SOURCE_RECEIPT_MISSING"
    assert not export_path.exists()
