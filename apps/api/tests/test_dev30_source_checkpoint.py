"""Source-only regression cases; private ownership is distinct from receipt JSON."""

import asyncio
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import cast

import pytest

from incident_platform.contracts.raw_evidence import RawEvidenceScope, RawSelectionKey, RawSourceError, bind_raw_evidence
from incident_platform.experiments.dev30_source_binding import DtMode, bind_dev30_sources
from incident_platform.experiments.dev30_source_checkpoint import OwnedDev30SourceCheckpoint
from incident_platform.experiments.dev30_source_ingestion import Dev30CaseIngestion
from incident_platform.experiments.dev30_source_observations import Dev30ObservedSources, install_raw_observed_sources, install_state_observed_sources
from incident_platform.experiments.raw_ingestion import IngestedRawEvidence
from incident_platform.experiments.source_tool_model import SourceToolSelection
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.ingestion.service import AcceptedEvidence, EvidenceIngestionService, InMemoryEvidenceCanonicalStore
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult
from incident_platform.sop.development_replay import _state_session
from incident_platform.sop.location_models import RawSopEvaluationV2
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.model import ToolExecution

ROOT = Path(__file__).resolve().parents[3]
CASE = "fire-corridor-smoke-01.clean"


def ids(prefix: str = "source") -> Callable[[], str]:
    sequence = count()
    return lambda: f"{prefix}-{next(sequence)}"


def checkpoint(path: Path, mode: DtMode = "on", *, state: bool = False) -> OwnedDev30SourceCheckpoint:
    context = RunContext(run_id="source-run", incident_id="source-incident", trace_id="source-trace",
                         state_version=0 if state else None, role=None)
    return OwnedDev30SourceCheckpoint(authority_directory=path / "authority", artifact_directory=path / "artifacts",
        binding=bind_dev30_sources(ROOT, CASE, mode), ingestion_context=context)


async def raw(path: Path, mode: DtMode = "on") -> tuple[OwnedDev30SourceCheckpoint, Dev30ObservedSources, IngestedRawEvidence, RawEvidenceScope]:
    original = checkpoint(path, mode)
    canonical = InMemoryEvidenceCanonicalStore()
    capture = original.ingestion(original.ingestion_context, EvidenceIngestionService(canonical))
    for submission in capture._expected:
        await capture.submit(submission)
    key = RawSelectionKey(run_id=original.ingestion_context.run_id, incident_id=original.ingestion_context.incident_id,
                          selection_id="complete", selection_policy_id="original-ingestion", selection_policy_version="r1")
    evidence = IngestedRawEvidence(canonical, key)
    scope = bind_raw_evidence(key, evidence)
    owner = await install_raw_observed_sources(binding=original.binding, context=original.ingestion_context,
        ingestion=capture, evidence=evidence, scope=scope, new_id=ids(), checkpoint=original)
    return original, owner, evidence, scope


async def read(owner: Dev30ObservedSources, name: str, resource: str, *, deliver: bool = True) -> None:
    definition = owner.registry.resolve(ToolDeclaration(name=name, version="2.0.0"))
    assert definition is not None
    result = await definition.handler(owner.context, SourceToolSelection(resource_id=resource))
    if deliver:
        await owner.consume(ToolExecution("original-action", "succeeded", result, None, True))


@pytest.mark.parametrize("mode", ["on", "off"])
async def test_restart_rehydrates_original_reads_without_new_ingestion_context_or_read_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: DtMode,
) -> None:
    original, owner, evidence, scope = await raw(tmp_path, mode)
    if mode == "on":
        await read(owner, "source.dt.retrieve", "dt-location-0")
    await read(owner, "source.sop.missing", "sop-main")
    receipts = owner.source_receipts
    assert len(tuple(original.artifact_directory.glob("*.json"))) == len(receipts)
    monkeypatch.setattr("incident_platform.digital_twin.raw_context.RawContextService.retrieve",
                        lambda *_: pytest.fail("recovery must not retrieve a new context"))
    monkeypatch.setattr(Dev30CaseIngestion, "submit", lambda *_: pytest.fail("recovery must not replay ingestion"))
    monkeypatch.setattr("incident_platform.experiments.dev30_source_binding.load_incident_state_json",
                        lambda *_: pytest.fail("raw recovery must not load State"))
    monkeypatch.setattr("incident_platform.sop.location_services.load_incident_state_json",
                        lambda *_: pytest.fail("raw recovery must not load State"))
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("raw recovery must not construct State"))
    recovered = await checkpoint(tmp_path, mode).recover_raw(context=owner.context, evidence=evidence,
        scope=scope, new_id=lambda: pytest.fail("recovery must preserve original read IDs"))
    assert recovered.source_receipts == receipts
    assert recovered.delivered_receipt_ids == owner.delivered_receipt_ids
    for receipt in receipts:
        assert await recovered.verify_receipt(receipt.receipt_id) == receipt
    if mode == "off":
        artifact = recovered.source_receipts[-1].observation.artifact
        assert isinstance(artifact, RawSopEvaluationV2)
        assert len(artifact.steps) == 8 and recovered.context_references == ()
        assert artifact.steps[1].applicability == "unknown"


async def test_restart_allows_new_explicit_read_and_refuses_old_owner_writer(tmp_path: Path) -> None:
    original, owner, evidence, scope = await raw(tmp_path)
    await read(owner, "source.sop.evaluate", "sop-main")
    reopened = checkpoint(tmp_path)
    recovered = await reopened.recover_raw(context=owner.context, evidence=evidence, scope=scope, new_id=ids("next"))
    await read(recovered, "source.sop.missing", "sop-main")
    assert len(recovered.delivered_receipt_ids) == 2
    with pytest.raises(RawSourceError, match="journal changed"):
        await owner.verify_basis(owner.basis, owner.evidence_sources)
    with pytest.raises(RawSourceError):
        original.ingestion(original.ingestion_context, EvidenceIngestionService(InMemoryEvidenceCanonicalStore()))


async def test_two_restart_writers_cannot_reserve_the_same_prefix(tmp_path: Path) -> None:
    _, owner, _, _ = await raw(tmp_path)
    first, second = checkpoint(tmp_path), checkpoint(tmp_path)
    first.reserve_read("first-reservation", owner.context, owner.basis, "sop-main", "source.sop.evaluate")
    with pytest.raises(RawSourceError) as error:
        second.reserve_read("second-reservation", owner.context, owner.basis, "sop-main", "source.sop.evaluate")
    assert error.value.code == "DEV30_CHECKPOINT_STALE"


async def test_recovery_cannot_reuse_original_artifact_or_receipt_ids(tmp_path: Path) -> None:
    _, owner, evidence, scope = await raw(tmp_path)
    await read(owner, "source.sop.evaluate", "sop-main")
    receipt = owner.source_receipts[0]
    recovered = await checkpoint(tmp_path).recover_raw(context=owner.context, evidence=evidence, scope=scope,
        new_id=lambda: receipt.receipt_id)
    with pytest.raises(RawSourceError) as error:
        await read(recovered, "source.sop.missing", "sop-main")
    assert error.value.code == "DEV30_READ_ID_COLLISION"


@pytest.mark.parametrize("stage", ["read", "result"])
async def test_uncertain_or_undelivered_read_cannot_be_resumed(tmp_path: Path, stage: str) -> None:
    original, owner, evidence, scope = await raw(tmp_path)
    if stage == "read":
        original.reserve_read("reserved-only", owner.context, owner.basis, "sop-main", "source.sop.evaluate")
    else:
        await read(owner, "source.sop.evaluate", "sop-main", deliver=False)
    retained = checkpoint(tmp_path)
    await retained.verify_failed_receipts(owner.source_receipts)
    # Recording an original failed prefix must not clear the pending source read.
    with pytest.raises(RawSourceError) as error:
        await retained.recover_raw(context=owner.context, evidence=evidence, scope=scope, new_id=ids())
    assert error.value.code == "DEV30_CHECKPOINT_UNSETTLED"


async def test_cancelled_ingestion_is_retained_and_never_resubmitted(tmp_path: Path) -> None:
    class Cancelled:
        calls = 0

        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.calls += 1
            raise asyncio.CancelledError

    original = checkpoint(tmp_path)
    sink = Cancelled()
    capture = original.ingestion(original.ingestion_context, sink)
    with pytest.raises(asyncio.CancelledError):
        await capture.submit(capture._expected[0])
    with pytest.raises(RawSourceError):
        checkpoint(tmp_path).ingestion(original.ingestion_context, sink)
    with pytest.raises(RawSourceError) as error:
        checkpoint(tmp_path)._settled_capture()
    assert error.value.code == "DEV30_CHECKPOINT_UNSETTLED" and sink.calls == 1


async def test_definitive_rejections_survive_journal_but_never_grant_sources(tmp_path: Path) -> None:
    class Rejected:
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            return SubmissionResult("rejected", {"code": "ORIGINAL_REJECTION"})

    original = checkpoint(tmp_path)
    capture = original.ingestion(original.ingestion_context, Rejected())
    for submission in capture._expected:
        assert await capture.submit(submission) == SubmissionResult("rejected", {"code": "ORIGINAL_REJECTION"})
    await checkpoint(tmp_path).verify_failed_receipts(())
    with pytest.raises(RawSourceError) as error:
        checkpoint(tmp_path)._settled_capture()
    assert error.value.code == "DEV30_INGESTION_INCOMPLETE"


async def test_exports_or_reconstructed_empty_canonical_owner_do_not_grant_recovery(tmp_path: Path) -> None:
    original, owner, _, scope = await raw(tmp_path)
    await read(owner, "source.sop.evaluate", "sop-main")
    with pytest.raises(RawSourceError):
        OwnedDev30SourceCheckpoint(authority_directory=original.artifact_directory,
            artifact_directory=tmp_path / "other-exports", binding=original.binding,
            ingestion_context=original.ingestion_context)
    empty = IngestedRawEvidence(InMemoryEvidenceCanonicalStore(), scope.selection)
    with pytest.raises(RawSourceError):
        await checkpoint(tmp_path).recover_raw(context=owner.context, evidence=empty, scope=scope, new_id=ids())


async def test_retained_dt_permission_is_rechecked_on_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, owner, evidence, scope = await raw(tmp_path)
    await read(owner, "source.dt.retrieve", "dt-location-0")
    monkeypatch.setattr("incident_platform.sop.development_owners.RawReplayPolicy.authorize", lambda *_: None)
    with pytest.raises(RawSourceError) as error:
        await checkpoint(tmp_path).recover_raw(context=owner.context, evidence=evidence, scope=scope, new_id=ids())
    assert error.value.code == "DEV30_SOURCE_DENIED"


async def test_wrong_case_and_condition_and_torn_journal_are_refused(tmp_path: Path) -> None:
    original, _, _, _ = await raw(tmp_path)
    with pytest.raises(RawSourceError):
        checkpoint(tmp_path, "off")
    with pytest.raises(RawSourceError):
        OwnedDev30SourceCheckpoint(authority_directory=original.authority_directory,
            artifact_directory=original.artifact_directory,
            binding=bind_dev30_sources(ROOT, "fire-panel-smoke-01.clean", "on"),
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

    async def state_at(self, binding: StateBinding) -> IncidentState:
        assert binding == bind_incident_state(self.original)
        return self.original


@pytest.mark.parametrize("mode", ["on", "off"])
async def test_state_recovery_reverifies_real_current_basis_without_state_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: DtMode,
) -> None:
    original = checkpoint(tmp_path, mode, state=True)
    context = original.ingestion_context
    session = _state_session(context.run_id, context.incident_id, original.binding.replay_origin)
    capture = original.ingestion(context, session)
    for submission in capture._expected:
        await capture.submit(submission)
    before = session.current_state
    current = context.model_copy(update={"state_version": before.state_version})
    store = ReadOnlyState(before, capture.expected_evidence)
    owner = await install_state_observed_sources(binding=original.binding, context=current, ingestion=capture,
        store=cast(PostgresStore, store), new_id=ids(), checkpoint=original)
    if mode == "on":
        await read(owner, "source.dt.retrieve", "dt-location-0")
    await read(owner, "source.sop.evaluate", "sop-main")
    monkeypatch.setattr("incident_platform.digital_twin.context_service.ContextService.retrieve",
                        lambda *_: pytest.fail("recovery must not issue a DT retrieval"))
    recovered = await checkpoint(tmp_path, mode, state=True).recover_state(context=current,
        store=cast(PostgresStore, store), new_id=lambda: pytest.fail("recovery cannot allocate source IDs"))
    assert recovered.source_receipts == owner.source_receipts
    assert session.current_state == before and store.state == before
    store.state = before.model_copy(update={"state_version": before.state_version + 1})
    # Historical archive verification uses the original canonical basis; it
    # never returns that old owner as a capability for new current-State calls.
    historical = OwnedDev30SourceCheckpoint(authority_directory=original.authority_directory,
        artifact_directory=original.artifact_directory, binding=original.binding,
        ingestion_context=original.ingestion_context, create=False)
    await historical.verify_original_receipts(owner.source_receipts, store=cast(PostgresStore, store))
    with pytest.raises(RawSourceError):
        await historical.verify_original_receipts(owner.source_receipts[:-1], store=cast(PostgresStore, store))
    with pytest.raises(RawSourceError):
        await checkpoint(tmp_path, mode, state=True).recover_state(context=current, store=cast(PostgresStore, store), new_id=ids())


async def test_read_only_source_open_cannot_create_authority_or_append_new_reads(tmp_path: Path) -> None:
    binding = bind_dev30_sources(ROOT, CASE, "off")
    context = RunContext(run_id="source-run", incident_id="source-incident", trace_id="source-trace", state_version=None, role=None)
    missing = tmp_path / "missing"
    with pytest.raises(RawSourceError):
        OwnedDev30SourceCheckpoint(authority_directory=missing / "authority", artifact_directory=missing / "artifacts",
            binding=binding, ingestion_context=context, create=False)
    assert not missing.exists()
    original, owner, evidence, scope = await raw(tmp_path / "existing", "off")
    await read(owner, "source.sop.evaluate", "sop-main")
    inspector = OwnedDev30SourceCheckpoint(authority_directory=original.authority_directory,
        artifact_directory=original.artifact_directory, binding=original.binding,
        ingestion_context=original.ingestion_context, create=False)
    await inspector.verify_original_receipts(owner.source_receipts, evidence=evidence, raw_scope=scope)
    recovered = await inspector.recover_raw(context=owner.context, evidence=evidence, scope=scope, new_id=ids("inspection"))
    with pytest.raises(RawSourceError) as error:
        await read(recovered, "source.sop.evaluate", "sop-main")
    assert error.value.code == "DEV30_CHECKPOINT_READ_ONLY"


async def test_read_only_source_replay_never_locks_and_refuses_writer_or_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.experiments import dev30_source_checkpoint as module
    from incident_platform.experiments.paired_checkpoint import CheckpointConflictError

    original, owner, evidence, scope = await raw(tmp_path)
    await read(owner, "source.sop.evaluate", "sop-main")
    receipt = owner.source_receipts[0]

    def reopen():
        return OwnedDev30SourceCheckpoint(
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
        replay = await opened.recover_raw(context=owner.context, evidence=evidence, scope=scope,
            new_id=lambda: pytest.fail("inspection cannot allocate a new read"))
        assert await replay.verify_receipt(receipt.receipt_id) == receipt
        assert {path: path.read_bytes() for path in original.authority_directory.iterdir()} == events
        assert {path: path.read_bytes() for path in original.artifact_directory.iterdir()} == exports

    with module.exclusive_checkpoint_directory(original.authority_directory):
        with pytest.raises(CheckpointConflictError, match="active or uncertain writer"):
            reopen()
        with pytest.raises(CheckpointConflictError, match="active or uncertain writer"):
            checkpoint(tmp_path)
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
        await reopen().recover_raw(context=owner.context, evidence=evidence, scope=scope,
            new_id=lambda: pytest.fail("inspection cannot allocate a new read"))
    assert missing.value.code == "DEV30_RECEIPT_EXPORT_UNAVAILABLE"
    assert not export_path.exists()
