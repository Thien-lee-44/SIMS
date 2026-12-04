"""Check single agent state recovery using test stores."""

import asyncio
import dataclasses
from pathlib import Path

import pytest
from test_batch_archive_with_sources import plan
from test_batch_runs_with_sources import TRACE_LIMITS, configuration
from test_raw_evidence_runs import environment

from incident_platform.contracts.baselines import B1, B2
from incident_platform.experiments.runs.paired_runner import PairedAttemptLog, run_paired_attempt
from incident_platform.experiments.runs.save_state_for_run import (
    SavedEvidenceStateSession,
    recover_b2_history,
)
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceRegistration,
    InMemoryEvidenceStore,
)
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError, PostgresStore
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    INITIAL_STATE_REQUIRED,
    STORAGE_CLEANUP_FAILED,
    STORAGE_INTEGRITY_MISMATCH,
)
from incident_platform.persistence.history import PostgresHistoryView
from incident_platform.persistence.records import StateCommitReceipt, document_bytes
from incident_platform.scenario.scheduler import EvidenceSubmission
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.change_error_codes import STATE_SESSION_ACTOR_MISMATCH
from incident_platform.state.delta import DeltaActor, StateDelta
from incident_platform.state.evidence_session import STATE_BUILDER_ID
from incident_platform.state.model import IncidentState
from incident_platform.state.rebuild import CommittedSavedState
from incident_platform.state.saved_state import SavedIncidentState
from incident_platform.state.saved_state_hash import hash_saved_state
from incident_platform.state.transition import apply_state_delta
from incident_platform.tracing.errors import (
    OPERATION_ERROR,
    TRACE_ACTION_LIFECYCLE_INVALID,
    TraceValidationError,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_CANCELLED_REASON,
    FinishedEvent,
    ReceiptClaim,
    StateOperation,
    StateResult,
    UnavailableResult,
)
from incident_platform.tracing.session import TraceSession


class MemoryTestStore(PostgresStore):
    """Test double only; database tests check transactions and restart after saved writes."""

    def __init__(self, fault: str | None = None) -> None:
        self.fault = fault
        self.states: dict[tuple[str, str], IncidentState] = {}
        self.saved_states: dict[str, SavedIncidentState] = {}
        self.receipts: dict[str, StateCommitReceipt] = {}
        self.evidence_store = InMemoryEvidenceStore()
        self.commands = 0
        self.touched = 0

    async def current_state(self, run_id: str, incident_id: str) -> IncidentState | None:
        self.touched += 1
        return self.states.get((run_id, incident_id))

    async def register_incident(self, saved_state: SavedIncidentState | bytes) -> StateBinding:
        assert isinstance(saved_state, SavedIncidentState)
        self.saved_states[saved_state.saved_state_id] = saved_state
        self.states[(saved_state.state.run_id, saved_state.state.incident_id)] = saved_state.state
        if self.fault == "initial_unknown":
            raise CommitOutcomeUnknown()
        return saved_state.state_binding

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        result = await self.evidence_store.register(accepted, identity)
        if self.fault == "evidence_unknown":
            raise CommitOutcomeUnknown()
        return result

    async def evidence(self, run_id: str, evidence_id: str) -> AcceptedEvidence | None:
        return next((e for e in self.evidence_store.accepted
                     if (e.delivery.run_id, e.record.evidence_id) == (run_id, evidence_id)), None)

    async def commit_delta(self, expected: StateBinding, delta: StateDelta, *,
                           receipt_id: str) -> StateCommitReceipt:
        self.commands += 1
        if self.fault == "rejected":
            raise PersistenceError("STALE_STATE", "test stale command")
        if self.fault == "unknown_before":
            raise CommitOutcomeUnknown()
        state = self.states[(expected.run_id, expected.incident_id)]
        assert bind_incident_state(state) == expected
        after = apply_state_delta(state, delta)
        receipt = StateCommitReceipt(receipt_id, expected, bind_incident_state(after), delta)
        self.states[(expected.run_id, expected.incident_id)] = after
        self.receipts[receipt_id] = receipt
        if self.fault == "unknown_after":
            raise CommitOutcomeUnknown()
        if self.fault == "cancelled_after":
            error = asyncio.CancelledError()
            error.add_note(COMMIT_OUTCOME_UNKNOWN)
            raise error
        return receipt

    async def receipt(self, receipt_id: str) -> StateCommitReceipt | None:
        if self.fault == "receipt_unavailable":
            raise PersistenceError("STORAGE_UNAVAILABLE", "test lookup unavailable")
        if self.fault == "receipt_missing":
            return None
        return self.receipts.get(receipt_id)

    async def load_history(self, saved_state_id: str, target: StateBinding) -> PostgresHistoryView:
        saved_state = self.saved_states[saved_state_id]
        record = CommittedSavedState(document_bytes(saved_state), hash_saved_state(saved_state),
                                         saved_state.state_binding, saved_state.delta_contract,
                                         saved_state.checkpoint)
        deltas = tuple(r.delta for r in self.receipts.values()
                       if (r.after.run_id, r.after.incident_id) == (target.run_id, target.incident_id)
                       and r.after.state_version <= target.state_version)
        return PostgresHistoryView(saved_state_id, target, (record,), deltas)


@pytest.mark.parametrize("flag", [B1, B2])
async def test_injected_store_is_used_only_by_b2_and_recovery_is_read_only(flag: str) -> None:
    store = MemoryTestStore()
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    attempt = await run_paired_attempt(configuration(flag, "duplicate"), environment(adapter),
                                   PairedAttemptLog(), trace_limits=TRACE_LIMITS, b2_store=store)
    assert attempt.record.execution_status == RUN_COMPLETED
    assert len(adapter.received) == 1
    if flag == B1:
        assert store.touched == 0 and store.commands == 0 and not store.saved_states
        assert attempt.state_history is None
        return
    history = attempt.state_history
    assert history is not None
    assert store.commands == len(history.accepted_deltas) == len(history.stored_evidence_records)
    finishes = [e for e in attempt.action_trace.events if isinstance(e, FinishedEvent)
                and isinstance(e.details.operation, StateOperation)]
    assert len(finishes) == store.commands
    for event in finishes:
        assert event.details.operation.operation == "commit_delta"
        assert isinstance(event.details.result, StateResult)
        assert isinstance(event.details.result.commitment, ReceiptClaim)
        receipt = await store.receipt(event.details.result.commitment.receipt_id)
        assert receipt is not None and receipt.after == event.details.result.after
    recovered = await recover_b2_history(store, saved_state_id=next(iter(store.saved_states)),
                                         target=history.final_binding)
    assert recovered == history
    assert store.commands == len(history.accepted_deltas) and len(adapter.received) == 1
    assert all(label not in adapter.received[0].messages[1].content
               for label in ('"expected_answer"', '"scenario_id"', '"evidence_variant"'))


@pytest.mark.parametrize("fault", ["initial_unknown", "evidence_unknown", "unknown_before",
                                   "unknown_after", "cancelled_after", "receipt_unavailable",
                                   "receipt_missing"])
async def test_uncertain_storage_never_publishes_final_state_or_dispatches_inference(fault: str) -> None:
    store = MemoryTestStore(fault)
    adapter, log = FakeInferenceAdapter([]), PairedAttemptLog()
    expected = asyncio.CancelledError if fault == "cancelled_after" else CommitOutcomeUnknown
    with pytest.raises(expected):
        await run_paired_attempt(configuration(), environment(adapter), log,
                             trace_limits=TRACE_LIMITS, b2_store=store)
    assert adapter.received == [] and log.attempts == ()
    assert store.commands <= 1
    if store.receipts:
        receipt = next(iter(store.receipts.values()))
        recovered = await recover_b2_history(store, saved_state_id=next(iter(store.saved_states)),
                                             target=receipt.after)
        assert recovered.final_binding == receipt.after and recovered.current_state.state_version == 1
    assert adapter.received == []


async def test_durable_receipt_export_is_explicitly_gated(tmp_path: Path) -> None:
    from test_batch_archive_with_sources import write_bundle
    from test_raw_evidence_runs import CATALOG

    from incident_platform.experiments.inputs.paired_plan import build_execution_configs
    from incident_platform.experiments.storage.batch_export import ExportIntegrityError

    plan_data = plan()
    config, _ = build_execution_configs(plan_data, CATALOG)[1]
    attempt = await run_paired_attempt(config, environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
                                   PairedAttemptLog(), trace_limits=TRACE_LIMITS,
                                   b2_store=MemoryTestStore())
    with pytest.raises(ExportIntegrityError, match="State action"):
        write_bundle(tmp_path / "bundle", plan_data, (attempt,))
    assert not (tmp_path / "bundle" / "manifest.json").exists()


async def test_recording_failure_cannot_discard_committed_state(monkeypatch: pytest.MonkeyPatch) -> None:
    original = TraceSession.finish

    def fail_state(self: TraceSession, handle: object, **kwargs: object) -> None:
        if isinstance(kwargs["result"], StateResult):
            raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
        original(self, handle, **kwargs)

    monkeypatch.setattr(TraceSession, "finish", fail_state)
    store, adapter = MemoryTestStore(), FakeInferenceAdapter([])
    attempt = await run_paired_attempt(configuration(), environment(adapter), PairedAttemptLog(),
                                   trace_limits=TRACE_LIMITS, b2_store=store)
    assert attempt.record.failure_class == "scenario_failed" and adapter.received == []
    assert attempt.state_history is not None and len(attempt.state_history.accepted_deltas) == 1
    assert attempt.action_trace.trace_status == "open"
    recovered = await recover_b2_history(store, saved_state_id=next(iter(store.saved_states)),
                                         target=attempt.state_history.final_binding)
    assert recovered == attempt.state_history


def direct_session(store: MemoryTestStore) -> tuple[SavedEvidenceStateSession, EvidenceSubmission]:
    from itertools import count

    from incident_state_test_data import initial_state
    from test_action_trace_runtime import new_session
    from test_single_agent_state_runs import CREATED_AT, submissions


    trace = new_session()
    run_id, _, incident_id = trace.context_ids
    root = initial_state().model_copy(update={"run_id": run_id, "incident_id": incident_id})
    ids = count()
    session = SavedEvidenceStateSession(root, store=store,
        actor=DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None),
        new_id=lambda: f"durable-{next(ids)}", created_at=lambda: CREATED_AT, trace=trace)
    return session, dataclasses.replace(submissions()[0], run_id=run_id)


async def test_initialization_reuse_scope_and_duplicate_guards() -> None:
    store = MemoryTestStore()
    session, submission = direct_session(store)
    with pytest.raises(PersistenceError):
        session.reasoning_input()
    with pytest.raises(PersistenceError):
        await session.submit(submission)
    await session.initialize()
    with pytest.raises(PersistenceError):
        await session.initialize()
    reopened_session, _ = direct_session(store)
    with pytest.raises(PersistenceError):
        await reopened_session.initialize()
    cross_run = await session.submit(dataclasses.replace(submission, run_id="foreign"))
    assert cross_run.status == "rejected" and store.commands == 0
    assert (await session.submit(submission)).status == "accepted"
    assert (await session.submit(submission)).status == "duplicate"
    assert store.commands == 1 and len(session.history.accepted_deltas) == 1
    malformed = dataclasses.replace(submission, sequence=-1)
    assert (await session.submit(malformed)).status == "rejected"
    assert store.commands == 1


async def test_failed_known_command_can_be_explicitly_retried_after_registration_only() -> None:
    store = MemoryTestStore("rejected")
    session, submission = direct_session(store)
    await session.initialize()
    with pytest.raises(PersistenceError):
        await session.submit(submission)
    assert session.current_state.state_version == 0
    assert len(session.history.stored_evidence_records) == 1
    store.fault = None
    assert (await session.submit(submission)).status == "duplicate"
    assert session.current_state.state_version == 1 and store.commands == 2


async def test_unknown_session_cannot_be_reused_even_when_storage_later_recovers() -> None:
    store = MemoryTestStore("unknown_after")
    session, submission = direct_session(store)
    await session.initialize()
    with pytest.raises(CommitOutcomeUnknown):
        await session.submit(submission)
    store.fault = None
    with pytest.raises(CommitOutcomeUnknown):
        session.reasoning_input()
    with pytest.raises(CommitOutcomeUnknown):
        await session.submit(submission)
    with pytest.raises(CommitOutcomeUnknown):
        await session.initialize()
    assert store.commands == 1


async def test_trace_admission_blocks_commit_but_keeps_registered_evidence() -> None:
    store = MemoryTestStore()
    session, submission = direct_session(store)
    await session.initialize()
    session.trace.seal()
    with pytest.raises(TraceValidationError):
        await session.submit(submission)
    assert store.commands == 0 and session.history.accepted_deltas == ()
    assert len(session.history.stored_evidence_records) == 1


async def test_original_storage_failure_survives_recording_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryTestStore("rejected")
    session, submission = direct_session(store)
    await session.initialize()

    def broken(*args: object, **kwargs: object) -> None:
        raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)

    monkeypatch.setattr(TraceSession, "finish", broken)
    with pytest.raises(PersistenceError) as failure:
        await session.submit(submission)
    assert failure.value.code == "STALE_STATE"
    assert failure.value.__notes__ == ["durable B2 State failure recording failed"]
    assert session.history.accepted_deltas == ()


async def test_state_recovery_rejects_missing_stored_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryTestStore()
    session, submission = direct_session(store)
    await session.initialize()
    await session.submit(submission)

    async def missing(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(store, "evidence", missing)
    with pytest.raises(PersistenceError) as failure:
        await recover_b2_history(store, saved_state_id=session.saved_state_id,
                                 target=session.history.final_binding)
    assert failure.value.code == STORAGE_INTEGRITY_MISMATCH


async def test_mismatched_initial_registration_poisoned_before_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryTestStore()
    session, _ = direct_session(store)

    async def wrong(saved_state: SavedIncidentState) -> StateBinding:
        return saved_state.state_binding.model_copy(update={"run_id": "foreign"})

    monkeypatch.setattr(store, "register_incident", wrong)
    with pytest.raises(CommitOutcomeUnknown):
        await session.initialize()
    with pytest.raises(CommitOutcomeUnknown):
        _ = session.history
    assert store.commands == 0


async def test_state_recovery_rejects_evidence_registered_to_another_run(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryTestStore()
    session, submission = direct_session(store)
    await session.initialize()

    async def foreign(accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        return EvidenceRegistration("accepted", dataclasses.replace(
            accepted, delivery=accepted.delivery.model_copy(update={"run_id": "foreign"})))

    monkeypatch.setattr(store, "register", foreign)
    with pytest.raises(PersistenceError) as caught:
        await session.submit(submission)
    assert caught.value.code == STORAGE_INTEGRITY_MISMATCH and store.commands == 0


async def test_conflicting_evidence_never_creates_a_second_delta() -> None:
    store = MemoryTestStore()
    session, submission = direct_session(store)
    await session.initialize()
    await session.submit(submission)
    conflict = dataclasses.replace(submission, evidence_input=submission.evidence_input.model_copy(
        update={"payload": {"different": True}}))
    assert (await session.submit(conflict)).status == "rejected"
    assert store.commands == 1 and len(session.history.accepted_deltas) == 1


async def test_unknown_commit_object_survives_history_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryTestStore()
    session, submission = direct_session(store)
    await session.initialize()
    original = CommitOutcomeUnknown()

    async def unknown(*args: object, **kwargs: object) -> StateCommitReceipt:
        raise original

    monkeypatch.setattr(store, "commit_delta", unknown)
    with pytest.raises(CommitOutcomeUnknown) as operation:
        await session.submit(submission)
    with pytest.raises(CommitOutcomeUnknown) as history:
        _ = session.history
    assert operation.value is history.value is original


async def test_recovery_rejects_non_registration_domain_history() -> None:
    from state_storage_test_data import counter_delta

    store = MemoryTestStore()
    session, submission = direct_session(store)
    await session.initialize()
    await session.submit(submission)
    before = session.history.final_binding
    delta = counter_delta(before.state_version, run_id=before.run_id, incident_id=before.incident_id)
    receipt = await store.commit_delta(before, delta, receipt_id="outside-automatic-builder")
    with pytest.raises(PersistenceError) as caught:
        await recover_b2_history(store, saved_state_id=session.saved_state_id, target=receipt.after)
    assert caught.value.code == "UNSUPPORTED_B2_HISTORY"


def test_only_installed_b2_builder_can_create_durable_session() -> None:
    store = MemoryTestStore()
    session, _ = direct_session(store)
    with pytest.raises(PersistenceError) as caught:
        SavedEvidenceStateSession(session.current_state, store=store,
            actor=DeltaActor(kind="agent", actor_id="unapproved", role=None),
            new_id=lambda: "never-used", created_at=lambda: "never-used", trace=session.trace)
    assert caught.value.code == STATE_SESSION_ACTOR_MISMATCH and store.touched == 0


async def test_recovery_requires_the_initial_state_even_when_a_later_copy_exists() -> None:
    from incident_platform.state.saved_state import DeltaStateCheckpoint

    store = MemoryTestStore()
    session, submission = direct_session(store)
    await session.initialize()
    await session.submit(submission)
    history = session.history
    root = store.saved_states[session.saved_state_id]
    store.saved_states[session.saved_state_id] = root.model_copy(update={
        "state": history.current_state, "state_binding": history.final_binding,
        "checkpoint": DeltaStateCheckpoint(kind="delta", delta_id=history.accepted_deltas[-1].delta_id),
    })
    with pytest.raises(PersistenceError) as caught:
        await recover_b2_history(store, saved_state_id=session.saved_state_id, target=history.final_binding)
    assert caught.value.code == INITIAL_STATE_REQUIRED


@pytest.mark.parametrize("phase", ["initial", "evidence", "delta"])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_real_transaction_cleanup_failure_blocks_runner_result_and_inference(
    monkeypatch: pytest.MonkeyPatch, phase: str, cancelled: bool,
) -> None:
    from typing import cast

    from sqlalchemy.ext.asyncio import AsyncEngine
    from test_transaction_cleanup import ConnectionProbe, EngineProbe, TransactionProbe

    from incident_platform.persistence.transaction import write_transaction

    store = MemoryTestStore()
    method = {"initial": "register_incident", "evidence": "register", "delta": "commit_delta"}[phase]
    operation = getattr(store, method)
    transaction = TransactionProbe()
    close_error = asyncio.CancelledError() if cancelled else RuntimeError("SECRET close failure")
    connection = ConnectionProbe(transaction, close_error=close_error)

    async def after_commit_cleanup(*args: object, **kwargs: object) -> object:
        # The actual production transaction context emits the outcome category.
        # The test supplies a SQL connection double.
        async with write_transaction(cast(AsyncEngine, EngineProbe(connection))):
            result = await operation(*args, **kwargs)
        return result

    monkeypatch.setattr(store, method, after_commit_cleanup)
    adapter, log = FakeInferenceAdapter([]), PairedAttemptLog()
    with pytest.raises(asyncio.CancelledError if cancelled else PersistenceError) as caught:
        await run_paired_attempt(configuration(), environment(adapter), log,
                             trace_limits=TRACE_LIMITS, b2_store=store)
    if cancelled:
        assert caught.value is close_error
        assert COMMIT_OUTCOME_UNKNOWN in caught.value.__notes__
    else:
        assert caught.value.code == STORAGE_CLEANUP_FAILED
    assert transaction.calls == ["commit"] and connection.closed
    assert adapter.received == [] and log.attempts == ()
    assert len(store.saved_states) == 1
    assert len(store.evidence_store.accepted) == (0 if phase == "initial" else 1)
    assert next(iter(store.states.values())).state_version == (1 if phase == "delta" else 0)
    assert store.commands == (1 if phase == "delta" else 0)


@pytest.mark.parametrize("phase", ["initial", "evidence", "delta"])
async def test_postcommit_cleanup_error_poisoned_session_keeps_original(
    monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    store = MemoryTestStore()
    session, submission = direct_session(store)
    original = PersistenceError(STORAGE_CLEANUP_FAILED, "database cleanup failed")
    method = {"initial": "register_incident", "evidence": "register", "delta": "commit_delta"}[phase]
    operation = getattr(store, method)

    async def committed_then_cleanup_failed(*args: object, **kwargs: object) -> object:
        await operation(*args, **kwargs)
        raise original

    monkeypatch.setattr(store, method, committed_then_cleanup_failed)
    with pytest.raises(PersistenceError) as caught:
        await session.initialize()
        await session.submit(submission)
    assert caught.value is original
    for read in (lambda: session.current_state, lambda: session.history, session.reasoning_input):
        with pytest.raises(PersistenceError) as poisoned:
            read()
        assert poisoned.value is original
    with pytest.raises(PersistenceError) as retry:
        await session.submit(submission)
    assert retry.value is original
    with pytest.raises(PersistenceError) as reinitialize:
        await session.initialize()
    assert reinitialize.value is original
    assert store.commands == (1 if phase == "delta" else 0)
    if phase == "delta":
        finish = session.trace.read_trace().events[-1]
        assert isinstance(finish, FinishedEvent)
        assert finish.details.status == TRACE_ACTION_ERROR
        assert finish.details.result == UnavailableResult(
            kind="state_transition", observation="unavailable", reason="operation-error",
        )
        assert [d.code for d in finish.details.issues] == [
            OPERATION_ERROR, COMMIT_OUTCOME_UNKNOWN,
        ]
    else:
        assert not session.trace.read_trace().events


@pytest.mark.parametrize("fault", [
    "unknown_before", "unknown_after", "cancelled_after", "receipt_unavailable",
    "receipt_missing", "rejected",
])
async def test_state_failure_trace_distinguishes_uncertainty_from_definitive_rejection(
    fault: str,
) -> None:
    store = MemoryTestStore(fault)
    session, submission = direct_session(store)
    await session.initialize()
    with pytest.raises((PersistenceError, asyncio.CancelledError)) as caught:
        await session.submit(submission)
    finish = session.trace.read_trace().events[-1]
    assert isinstance(finish, FinishedEvent)
    cancelled = isinstance(caught.value, asyncio.CancelledError)
    assert finish.details.status == (TRACE_ACTION_CANCELLED if cancelled else TRACE_ACTION_ERROR)
    assert finish.details.result == UnavailableResult(
        kind="state_transition", observation="unavailable",
        reason=TRACE_CANCELLED_REASON if cancelled else "operation-error",
    )
    expected_codes = ["CANCELLED" if cancelled else OPERATION_ERROR]
    if fault != "rejected":
        expected_codes.append(COMMIT_OUTCOME_UNKNOWN)
    assert [d.code for d in finish.details.issues] == expected_codes
    if cancelled:
        assert COMMIT_OUTCOME_UNKNOWN in caught.value.__notes__
    assert store.commands == 1
