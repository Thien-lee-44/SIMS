"""Application-installed durable B2 registration; no automatic crash continuation.

The database owns State. Cached values are detached confirmed projections for the
existing synchronous request/record builders, not an independently writable State.
"""

import asyncio
from collections.abc import Callable

from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.experiments.b2 import (
    B2StateHistory,
    B2StateSession,
    evidence_registration_delta,
)
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceIngestionService,
    EvidenceRegistration,
    record_from_submission,
)
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError, PostgresStore
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import AddEvidenceRef, DeltaActor, StateDelta
from incident_platform.state.loader import dump_incident_state
from incident_platform.state.model import EvidenceReference, IncidentState
from incident_platform.state.reconstruction import StateReconstructionService
from incident_platform.state.snapshot import (
    InitialSnapshotCheckpoint,
    SnapshotDeltaContract,
    StateSnapshot,
    load_state_snapshot_json,
)
from incident_platform.state.transition import TRANSITION_RULES_VERSION, apply_state_delta
from incident_platform.tracing.model import (
    ComponentActor,
    DeltaRef,
    Diagnostic,
    ReceiptClaim,
    StateBasis,
    StateOperation,
    StateResult,
    UnavailableResult,
)
from incident_platform.tracing.session import TraceSession


class _ObservedEvidence:
    """Observe canonical database results; never authorize writes from a local store."""

    def __init__(self, store: PostgresStore) -> None:
        self.store = store
        self.accepted: dict[str, AcceptedEvidence] = {}

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        result = await self.store.register(accepted, identity)
        if result.status in ("accepted", "duplicate"):
            canonical = result.canonical
            if (canonical.delivery.run_id, canonical.record.evidence_id) != (
                accepted.delivery.run_id, accepted.record.evidence_id
            ):
                raise PersistenceError("STORAGE_INTEGRITY_MISMATCH", "canonical evidence scope differs")
            self.accepted[canonical.record.evidence_id] = canonical
        return result


class DurableB2StateSession:
    """Fresh attempt only. Recovery is separately read-only and cannot dispatch a model."""

    def __init__(
        self, initial_state: IncidentState, *, store: PostgresStore, actor: DeltaActor,
        new_id: Callable[[], str], created_at: Callable[[], str], trace: TraceSession,
    ) -> None:
        if actor != DeltaActor(kind="service", actor_id="b2-state-builder", role=None):
            raise PersistenceError("B2_ACTOR_MISMATCH", "durable automatic registration uses the B2 builder")
        # Reuse the existing strict initial-State and trace-scope gates.
        initial = B2StateSession(
            initial_state, actor=actor, new_delta_id=new_id, created_at=created_at, trace=trace
        ).current_state
        self._initial = self._state = initial
        self.store, self._actor, self._new_id, self._created_at, self.trace = (
            store, actor, new_id, created_at, trace
        )
        self.snapshot_id = new_id()
        self._evidence = _ObservedEvidence(store)
        self._ingestion = EvidenceIngestionService(self._evidence)
        self._deltas: list[StateDelta] = []
        self._ready = False
        self._uncertain = False
        self._unknown_error: PersistenceError | None = None
        self._lock = asyncio.Lock()

    def _certain(self) -> None:
        if self._uncertain:
            if self._unknown_error is None:
                self._unknown_error = CommitOutcomeUnknown()
            raise self._unknown_error

    def _observe_failure(self, error: BaseException) -> None:
        # write_transaction can finish COMMIT but fail during connection cleanup,
        # before the store method returns its value. Treat that outcome as
        # unresolved too, across initial-State, Evidence and Delta writes.
        unresolved = False
        if isinstance(error, PersistenceError) and error.code in (
            "COMMIT_OUTCOME_UNKNOWN", "STORAGE_CLEANUP_FAILED"
        ):
            unresolved = True
            self._unknown_error = error
        if unresolved or "COMMIT_OUTCOME_UNKNOWN" in getattr(
            error, "__notes__", ()
        ):
            self._uncertain = True

    async def initialize(self) -> None:
        async with self._lock:
            await self._initialize()

    async def _initialize(self) -> None:
        self._certain()
        if self._ready:
            raise PersistenceError("B2_SESSION_ALREADY_USED", "durable attempt already initialized")
        try:
            if await self.store.current_state(self._state.run_id, self._state.incident_id) is not None:
                raise PersistenceError("B2_SESSION_ALREADY_USED", "existing State requires explicit recovery")
            snapshot = StateSnapshot(
                schema_id="state_snapshot", schema_version="1.0.0",
                snapshot_id=self.snapshot_id, captured_at=self._created_at(),
                state_binding=bind_incident_state(self._initial),
                delta_contract=SnapshotDeltaContract(
                    schema_id="state_delta", schema_version="1.0.0",
                    transition_rules_version=TRANSITION_RULES_VERSION,
                ),
                checkpoint=InitialSnapshotCheckpoint(kind="initial"), state=self._initial,
            )
            binding = await self.store.register_incident(snapshot)
            if binding != snapshot.state_binding:
                self._uncertain = True
                raise CommitOutcomeUnknown()
            self._ready = True
        except (Exception, asyncio.CancelledError) as error:
            self._observe_failure(error)
            raise

    @property
    def current_state(self) -> IncidentState:
        self._certain()
        return self._state

    @property
    def history(self) -> B2StateHistory:
        self._certain()
        return B2StateHistory(
            self._initial, tuple(self._deltas), self._state, bind_incident_state(self._state),
            tuple(parse_evidence(dump_evidence(e.record)) for e in self._evidence.accepted.values()),
            (), (),
        )

    def reasoning_input(self) -> dict[str, object]:
        self._certain()
        if not self._ready:
            raise PersistenceError("INCIDENT_NOT_REGISTERED", "durable State is not initialized")
        return {
            "current_state": dump_incident_state(self._state),
            "canonical_evidence_records": [
                dump_evidence(self._evidence.accepted[ref.evidence_id].record)
                for ref in self._state.evidence_refs
            ],
        }

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        async with self._lock:
            self._certain()
            if not self._ready:
                raise PersistenceError("INCIDENT_NOT_REGISTERED", "durable State is not initialized")
            if submission.run_id != self._state.run_id:
                return SubmissionResult("rejected", {"code": "CROSS_RUN_EVIDENCE_REFERENCE"})
            try:
                result = await self._ingestion.submit(submission)
                if result.status not in ("accepted", "duplicate"):
                    return result
                # Ingestion has validated the payload and independently selected its
                # canonical record. Only delivered records enter the local projection.
                record = record_from_submission(submission)
                accepted = self._evidence.accepted[record.evidence_id]
                reference = EvidenceReference(
                    run_id=accepted.delivery.run_id, evidence_id=accepted.record.evidence_id
                )
                if reference not in self._state.evidence_refs:
                    delta = evidence_registration_delta(
                        self._state, self._actor, reference,
                        delta_id=self._new_id(), created_at=self._created_at(),
                    )
                    await self._commit(delta)
                return result
            except (Exception, asyncio.CancelledError) as error:
                self._observe_failure(error)
                raise

    async def _commit(self, delta: StateDelta) -> None:
        before = bind_incident_state(self._state)
        receipt_id = self._new_id()
        handle = self.trace.begin(
            actor=ComponentActor(kind="component", component_id="b2-state-builder"),
            basis=StateBasis(kind="incident_state", state=before),
            operation=StateOperation(
                kind="state_transition", operation="commit_delta",
                delta=DeltaRef(schema_id=delta.schema_id, schema_version=delta.schema_version,
                               delta_id=delta.delta_id,
                               transition_rules_version=delta.transition_rules_version),
            ),
        )
        try:
            receipt = await self.store.commit_delta(before, delta, receipt_id=receipt_id)
            # Once COMMIT returned, failure to resolve/verify its observation must not
            # expose an older cached binding as the definitive durable final State.
            self._uncertain = True
            resolved = await self.store.receipt(receipt_id)
            after = apply_state_delta(self._state, delta)
            expected = StateCommitReceipt(receipt_id, before, bind_incident_state(after), delta)
            if receipt != expected or resolved != expected:
                raise CommitOutcomeUnknown()
            self._deltas.append(delta)
            self._state = after
            self._uncertain = False
        except (Exception, asyncio.CancelledError) as error:
            self._observe_failure(error)
            diagnostics: tuple[Diagnostic, ...] = (Diagnostic(
                code="CANCELLED" if isinstance(error, asyncio.CancelledError) else "OPERATION_ERROR",
                location=(), exception_kind=None,
            ),)
            if self._uncertain:
                diagnostics += (Diagnostic(
                    code="COMMIT_OUTCOME_UNKNOWN", location=(), exception_kind=None,
                ),)
            try:
                self.trace.finish(
                    handle, status="cancelled" if isinstance(error, asyncio.CancelledError) else "error",
                    result=UnavailableResult(
                        kind="state_transition", observation="unavailable",
                        reason="cancelled" if isinstance(error, asyncio.CancelledError) else "operation-error",
                    ),
                    diagnostics=diagnostics,
                )
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - original failure wins
                error.add_note("durable B2 State failure recording failed")
            raise
        self.trace.finish(
            handle, status="succeeded",
            result=StateResult(kind="state_transition", observation="available", after=expected.after,
                               commitment=ReceiptClaim(status="receipt", receipt_id=receipt_id)),
        )


async def recover_b2_history(
    store: PostgresStore, *, snapshot_id: str, target: StateBinding,
) -> B2StateHistory:
    """Read an explicit confirmed target; this neither repairs heads nor resumes inference."""
    view = await store.load_history(snapshot_id, target)
    replayed = StateReconstructionService(view).reconstruct(snapshot_id, target)
    snapshot = load_state_snapshot_json(view.records[0].snapshot_json)
    if snapshot.state.state_version != 0:
        raise PersistenceError("INITIAL_STATE_REQUIRED", "B2 history requires its original initial State")
    B2StateSession(
        snapshot.state, actor=DeltaActor(kind="service", actor_id="b2-state-builder", role=None),
        new_delta_id=lambda: "unused", created_at=lambda: "unused",
    )
    if any(
        len(delta.changes) != 1 or not isinstance(delta.changes[0], AddEvidenceRef)
        or delta.actor != DeltaActor(kind="service", actor_id="b2-state-builder", role=None)
        for delta in view.deltas
    ):
        raise PersistenceError("UNSUPPORTED_B2_HISTORY", "recovery requires automatic B2 registration history")
    evidence = []
    for reference in replayed.state.evidence_refs:
        accepted = await store.evidence(reference.run_id, reference.evidence_id)
        if accepted is None:
            raise PersistenceError("STORAGE_INTEGRITY_MISMATCH", "retained State evidence is unavailable")
        evidence.append(accepted.record)
    return B2StateHistory(snapshot.state, view.deltas, replayed.state, target, tuple(evidence), (), ())
