"""Save evidence through the database and read back confirmed state."""

import asyncio
from collections.abc import Callable
from typing import Self

from incident_platform.contracts.reply_check_codes import CROSS_RUN_EVIDENCE_REFERENCE
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceIngestionService,
    EvidenceRegistration,
    record_from_submission,
)
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError, PostgresStore
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    INCIDENT_NOT_REGISTERED,
    INITIAL_STATE_REQUIRED,
    STORAGE_CLEANUP_FAILED,
    STORAGE_INTEGRITY_MISMATCH,
)
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    SubmissionResult,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.change_error_codes import (
    STATE_SESSION_ACTOR_MISMATCH,
    STATE_SESSION_ALREADY_USED,
)
from incident_platform.state.delta import AddEvidenceRef, DeltaActor, StateDelta
from incident_platform.state.evidence_session import (
    STATE_BUILDER_ID,
    EvidenceStateHistory,
    EvidenceStateSession,
    state_reasoning_input,
)
from incident_platform.state.model import EvidenceReference, IncidentState
from incident_platform.state.rebuild import StateRebuilder
from incident_platform.state.saved_state import (
    SAVED_STATE_KIND,
    InitialStateCheckpoint,
    SavedIncidentState,
    SavedStateDeltaRules,
    load_saved_state_json,
)
from incident_platform.state.transition import (
    OPEN_INCIDENT_CHANGE_RULE,
    apply_state_delta,
    evidence_registration_delta,
)
from incident_platform.tracing.errors import ACTION_CANCELLED_CODE, OPERATION_ERROR
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    TRACE_ERROR_REASON,
    ActionIssue,
    ComponentActor,
    DeltaRef,
    ReceiptClaim,
    StateBasis,
    StateOperation,
    StateResult,
    UnavailableResult,
)
from incident_platform.tracing.session import TraceSession


class _ObservedEvidence:
    """Read confirmed results from the incident state store."""

    def __init__(self, store: PostgresStore) -> None:
        self.store = store
        self.accepted: dict[str, AcceptedEvidence] = {}

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        result = await self.store.register(accepted, identity)
        if result.status in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE):
            saved = result.saved
            if (saved.delivery.run_id, saved.record.evidence_id) != (
                accepted.delivery.run_id, accepted.record.evidence_id
            ):
                raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The saved evidence belongs to another run or report.")
            self.accepted[saved.record.evidence_id] = saved
        return result


class SavedEvidenceStateSession:
    """Save state while starting a new attempt."""

    def __init__(
        self, initial_state: IncidentState, *, store: PostgresStore, actor: DeltaActor,
        new_id: Callable[[], str], created_at: Callable[[], str], trace: TraceSession,
    ) -> None:
        if actor != DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None):
            raise PersistenceError(STATE_SESSION_ACTOR_MISMATCH, "durable automatic registration uses the B2 builder")
        # Reuse the existing strict initial-State and trace-scope gates.
        initial = EvidenceStateSession(
            initial_state, actor=actor, new_delta_id=new_id, created_at=created_at, trace=trace
        ).current_state
        self._initial = self._state = initial
        self.store, self._actor, self._new_id, self._created_at, self.trace = (
            store, actor, new_id, created_at, trace
        )
        self.saved_state_id = new_id()
        self._evidence = _ObservedEvidence(store)
        self._ingestion = EvidenceIngestionService(self._evidence)
        self._deltas: list[StateDelta] = []
        self._ready = False
        self._uncertain = False
        self._unknown_error: PersistenceError | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def for_ingestion(
        cls,
        initial_state: IncidentState,
        *,
        store: PostgresStore,
        new_id: Callable[[], str],
        created_at: Callable[[], str],
        trace: TraceSession,
    ) -> Self:
        """Give the caller a session ID before the first database write."""
        return cls(
            initial_state,
            store=store,
            actor=DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None),
            new_id=new_id,
            created_at=created_at,
            trace=trace,
        )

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
            COMMIT_OUTCOME_UNKNOWN, STORAGE_CLEANUP_FAILED
        ):
            unresolved = True
            self._unknown_error = error
        if unresolved or COMMIT_OUTCOME_UNKNOWN in getattr(
            error, "__notes__", ()
        ):
            self._uncertain = True

    async def initialize(self) -> None:
        async with self._lock:
            await self._initialize()

    async def _initialize(self) -> None:
        self._certain()
        if self._ready:
            raise PersistenceError(STATE_SESSION_ALREADY_USED, "durable attempt already initialized")
        try:
            if await self.store.current_state(self._state.run_id, self._state.incident_id) is not None:
                raise PersistenceError(STATE_SESSION_ALREADY_USED, "existing State requires explicit recovery")
            state_at_start = SavedIncidentState(
                schema_id=SAVED_STATE_KIND,
                saved_state_id=self.saved_state_id, saved_at=self._created_at(),
                state_binding=bind_incident_state(self._initial),
                delta_contract=SavedStateDeltaRules(
                    schema_id="state_delta",
                    change_rule=OPEN_INCIDENT_CHANGE_RULE,
                ),
                checkpoint=InitialStateCheckpoint(kind="initial"), state=self._initial,
            )
            binding = await self.store.register_incident(state_at_start)
            if binding != state_at_start.state_binding:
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
    def history(self) -> EvidenceStateHistory:
        self._certain()
        return EvidenceStateHistory(
            self._initial, tuple(self._deltas), self._state, bind_incident_state(self._state),
            tuple(parse_evidence(dump_evidence(e.record)) for e in self._evidence.accepted.values()),
            (), (),
        )

    def reasoning_input(self) -> dict[str, object]:
        self._certain()
        if not self._ready:
            raise PersistenceError(INCIDENT_NOT_REGISTERED, "durable State is not initialized")
        return state_reasoning_input(
            self._state,
            (self._evidence.accepted[ref.evidence_id].record for ref in self._state.evidence_refs),
        )

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        async with self._lock:
            self._certain()
            if not self._ready:
                raise PersistenceError(INCIDENT_NOT_REGISTERED, "durable State is not initialized")
            if submission.run_id != self._state.run_id:
                return SubmissionResult(SUBMISSION_REJECTED, {"code": CROSS_RUN_EVIDENCE_REFERENCE})
            try:
                result = await self._ingestion.submit(submission)
                if result.status not in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE):
                    return result
                # Ingestion has validated the payload and independently selected its
                # accepted record. Add only evidence that arrived.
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
            actor=ComponentActor(kind="component", component_id=STATE_BUILDER_ID),
            basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=before),
            operation=StateOperation(
                kind="state_transition", operation="commit_delta",
                delta=DeltaRef(schema_id=delta.schema_id,
                               delta_id=delta.delta_id,
                               change_rule=delta.change_rule),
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
            issues: tuple[ActionIssue, ...] = (ActionIssue(
                code=ACTION_CANCELLED_CODE if isinstance(error, asyncio.CancelledError) else OPERATION_ERROR,
                location=(), exception_kind=None,
            ),)
            if self._uncertain:
                issues += (ActionIssue(
                    code=COMMIT_OUTCOME_UNKNOWN, location=(), exception_kind=None,
                ),)
            try:
                self.trace.finish(
                    handle, status=TRACE_ACTION_CANCELLED if isinstance(error, asyncio.CancelledError) else TRACE_ACTION_ERROR,
                    result=UnavailableResult(
                        kind="state_transition", observation="unavailable",
                        reason=TRACE_CANCELLED_REASON if isinstance(error, asyncio.CancelledError) else TRACE_ERROR_REASON,
                    ),
                    issues=issues,
                )
            # Report the state change error if writing the trace also fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                error.add_note("durable B2 State failure recording failed")
            raise
        self.trace.finish(
            handle, status=TRACE_ACTION_SUCCEEDED,
            result=StateResult(kind="state_transition", observation="available", after=expected.after,
                               commitment=ReceiptClaim(status="receipt", receipt_id=receipt_id)),
        )


async def recover_b2_history(
    store: PostgresStore, *, saved_state_id: str, target: StateBinding,
) -> EvidenceStateHistory:
    """Read an explicit confirmed target; this neither repairs heads nor resumes inference."""
    view = await store.load_history(saved_state_id, target)
    replayed = StateRebuilder(view).rebuild(saved_state_id, target)
    state_at_start = load_saved_state_json(view.records[0].state_bytes)
    if state_at_start.state.state_version != 0:
        raise PersistenceError(INITIAL_STATE_REQUIRED, "B2 history requires its original initial State")
    EvidenceStateSession(
        state_at_start.state, actor=DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None),
        new_delta_id=lambda: "unused", created_at=lambda: "unused",
    )
    if any(
        len(delta.changes) != 1 or not isinstance(delta.changes[0], AddEvidenceRef)
        or delta.actor != DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None)
        for delta in view.deltas
    ):
        raise PersistenceError("UNSUPPORTED_B2_HISTORY", "recovery requires automatic B2 registration history")
    evidence = []
    for reference in replayed.state.evidence_refs:
        accepted = await store.evidence(reference.run_id, reference.evidence_id)
        if accepted is None:
            raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "saved State evidence is unavailable")
        evidence.append(accepted.record)
    return EvidenceStateHistory(state_at_start.state, view.deltas, replayed.state, target, tuple(evidence), (), ())
