"""Build incident state from reports accepted during a run."""

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Final

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.reply_check_codes import CROSS_RUN_EVIDENCE_REFERENCE
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.state_updates import (
    DtContextTransition,
    apply_dt_context_delta,
)
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    SubmissionResult,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.source_interfaces import SopSourceReader
from incident_platform.sop.state_updates import (
    SopMissingInformationTransition,
    apply_sop_missing_information_delta,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.change_error_codes import (
    DUPLICATE_DELTA_ID,
    INVALID_SESSION_START_STATE,
    STATE_SESSION_ACTOR_MISMATCH,
    STATE_SESSION_ALREADY_USED,
    STATE_SESSION_CONTEXT_UNVERIFIED,
    STATE_SESSION_EVIDENCE_MISSING,
)
from incident_platform.state.delta import (
    DeltaActor,
    SetDigitalTwinContext,
    SetSopApplicability,
    StateDelta,
    revalidate_state_delta,
)
from incident_platform.state.loader import dump_incident_state, parse_incident_state
from incident_platform.state.model import EvidenceReference, IncidentState
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.transition import (
    StateTransitionError,
    apply_state_delta,
    evidence_registration_delta,
)
from incident_platform.tracing.errors import ACTION_CANCELLED_CODE, INVALID_RESULT, OPERATION_ERROR
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_REJECTED,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    TRACE_ERROR_REASON,
    TRACE_REJECTED_REASON,
    ActionIssue,
    ComponentActor,
    DeltaRef,
    NotCommitted,
    StateBasis,
    StateOperation,
    StateResult,
    UnavailableResult,
)
from incident_platform.tracing.session import TraceSession

STATE_BUILDER_ID: Final = "b2-state-builder"


def state_reasoning_input(
    state: IncidentState, records: Iterable[AnyEvidenceRecord],
) -> dict[str, object]:
    """Write the state and the already checked records selected for it."""
    return {
        "current_state": dump_incident_state(state),
        "stored_evidence_records": [dump_evidence(record) for record in records],
    }


@dataclass(frozen=True)
class EvidenceStateHistory:
    """Links to existing saved records."""

    initial_state: IncidentState
    accepted_deltas: tuple[StateDelta, ...]
    current_state: IncidentState
    final_binding: StateBinding
    stored_evidence_records: tuple[AnyEvidenceRecord, ...]
    verified_dt_contexts: tuple[DtContextTransition, ...]
    verified_sop_evaluations: tuple[SopMissingInformationTransition, ...]


class EvidenceStateSession:
    """Keep the official state for one run. Create a new session for each attempt.

    Actor identity and initial domain declarations come from the trusted caller.
    Neither scenario metadata nor model output can authorize the actor. All evidence
    companions are selected from this session's store of accepted reports.
    """

    def __init__(
        self,
        initial_state: IncidentState,
        *,
        actor: DeltaActor,
        new_delta_id: Callable[[], str],
        created_at: Callable[[], str],
        trace: TraceSession | None = None,
    ) -> None:
        root = parse_incident_state(dump_incident_state(initial_state))
        if root.state_version != 0 or root.evidence_refs:
            _reject(INVALID_SESSION_START_STATE, "A state session starts before any reports have been accepted.")
        if root.sop_applicability or root.digital_twin_context_refs:
            _reject(
                STATE_SESSION_CONTEXT_UNVERIFIED, "Read SOP and Digital Twin data through the services that check their sources."
            )
        self._initial = self._state = root
        self._actor = DeltaActor.model_validate(actor)
        self._new_delta_id = new_delta_id
        self._created_at = created_at
        if trace is not None:
            run_id, _, incident_id = trace.context_ids
            if (run_id, incident_id) != (root.run_id, root.incident_id):
                _reject("B2_TRACE_SCOPE_MISMATCH", "The trace must belong to this incident run.")
        self._trace = trace
        self._store = InMemoryEvidenceStore()
        self._ingestion = EvidenceIngestionService(self._store)
        self._deltas: list[StateDelta] = []
        self._contexts: list[DtContextTransition] = []
        self._evaluations: list[SopMissingInformationTransition] = []
        self._lock = asyncio.Lock()
        self._scenario_started = False

    @property
    def current_state(self) -> IncidentState:
        return self._state

    @property
    def history(self) -> EvidenceStateHistory:
        binding = bind_incident_state(self._state)
        deltas = tuple(self._deltas)
        replay_state_deltas(self._initial, deltas, expected_state_hash=binding.state_hash.value)
        return EvidenceStateHistory(
            self._initial,
            deltas,
            self._state,
            binding,
            tuple(item.record for item in self._store.accepted),
            tuple(self._contexts),
            tuple(self._evaluations),
        )

    def begin_scenario(self) -> None:
        if self._scenario_started or self._store.accepted or self._deltas:
            _reject(STATE_SESSION_ALREADY_USED, "each scenario attempt needs a new state session")
        self._scenario_started = True

    def reasoning_input(self) -> dict[str, object]:
        """Return the incident state and its checked source records."""
        return state_reasoning_input(self._state, self._selected_evidence_records())

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        async with self._lock:
            if submission.run_id != self._state.run_id:
                return SubmissionResult(SUBMISSION_REJECTED, {"code": CROSS_RUN_EVIDENCE_REFERENCE})
            result = await self._ingestion.submit(submission)
            if result.status != SUBMISSION_ACCEPTED:
                return result
            accepted = self._store.accepted[-1]
            reference = EvidenceReference(
                run_id=accepted.delivery.run_id, evidence_id=accepted.record.evidence_id
            )
            delta = evidence_registration_delta(
                self._state, self._actor, reference,
                delta_id=self._new_delta_id(), created_at=self._created_at(),
            )
            self._accept_evidence_delta(delta)
            return result

    def _accept_evidence_delta(self, delta: StateDelta) -> None:
        """Bracket actual automatic transition evaluation, never claim durable commitment."""
        trace = self._trace
        if trace is None:
            self.accept_delta(delta)
            return
        handle = trace.begin(
            actor=ComponentActor(kind="component", component_id=STATE_BUILDER_ID),
            basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=bind_incident_state(self._state)),
            operation=StateOperation(
                kind="state_transition", operation="evaluate_delta",
                delta=DeltaRef(
                    schema_id=delta.schema_id,
                    delta_id=delta.delta_id, change_rule=delta.change_rule,
                ),
            ),
        )
        try:
            self.accept_delta(delta)
        except (Exception, asyncio.CancelledError) as error:
            cancelled = isinstance(error, asyncio.CancelledError)
            rejected = isinstance(error, StateTransitionError)
            try:
                trace.finish(
                    handle,
                    status=TRACE_ACTION_CANCELLED if cancelled else TRACE_ACTION_REJECTED if rejected else TRACE_ACTION_ERROR,
                    result=UnavailableResult(
                        kind="state_transition", observation="unavailable",
                        reason=(TRACE_CANCELLED_REASON if cancelled else TRACE_REJECTED_REASON
                                if rejected else TRACE_ERROR_REASON),
                    ),
                    issues=(ActionIssue(
                        code=ACTION_CANCELLED_CODE if cancelled else INVALID_RESULT if rejected
                        else OPERATION_ERROR, location=(), exception_kind=None,
                    ),),
                )
            # Report the state change error if writing the trace also fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                error.add_note("Could not record the state change failure.")
            raise
        trace.finish(
            handle, status=TRACE_ACTION_SUCCEEDED,
            result=StateResult(
                kind="state_transition", observation="available",
                after=bind_incident_state(self._state),
                commitment=NotCommitted(status="not-committed"),
            ),
        )

    def accept_delta(self, delta: StateDelta) -> None:
        """Apply a proposed change after checking its actor and evidence."""
        checked = self._check_delta(delta)
        if any(
            isinstance(change, SetDigitalTwinContext | SetSopApplicability)
            for change in checked.changes
        ):
            _reject(STATE_SESSION_CONTEXT_UNVERIFIED, "Use the checked source services to update SOP and Digital Twin data.")
        self._record_change(checked, apply_state_delta(self._state, checked))

    def accept_dt_context(
        self, delta: StateDelta, reference: object, *, context_service: ContextService
    ) -> None:
        checked = self._check_delta(delta)
        result = apply_dt_context_delta(
            self._state, checked, reference, context_service=context_service
        )
        self._record_change(result.delta, result.state)
        self._contexts.append(result)

    def accept_sop_missing_information(
        self,
        delta: StateDelta,
        evaluation: SopEvaluation,
        *,
        source_reader: SopSourceReader,
        context_service: ContextService | None = None,
    ) -> None:
        checked = self._check_delta(delta)
        result = apply_sop_missing_information_delta(
            self._state,
            checked,
            evaluation,
            source_reader=source_reader,
            context_service=context_service,
        )
        self._record_change(result.delta, result.state)
        self._evaluations.append(result)

    def _check_delta(self, delta: StateDelta) -> StateDelta:
        checked = revalidate_state_delta(delta)
        if checked.actor != self._actor:
            _reject(
                STATE_SESSION_ACTOR_MISMATCH, "the proposal actor differs from the trusted session actor"
            )
        if any(previous.delta_id == checked.delta_id for previous in self._deltas):
            _reject(DUPLICATE_DELTA_ID, "an accepted delta ID cannot be reused")
        available = {
            (item.delivery.run_id, item.record.evidence_id) for item in self._store.accepted
        }
        for _, reference in checked._evidence_refs():
            if (reference.run_id, reference.evidence_id) not in available:
                _reject(
                    STATE_SESSION_EVIDENCE_MISSING,
                    "a proposal may cite only this run's accepted evidence",
                )
        return checked

    def _record_change(self, delta: StateDelta, state: IncidentState) -> None:
        self._deltas.append(delta)
        self._state = state

    def _selected_evidence_records(self) -> tuple[AnyEvidenceRecord, ...]:
        accepted_by_id = {
            (item.delivery.run_id, item.record.evidence_id): item.record
            for item in self._store.accepted
        }
        # Registration order keeps the delivered normalized evidence sequence.
        selected = {
            (reference.run_id, reference.evidence_id) for reference in self._state.evidence_refs
        }
        if not selected.issubset(accepted_by_id):
            _reject(
                STATE_SESSION_EVIDENCE_MISSING, "Each evidence ID in the incident state must be in this run's saved reports."
            )
        return tuple(record for key, record in accepted_by_id.items() if key in selected)


def _reject(code: str, message: str) -> None:
    raise StateTransitionError((ContractViolation(code, (), message),))
