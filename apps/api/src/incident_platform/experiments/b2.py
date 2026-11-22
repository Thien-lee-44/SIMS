"""Run-local B2 evidence-to-State execution using the accepted transition engine.

Only evidence registration is automatic. Domain interpretations and SOP/DT updates
remain explicit proposals; this process-local artifact path is not durable recovery
or full B2 baseline acceptance (#104/#105).
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from incident_platform.contracts.errors import ContractViolation
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.state_integration import (
    DtContextTransition,
    apply_dt_context_delta,
)
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)
from incident_platform.scenario.runner import (
    CatalogSource,
    Clock,
    Monotonic,
    RunRequest,
    ScenarioRunRecord,
    run_scenario,
)
from incident_platform.scenario.scheduler import (
    EvidenceSubmission,
    ReplayConfig,
    SubmissionResult,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.source_context import SopSourceReader
from incident_platform.sop.state_integration import (
    SopMissingInformationTransition,
    apply_sop_missing_information_delta,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import (
    DeltaActor,
    SetDigitalTwinContext,
    SetSopApplicability,
    StateDelta,
    parse_state_delta,
    revalidate_state_delta,
)
from incident_platform.state.loader import dump_incident_state, parse_incident_state
from incident_platform.state.model import EvidenceReference, IncidentState
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.transition import (
    TRANSITION_RULES_VERSION,
    StateTransitionError,
    apply_state_delta,
)
from incident_platform.tracing.model import (
    ComponentActor,
    DeltaRef,
    Diagnostic,
    NotCommitted,
    StateBasis,
    StateOperation,
    StateResult,
    UnavailableResult,
)
from incident_platform.tracing.session import TraceSession


def evidence_registration_delta(
    state: IncidentState, actor: DeltaActor, reference: EvidenceReference, *,
    delta_id: str, created_at: str,
) -> StateDelta:
    """The existing B2 automatic projection, shared by local and durable execution."""
    return parse_state_delta(
        {
            "schema_id": "state_delta",
            "schema_version": "1.0.0",
            "delta_id": delta_id,
            "run_id": state.run_id,
            "incident_id": state.incident_id,
            "from_state_version": state.state_version,
            "to_state_version": state.state_version + 1,
            "actor": actor.model_dump(mode="json"),
            "cause": "Canonical evidence accepted by the run ingestion boundary.",
            "created_at": created_at,
            "transition_rules_version": TRANSITION_RULES_VERSION,
            "references": {
                "evidence_refs": [reference.model_dump(mode="json")],
                "sop_refs": [],
                "digital_twin_refs": [],
            },
            "changes": [
                {
                    "op": "add_evidence_ref",
                    "evidence_ref": reference.model_dump(mode="json"),
                }
            ],
        }
    )


@dataclass(frozen=True)
class B2StateHistory:
    """Retained existing artifacts, without introducing a serialized schema family."""

    initial_state: IncidentState
    accepted_deltas: tuple[StateDelta, ...]
    current_state: IncidentState
    final_binding: StateBinding
    canonical_evidence_records: tuple[AnyEvidenceRecord, ...]
    verified_dt_contexts: tuple[DtContextTransition, ...]
    verified_sop_evaluations: tuple[SopMissingInformationTransition, ...]


@dataclass(frozen=True)
class B2StateExecution:
    scenario_run: ScenarioRunRecord
    history: B2StateHistory

    @property
    def succeeded(self) -> bool:
        return self.scenario_run.execution_status == "completed" and all(
            outcome.result.status != "rejected" for outcome in self.scenario_run.outcomes
        )


class B2StateSession:
    """Own one run's canonical State; use a fresh instance for every attempt.

    Actor identity and initial domain declarations come from the trusted caller.
    Neither scenario metadata nor model output can authorize the actor. All evidence
    companions are selected from this session's private canonical ingestion store.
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
            _reject("INVALID_B2_INITIAL_STATE", "B2 starts at version zero before any evidence")
        if root.sop_applicability or root.digital_twin_context_refs:
            _reject(
                "UNVERIFIED_B2_CONTEXT", "SOP/DT context enters through verified source adapters"
            )
        self._initial = self._state = root
        self._actor = DeltaActor.model_validate(actor)
        self._new_delta_id = new_delta_id
        self._created_at = created_at
        if trace is not None:
            run_id, _, incident_id = trace.context_ids
            if (run_id, incident_id) != (root.run_id, root.incident_id):
                _reject("B2_TRACE_SCOPE_MISMATCH", "trace must belong to this State session")
        self._trace = trace
        self._store = InMemoryEvidenceCanonicalStore()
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
    def history(self) -> B2StateHistory:
        binding = bind_incident_state(self._state)
        deltas = tuple(self._deltas)
        replay_state_deltas(self._initial, deltas, expected_state_hash=binding.state_hash.value)
        return B2StateHistory(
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
            _reject("B2_SESSION_ALREADY_USED", "each scenario attempt needs a fresh State session")
        self._scenario_started = True

    def reasoning_input(self) -> dict[str, object]:
        """State plus its resolved source records; never scenario delivery metadata."""
        return {
            "current_state": dump_incident_state(self._state),
            "canonical_evidence_records": [
                dump_evidence(record) for record in self._canonical_records()
            ],
        }

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        async with self._lock:
            if submission.run_id != self._state.run_id:
                return SubmissionResult("rejected", {"code": "CROSS_RUN_EVIDENCE_REFERENCE"})
            result = await self._ingestion.submit(submission)
            if result.status != "accepted":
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
            actor=ComponentActor(kind="component", component_id="b2-state-builder"),
            basis=StateBasis(kind="incident_state", state=bind_incident_state(self._state)),
            operation=StateOperation(
                kind="state_transition", operation="evaluate_delta",
                delta=DeltaRef(
                    schema_id=delta.schema_id, schema_version=delta.schema_version,
                    delta_id=delta.delta_id, transition_rules_version=delta.transition_rules_version,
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
                    status="cancelled" if cancelled else "rejected" if rejected else "error",
                    result=UnavailableResult(
                        kind="state_transition", observation="unavailable",
                        reason=("cancelled" if cancelled else "rejected-before-result"
                                if rejected else "operation-error"),
                    ),
                    diagnostics=(Diagnostic(
                        code="CANCELLED" if cancelled else "INVALID_RESULT" if rejected
                        else "OPERATION_ERROR", location=(), exception_kind=None,
                    ),),
                )
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - original failure wins
                error.add_note("B2 State transition failure recording failed")
            raise
        trace.finish(
            handle, status="succeeded",
            result=StateResult(
                kind="state_transition", observation="available",
                after=bind_incident_state(self._state),
                commitment=NotCommitted(status="not-committed"),
            ),
        )

    def accept_delta(self, delta: StateDelta) -> None:
        """Accept an explicit domain proposal, with no automatic semantic derivation."""
        checked = self._check_delta(delta)
        if any(
            isinstance(change, SetDigitalTwinContext | SetSopApplicability)
            for change in checked.changes
        ):
            _reject("UNVERIFIED_B2_CONTEXT", "SOP/DT updates require verified source adapters")
        self._retain(checked, apply_state_delta(self._state, checked))

    def accept_dt_context(
        self, delta: StateDelta, reference: object, *, context_service: ContextService
    ) -> None:
        checked = self._check_delta(delta)
        result = apply_dt_context_delta(
            self._state, checked, reference, context_service=context_service
        )
        self._retain(result.delta, result.state)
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
        self._retain(result.delta, result.state)
        self._evaluations.append(result)

    def _check_delta(self, delta: StateDelta) -> StateDelta:
        checked = revalidate_state_delta(delta)
        if checked.actor != self._actor:
            _reject(
                "B2_ACTOR_MISMATCH", "the proposal actor differs from the trusted session actor"
            )
        if any(previous.delta_id == checked.delta_id for previous in self._deltas):
            _reject("DUPLICATE_DELTA_ID", "an accepted delta ID cannot be reused")
        available = {
            (item.delivery.run_id, item.record.evidence_id) for item in self._store.accepted
        }
        for _, reference in checked._evidence_refs():
            if (reference.run_id, reference.evidence_id) not in available:
                _reject(
                    "UNAVAILABLE_B2_EVIDENCE",
                    "a proposal may cite only this run's already delivered canonical evidence",
                )
        return checked

    def _retain(self, delta: StateDelta, state: IncidentState) -> None:
        self._deltas.append(delta)
        self._state = state

    def _canonical_records(self) -> tuple[AnyEvidenceRecord, ...]:
        canonical = {
            (item.delivery.run_id, item.record.evidence_id): item.record
            for item in self._store.accepted
        }
        # Registration order preserves the delivered normalized evidence sequence.
        selected = {
            (reference.run_id, reference.evidence_id) for reference in self._state.evidence_refs
        }
        if not selected.issubset(canonical):
            _reject(
                "UNAVAILABLE_B2_EVIDENCE", "State references must resolve in its canonical store"
            )
        return tuple(record for key, record in canonical.items() if key in selected)


async def run_b2_state_scenario(
    catalog: CatalogSource,
    request: RunRequest,
    session: B2StateSession,
    replay_config: ReplayConfig,
    *,
    clock: Clock,
    monotonic: Monotonic,
) -> B2StateExecution:
    """Run the existing scenario executor and retain failures alongside replayable State."""
    session.begin_scenario()
    record = await run_scenario(
        catalog,
        request,
        session,
        replay_config,
        clock=clock,
        monotonic=monotonic,
        new_run_id=lambda: session.current_state.run_id,
    )
    return B2StateExecution(record, session.history)


def _reject(code: str, message: str) -> None:
    raise StateTransitionError((ContractViolation(code, (), message),))
