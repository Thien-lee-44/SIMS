"""Read the source calls and state changes saved for a run.

Use the source and receipt readers chosen by the application."""

import asyncio
from dataclasses import dataclass
from typing import Literal

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.source_state_changes import (
    SAVE_DIGITAL_TWIN_CONTEXT,
    SAVE_SOP_APPLICABILITY,
    SAVE_SOP_MISSING,
)
from incident_platform.digital_twin.context import parse_dt_context
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError, PostgresStore
from incident_platform.persistence.associations import AcceptedAuditArtifact, artifact_identity
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    INITIAL_STATE_REQUIRED,
    TOOL_SESSION_UNRESOLVED,
)
from incident_platform.persistence.records import StateCommitReceipt, checked_id, source_document
from incident_platform.persistence.tool_commands import SavedToolResult
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import (
    STATE_DELTA_KIND,
    AddEvidenceRef,
    DeltaActor,
    IncrementRoutingCounter,
    SetDigitalTwinContext,
    StateDelta,
    parse_state_delta,
)
from incident_platform.state.evidence_session import STATE_BUILDER_ID, EvidenceStateSession
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.loader import load_incident_state_json, parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.rebuild import StateRebuilder
from incident_platform.state.saved_state import load_saved_state_json
from incident_platform.state.transition import apply_state_delta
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


def _copy_receipt(receipt: StateCommitReceipt) -> StateCommitReceipt:
    if type(receipt) is not StateCommitReceipt:
        raise TypeError("exact committed receipt required")
    return StateCommitReceipt(
        checked_id(receipt.receipt_id),
        StateBinding.model_validate(source_document(receipt.before)),
        StateBinding.model_validate(source_document(receipt.after)),
        parse_state_delta(source_document(receipt.delta)),
    )


def _copy_audit(audit: AcceptedAuditArtifact) -> AcceptedAuditArtifact:
    artifact = (
        parse_sop_evaluation(audit.artifact) if isinstance(audit.artifact, SopEvaluation)
        else parse_dt_context(source_document(audit.artifact))
    )
    _raw, expected, binding = artifact_identity(artifact)
    reference = type(expected).model_validate(source_document(audit.reference))
    receipt = _copy_receipt(audit.receipt)
    if reference != expected or binding != receipt.before:
        raise PersistenceError("TOOL_HISTORY_AUDIT", "audit identity differs from its actual transition")
    return AcceptedAuditArtifact(receipt, artifact, reference)


@dataclass(frozen=True)
class CommittedToolHistory:
    initial_state: IncidentState
    current_state: IncidentState
    receipts: tuple[StateCommitReceipt, ...]
    audit_artifacts: tuple[AcceptedAuditArtifact, ...]


async def recover_tool_history(
    store: PostgresStore,
    *,
    saved_state_id: str,
    target: StateBinding,
    receipt_ids: tuple[str, ...],
) -> CommittedToolHistory:
    """Read every earlier state change and its separate audit entries in order.

    Receipt IDs are lookup selectors, not authority. The actual store resolves each
    receipt and accepted artifact; an exported record cannot replace a lookup in that store.
    Recovery is read-only and never automatically redispatches an uncertain call.
    """
    selected = tuple(checked_id(identity) for identity in receipt_ids)
    target = StateBinding.model_validate(source_document(target))
    saved_state_id = checked_id(saved_state_id)
    if len(set(selected)) != len(selected):
        raise PersistenceError("TOOL_HISTORY_RECEIPTS", "receipt selection contains duplicates")
    view = await store.load_history(saved_state_id, target)
    reconstructed = StateRebuilder(view).rebuild(saved_state_id, target)
    if len(view.records) != 1 or len(selected) != len(view.deltas):
        raise PersistenceError(
            "TOOL_HISTORY_INCOMPLETE", "complete initial history and receipts required"
        )
    initial = load_saved_state_json(view.records[0].state_bytes).state
    if initial.state_version != 0:
        raise PersistenceError(
            INITIAL_STATE_REQUIRED, "tool history needs the original version zero"
        )
    # Reuse exact approved B2 initial-declaration constraints, not a new State shape.
    EvidenceStateSession(
        initial,
        actor=DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None),
        new_delta_id=lambda: "unused",
        created_at=lambda: "unused",
    )
    receipts: list[StateCommitReceipt] = []
    audits: list[AcceptedAuditArtifact] = []
    before = bind_incident_state(initial)
    domain_started = False
    for identity, delta in zip(selected, view.deltas, strict=True):
        resolved_receipt = await store.receipt(identity)
        receipt = _copy_receipt(resolved_receipt) if resolved_receipt is not None else None
        if (
            receipt is None
            or receipt.receipt_id != identity
            or receipt.before != before
            or receipt.delta != delta
        ):
            raise PersistenceError(
                "TOOL_HISTORY_RECEIPTS", "resolved receipt differs from ordered history"
            )
        saved = await store.state_at(StateBinding.model_validate(source_document(receipt.after)))
        if bind_incident_state(saved) != receipt.after:
            raise PersistenceError("TOOL_HISTORY_RECEIPTS", "receipt final State is unavailable")
        resolved_audit = await store.accepted_artifact(identity)
        audit = _copy_audit(resolved_audit) if resolved_audit is not None else None
        registration = len(delta.changes) == 1 and isinstance(delta.changes[0], AddEvidenceRef)
        if registration:
            if (
                domain_started
                or audit is not None
                or delta.actor != DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None)
            ):
                raise PersistenceError(
                    "TOOL_HISTORY_ORDER", "registration prefix differs from the installed builder"
                )
        else:
            domain_started = True
            if audit is None or audit.receipt != receipt:
                raise PersistenceError(
                    "TOOL_HISTORY_AUDIT", "source update lacks an actual accepted audit association"
                )
            if isinstance(audit.artifact, DtContext):
                if audit.artifact.query.state != before or not any(
                    isinstance(c, SetDigitalTwinContext | IncrementRoutingCounter) for c in delta.changes
                ):
                    raise PersistenceError(
                        "TOOL_HISTORY_AUDIT", "The saved Digital Twin check does not match the state used for the change."
                    )
            elif isinstance(audit.artifact, SopEvaluation):
                if audit.artifact.input.state != before:
                    raise PersistenceError(
                        "TOOL_HISTORY_AUDIT", "SOP audit differs from original transition basis"
                    )
            else:
                raise PersistenceError("TOOL_HISTORY_AUDIT", "unsupported accepted source artifact")
            proof = await store.read_saved_tool_result(identity)
            if proof.receipt != receipt or artifact_identity(proof.production.artifact)[0] != artifact_identity(audit.artifact)[0]:
                raise PersistenceError("TOOL_HISTORY_AUDIT", "The saved command record differs from the source audit.")
            audits.append(audit)
        receipts.append(receipt)
        before = receipt.after
    if before != target:
        raise PersistenceError(
            "TOOL_HISTORY_INCOMPLETE", "receipt chain does not reach exact requested target"
        )
    return CommittedToolHistory(initial, reconstructed.state, tuple(receipts), tuple(audits))


class DurableToolStateSession:
    """Read confirmed state from the store.

    Every attempted command records its selected receipt before awaiting storage.
    Any interruption leaves the session unusable until an explicit
    store lookup resolves the outcome. There is no automatic command/model retry.
    """

    def __init__(self, store: PostgresStore) -> None:
        self._store = store
        self._history: CommittedToolHistory | None = None
        self._receipt_to_check: str | None = None
        self._lock = asyncio.Lock()

    @classmethod
    async def recover(
        cls,
        store: PostgresStore,
        *,
        saved_state_id: str,
        target: StateBinding,
        receipt_ids: tuple[str, ...],
    ) -> "DurableToolStateSession":
        history = await recover_tool_history(
            store, saved_state_id=saved_state_id, target=target, receipt_ids=receipt_ids
        )
        session = cls(store)
        session._history = history
        return session

    @property
    def current_state(self) -> IncidentState:
        if self._receipt_to_check is not None:
            raise CommitOutcomeUnknown()
        if self._history is None:
            raise PersistenceError(TOOL_SESSION_UNRESOLVED, "resolve the actual store before use")
        return parse_incident_state(source_document(self._history.current_state))

    @property
    def receipt_to_check(self) -> str | None:
        """Lookup selector for explicit resolution, not evidence that COMMIT succeeded."""
        return self._receipt_to_check

    @property
    def history(self) -> CommittedToolHistory:
        _ = self.current_state  # Reject old state while the command result is unknown.
        assert self._history is not None
        audits = tuple(_copy_audit(audit) for audit in self._history.audit_artifacts)
        return CommittedToolHistory(
            parse_incident_state(source_document(self._history.initial_state)),
            self.current_state,
            tuple(_copy_receipt(receipt) for receipt in self._history.receipts),
            audits,
        )

    async def read_saved_command(self, receipt_id: str) -> SavedToolResult:
        proof = await self._store.read_saved_tool_result(checked_id(receipt_id))
        if proof.receipt not in self.history.receipts:
            raise PersistenceError("TOOL_HISTORY_RECEIPTS", "command is outside the selected history")
        return proof

    async def load_saved_state_at(self, binding: StateBinding) -> IncidentState:
        """Read actual immutable store history without rebinding the runtime session."""
        expected = StateBinding.model_validate(source_document(binding))
        current = self.current_state
        if (expected.run_id, expected.incident_id) != (current.run_id, current.incident_id):
            raise PersistenceError("TOOL_STATE_SCOPE", "history belongs to another attempt")
        saved = await self._store.state_at(expected)
        if bind_incident_state(saved) != expected:
            raise PersistenceError("TOOL_STATE_HISTORY", "store history differs from exact basis")
        return parse_incident_state(source_document(saved))

    async def check_current(self) -> IncidentState:
        """Check the latest state in the database before using the saved view."""
        expected = bind_incident_state(self.current_state)
        current = await self._store.current_state(expected.run_id, expected.incident_id)
        if current is None or bind_incident_state(current) != expected:
            raise PersistenceError("TOOL_STATE_STALE", "actual store head differs from selected basis")
        if bind_incident_state(self.current_state) != expected:
            raise CommitOutcomeUnknown()
        return parse_incident_state(source_document(current))

    async def evidence_records(self) -> tuple[AnyEvidenceRecord, ...]:
        # Keep the evidence order the same when checking a new state or one read back from the database.
        state = load_incident_state_json(incident_state_json_bytes(self.current_state))
        records = []
        for reference in state.evidence_refs:
            accepted = await self._store.evidence(reference.run_id, reference.evidence_id)
            if accepted is None or (
                accepted.delivery.run_id, accepted.record.evidence_id
            ) != (reference.run_id, reference.evidence_id):
                raise PersistenceError("TOOL_EVIDENCE_UNAVAILABLE", "The database did not return the original evidence for this state.")
            records.append(parse_evidence(dump_evidence(accepted.record)))
        if bind_incident_state(state) != bind_incident_state(self.current_state):
            raise CommitOutcomeUnknown()
        return tuple(records)

    async def commit(
        self,
        delta: StateDelta,
        *,
        receipt_id: str,
        artifact: SopEvaluation | DtContextArtifactRef,
        operation: Literal["sop_missing", "sop_applicability", "dt_context"],
        observation_receipt_id: str,
    ) -> StateCommitReceipt:
        if operation not in (SAVE_SOP_MISSING, SAVE_SOP_APPLICABILITY, SAVE_DIGITAL_TWIN_CONTEXT):
            raise ValueError("unsupported source command")
        checked = parse_state_delta(source_document(delta))
        selected = checked_id(receipt_id)
        if operation == SAVE_DIGITAL_TWIN_CONTEXT:
            if not isinstance(artifact, DtContextArtifactRef):
                raise ValueError("The Digital Twin command requires a context reference from the installed reader.")
            candidate: SopEvaluation | DtContextArtifactRef = DtContextArtifactRef.model_validate(
                source_document(artifact)
            )
        else:
            if not isinstance(artifact, SopEvaluation):
                raise ValueError("SOP command requires the original evaluation")
            candidate = parse_sop_evaluation(artifact)
        async with self._lock:
            original_state = self.current_state
            before = bind_incident_state(original_state)
            assert self._history is not None
            if selected in {r.receipt_id for r in self._history.receipts}:
                raise PersistenceError("TOOL_RECEIPT_REUSE", "new tool command needs a new receipt")
            expected_artifact = (
                DtContextArtifactRef.model_validate(source_document(candidate))
                if isinstance(candidate, DtContextArtifactRef) else artifact_identity(candidate)[0]
            )
            expected_delta = parse_state_delta(source_document(checked))
            expected_after = bind_incident_state(apply_state_delta(original_state, expected_delta))
            self._receipt_to_check = selected
            receipt = await self._store.save_source_tool_change(
                StateBinding.model_validate(source_document(before)), checked,
                observation_receipt_id=checked_id(observation_receipt_id),
                receipt_id=selected, operation=operation,
            )
            receipt = _copy_receipt(receipt)
            raw_resolved = await self._store.receipt(selected)
            resolved = _copy_receipt(raw_resolved) if raw_resolved is not None else None
            raw_audit = await self._store.accepted_artifact(selected)
            audit = _copy_audit(raw_audit) if raw_audit is not None else None
            after = parse_incident_state(source_document(await self._store.state_at(
                StateBinding.model_validate(source_document(receipt.after))
            )))
            if (
                receipt.receipt_id != selected
                or receipt.before != before
                or receipt.delta != expected_delta
                or resolved != receipt
                or audit is None
                or audit.receipt != receipt
                or bind_incident_state(after) != receipt.after
                or expected_after != receipt.after
                or (
                    artifact_identity(audit.artifact)[1] != expected_artifact
                    if isinstance(expected_artifact, DtContextArtifactRef)
                    else artifact_identity(audit.artifact)[0] != expected_artifact
                )
            ):
                raise CommitOutcomeUnknown()
            self._history = CommittedToolHistory(
                self._history.initial_state,
                after,
                (*self._history.receipts, receipt),
                (*self._history.audit_artifacts, audit),
            )
            self._receipt_to_check = None
            return _copy_receipt(receipt)


async def commit_observed_tool_delta(
    session: DurableToolStateSession, trace: TraceSession, delta: StateDelta, *,
    receipt_id: str, artifact: SopEvaluation | DtContextArtifactRef,
    operation: Literal["sop_missing", "sop_applicability", "dt_context"],
    observation_receipt_id: str,
) -> StateCommitReceipt:
    """Save the command and its result separately from the tool read."""
    before = bind_incident_state(session.current_state)
    checked = parse_state_delta(source_document(delta))
    handle = trace.begin(
        actor=ComponentActor(kind="component", component_id="common-source-tools"),
        basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=before),
        operation=StateOperation(kind="state_transition", operation="commit_delta", delta=DeltaRef(
            schema_id=STATE_DELTA_KIND, delta_id=checked.delta_id,
            change_rule=checked.change_rule,
        )),
    )
    try:
        receipt = await session.commit(checked, receipt_id=receipt_id, artifact=artifact,
                                       operation=operation, observation_receipt_id=observation_receipt_id)
    except (Exception, asyncio.CancelledError) as error:
        cancelled = isinstance(error, asyncio.CancelledError)
        issues: tuple[ActionIssue, ...] = (ActionIssue(
            code=ACTION_CANCELLED_CODE if cancelled else OPERATION_ERROR, location=(), exception_kind=None,
        ),)
        if session.receipt_to_check is not None:
            issues += (ActionIssue(code=COMMIT_OUTCOME_UNKNOWN, location=(), exception_kind=None),)
        try:
            trace.finish(
                handle, status=TRACE_ACTION_CANCELLED if cancelled else TRACE_ACTION_ERROR,
                result=UnavailableResult(
                    kind="state_transition", observation="unavailable",
                    reason=TRACE_CANCELLED_REASON if cancelled else TRACE_ERROR_REASON,
                ), issues=issues,
            )
        # Report the command error if writing the trace also fails.
        except (Exception, asyncio.CancelledError):  # noqa: BLE001
            error.add_note("source command failure recording failed")
        raise
    trace.finish(
        handle, status=TRACE_ACTION_SUCCEEDED, result=StateResult(
            kind="state_transition", observation="available", after=receipt.after,
            commitment=ReceiptClaim(status="receipt", receipt_id=receipt.receipt_id),
        ),
    )
    return receipt
