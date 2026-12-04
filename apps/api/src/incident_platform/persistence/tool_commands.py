"""Save a checked source read and count it in the same state change.

The store checks the original source read and current permission before saving."""

from dataclasses import dataclass
from typing import Literal, Protocol

from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_state_changes import (
    SAVE_DIGITAL_TWIN_CONTEXT,
    SAVE_SOP_APPLICABILITY,
    SAVE_SOP_MISSING,
)
from incident_platform.digital_twin.context import parse_dt_context
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.persistence.associations import (
    AcceptedAuditArtifact,
    AuditArtifact,
    artifact_identity,
)
from incident_platform.persistence.errors import SOURCE_READ_RECORD_MISMATCH, PersistenceError
from incident_platform.persistence.observation_records import (
    SourceObservationReceipt,
    read_observation,
)
from incident_platform.persistence.records import StateCommitReceipt, checked_id, source_document
from incident_platform.persistence.transaction import read_transaction
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.source_interfaces import SopSourceReader
from incident_platform.sop.tool_changes import sop_changes
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import (
    INCREMENT_ROUTING_COUNTER,
    RETRIEVAL_COUNTER,
    IncrementRoutingCounter,
    SetDigitalTwinContext,
    StateChange,
    StateDelta,
    parse_state_delta,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta

SourceToolOperation = Literal["sop_missing", "sop_applicability", "dt_context"]


def tool_change_cause(receipt_id: str, operation: SourceToolOperation) -> str:
    """Command identity only; the real ledger is independently resolved."""
    return f"Read source with {operation}: {checked_id(receipt_id)}"


def source_changes(state: IncidentState, artifact: AuditArtifact,
                   operation: SourceToolOperation) -> tuple[StateChange, ...]:
    """Save the checked source and the result, including cases with no change."""
    if isinstance(artifact, SopEvaluation):
        if operation not in (SAVE_SOP_MISSING, SAVE_SOP_APPLICABILITY):
            raise ValueError("SOP production requires a SOP operation")
        return sop_changes(state, artifact, missing=operation == SAVE_SOP_MISSING)
    if operation != SAVE_DIGITAL_TWIN_CONTEXT:
        raise ValueError("Use a Digital Twin operation to save a Digital Twin result.")
    proposed = SetDigitalTwinContext.model_validate({
        "op": "set_digital_twin_context", "digital_twin_context": {
            "map_id": artifact.query.map_ref.map_id,
            "map_revision": artifact.query.map_ref.map_revision,
            "entity_ids": [e.entity_id for e in artifact.entities],
            "relation_ids": [r.relation_id for r in artifact.relations],
            "resolution_status": artifact.resolution_status,
        },
    })
    value = proposed.digital_twin_context
    unchanged = any(
        (old.map_id, old.map_revision, old.resolution_status)
        == (value.map_id, value.map_revision, value.resolution_status)
        and set(old.entity_ids) == set(value.entity_ids)
        and set(old.relation_ids) == set(value.relation_ids)
        for old in state.digital_twin_context_refs
    )
    return () if unchanged else (proposed,)


def apply_tool_state_change(
    state: IncidentState, delta: StateDelta, artifact: AuditArtifact,
    operation: SourceToolOperation, *, reader: SopSourceReader | None,
    context_service: ContextService | None,
) -> IncidentState:
    """Independently recompute, then apply the whole exact source/count transition."""
    # Keep expectations independently before any installed callback can run.
    state = parse_incident_state(source_document(state))
    delta = parse_state_delta(source_document(delta))
    artifact = (parse_sop_evaluation(source_document(artifact)) if isinstance(artifact, SopEvaluation)
                else parse_dt_context(source_document(artifact)))
    if artifact_identity(artifact)[2] != bind_incident_state(state):
        raise ValueError("The source read was recorded for a different incident state.")
    if isinstance(artifact, SopEvaluation):
        if reader is None:
            raise ValueError("installed SOP sources required")
        if context_service is not None:
            for reference in artifact.input.dt_contexts:
                context_service.check_current_context(reference)
        recompute_sop_evaluation(parse_sop_evaluation(source_document(artifact)),
                                saved_state=parse_incident_state(source_document(state)), source_reader=reader,
                                context_service=context_service)
        # SOP source callbacks can revoke/narrow access after the first check.
        if context_service is not None:
            for reference in artifact.input.dt_contexts:
                context_service.check_current_context(reference)
    else:
        if context_service is None:
            raise ValueError("Set up the Digital Twin reader and access check.")
        actual = context_service.check_current_context(artifact_identity(artifact)[1])
        if artifact_identity(actual)[0] != artifact_identity(artifact)[0]:
            raise ValueError("The Digital Twin result differs from the checked context.")
    expected = (*source_changes(state, artifact, operation),
                IncrementRoutingCounter(op=INCREMENT_ROUTING_COUNTER, counter=RETRIEVAL_COUNTER))
    if write_stable_json([c.model_dump(mode="json") for c in delta.changes]) != write_stable_json(
        [c.model_dump(mode="json") for c in expected]
    ):
        raise ValueError("The tool command needs the exact source changes and one retrieval.")
    return apply_state_delta(state, delta)


async def read_saved_tool_call(
    connection: AsyncConnection, receipt_id: str,
) -> SourceObservationReceipt:
    receipt = await read_observation(connection, receipt_id)
    if receipt is None:
        raise PersistenceError(SOURCE_READ_RECORD_MISMATCH, "actual production receipt required")
    return receipt


@dataclass(frozen=True)
class SavedToolResult:
    """Check the original command. Check current source access separately."""

    receipt: StateCommitReceipt
    production: SourceObservationReceipt
    operation: SourceToolOperation


class SavedToolReadStore(Protocol):
    @property
    def engine(self) -> AsyncEngine: ...

    async def receipt(self, receipt_id: str, /) -> StateCommitReceipt | None: ...

    async def accepted_artifact(self, receipt_id: str, /) -> AcceptedAuditArtifact | None: ...

    async def read_tool_audit_id(self, artifact: AuditArtifact, /) -> str: ...

    async def state_at(self, binding: StateBinding, /) -> IncidentState: ...


async def read_saved_tool_result(store: SavedToolReadStore, receipt_id: str) -> SavedToolResult:
    """Resolve a committed operation without invoking a tool or incrementing again.

    The actual immutable State receipt, accepted audit and producer ledger must
    all agree. Generic artifact retention, actor/cause text and a matching hash
    cannot supply a missing link between these records. A new request still needs the
    independent current source/permission view at its original State basis.
    """
    from incident_platform.persistence.records import checked_id
    selected = checked_id(receipt_id)
    receipt = await store.receipt(selected)
    audit = await store.accepted_artifact(selected)
    if receipt is None or audit is None or audit.receipt != receipt:
        raise PersistenceError("TOOL_COMMIT_RECORD_MISMATCH", "actual State receipt and source audit required")
    source_receipt_id = await store.read_tool_audit_id(audit.artifact)
    async with read_transaction(store.engine) as connection:
        production = await read_saved_tool_call(connection, source_receipt_id)
    before = await store.state_at(receipt.before)
    after = await store.state_at(receipt.after)
    return _check_saved_tool_result(receipt, audit.artifact, production, before, after)


def _check_saved_tool_result(
    receipt: StateCommitReceipt, audit: AuditArtifact,
    production: SourceObservationReceipt, before: IncidentState, after: IncidentState,
) -> SavedToolResult:
    """Pure consistency check; only the installed store reads the original records."""
    if (production.basis != receipt.before
        or bind_incident_state(before) != receipt.before
        or artifact_identity(production.artifact)[0] != artifact_identity(audit)[0]):
        raise PersistenceError("TOOL_COMMIT_RECORD_MISMATCH", "production differs from accepted audit")
    source_receipt_id = production.receipt_id
    operations: tuple[SourceToolOperation, ...] = ((SAVE_SOP_MISSING, SAVE_SOP_APPLICABILITY)
        if isinstance(production.artifact, SopEvaluation) else (SAVE_DIGITAL_TWIN_CONTEXT,))
    matched = tuple(op for op in operations if receipt.delta.cause == tool_change_cause(source_receipt_id, op))
    if len(matched) != 1:
        raise PersistenceError("TOOL_COMMIT_RECORD_MISMATCH", "The selected command differs from the saved command.")
    operation = matched[0]
    changes = (*source_changes(before, production.artifact, operation),
               IncrementRoutingCounter(op=INCREMENT_ROUTING_COUNTER, counter=RETRIEVAL_COUNTER))
    if write_stable_json([c.model_dump(mode="json") for c in changes]) != write_stable_json(
        [c.model_dump(mode="json") for c in receipt.delta.changes]
    ):
        raise PersistenceError("TOOL_COMMIT_RECORD_MISMATCH", "committed source/count changes mismatch")
    expected_after = bind_incident_state(apply_state_delta(before, receipt.delta))
    if expected_after != receipt.after or bind_incident_state(after) != expected_after:
        raise PersistenceError("TOOL_COMMIT_RECORD_MISMATCH", "committed State transition mismatch")
    return SavedToolResult(receipt, production, operation)
