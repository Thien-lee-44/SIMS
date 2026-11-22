"""Owned source production plus one actual retrieval in a single State command.

The production ledger and current source/permission owners authorize the source
observation. Neither this command nor its audit makes State-n facts fresh at n+1.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import rfc8785
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.digital_twin.context import parse_dt_context
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.persistence.associations import AuditArtifact, artifact_identity
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.records import StateCommitReceipt, source_document
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.source_context import SopSourceReader
from incident_platform.sop.tool_changes import sop_changes
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import (
    IncrementRoutingCounter,
    SetDigitalTwinContext,
    StateChange,
    StateDelta,
    parse_state_delta,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta

if TYPE_CHECKING:
    from incident_platform.persistence.store import PostgresStore

SourceToolOperation = Literal["sop_missing", "sop_applicability", "dt_context"]


def owned_tool_cause(receipt_id: str, operation: SourceToolOperation) -> str:
    """Command identity only; the real ledger is independently resolved."""
    from incident_platform.persistence.records import checked_id

    return f"Owned source tool {operation}: {checked_id(receipt_id)}"


def source_changes(state: IncidentState, artifact: AuditArtifact,
                   operation: SourceToolOperation) -> tuple[StateChange, ...]:
    """Exact selected source projection, including a genuine successful no-op."""
    if isinstance(artifact, SopEvaluation):
        if operation not in ("sop_missing", "sop_applicability"):
            raise ValueError("SOP production requires a SOP operation")
        return sop_changes(state, artifact, missing=operation == "sop_missing")
    if operation != "dt_context":
        raise ValueError("DT production requires a DT operation")
    proposed = SetDigitalTwinContext.model_validate({
        "op": "set_digital_twin_context", "digital_twin_context": {
            "dt_snapshot_id": artifact.query.snapshot.dt_snapshot_id,
            "dt_snapshot_version": artifact.query.snapshot.dt_snapshot_version,
            "entity_ids": [e.entity_id for e in artifact.entities],
            "relation_ids": [r.relation_id for r in artifact.relations],
            "resolution_status": artifact.resolution_status,
        },
    })
    value = proposed.digital_twin_context
    unchanged = any(
        (old.dt_snapshot_id, old.dt_snapshot_version, old.resolution_status)
        == (value.dt_snapshot_id, value.dt_snapshot_version, value.resolution_status)
        and set(old.entity_ids) == set(value.entity_ids)
        and set(old.relation_ids) == set(value.relation_ids)
        for old in state.digital_twin_context_refs
    )
    return () if unchanged else (proposed,)


def apply_owned_tool_delta(
    state: IncidentState, delta: StateDelta, artifact: AuditArtifact,
    operation: SourceToolOperation, *, reader: SopSourceReader | None,
    context_service: ContextService | None,
) -> IncidentState:
    """Independently recompute, then apply the whole exact source/count transition."""
    # Retain expectations independently before any installed callback can run.
    state = parse_incident_state(source_document(state))
    delta = parse_state_delta(source_document(delta))
    artifact = (parse_sop_evaluation(source_document(artifact)) if isinstance(artifact, SopEvaluation)
                else parse_dt_context(source_document(artifact)))
    if artifact_identity(artifact)[2] != bind_incident_state(state):
        raise ValueError("owned source observation belongs to another State")
    if isinstance(artifact, SopEvaluation):
        if reader is None:
            raise ValueError("installed SOP sources required")
        if context_service is not None:
            for reference in artifact.input.dt_contexts:
                context_service.verify_retained_current(reference)
        recompute_sop_evaluation(parse_sop_evaluation(source_document(artifact)),
                                retained_state=parse_incident_state(source_document(state)), source_reader=reader,
                                context_service=context_service)
        # SOP source callbacks can revoke/narrow access after the first check.
        if context_service is not None:
            for reference in artifact.input.dt_contexts:
                context_service.verify_retained_current(reference)
    else:
        if context_service is None:
            raise ValueError("installed DT source and permission owner required")
        actual = context_service.verify_retained_current(artifact_identity(artifact)[1])
        if artifact_identity(actual)[0] != artifact_identity(artifact)[0]:
            raise ValueError("owned DT production differs from independently verified context")
    expected = (*source_changes(state, artifact, operation),
                IncrementRoutingCounter(op="increment_routing_counter", counter="retrieval"))
    if rfc8785.dumps([c.model_dump(mode="json") for c in delta.changes]) != rfc8785.dumps(
        [c.model_dump(mode="json") for c in expected]
    ):
        raise ValueError("owned tool command requires exact source changes and one retrieval")
    return apply_state_delta(state, delta)


async def resolve_owned_production(
    connection: AsyncConnection, receipt_id: str,
) -> SourceObservationReceipt:
    # Local import avoids the existing store/source-producer composition cycle.
    from incident_platform.persistence.observations import _known

    receipt = await _known(connection, receipt_id)
    if receipt is None:
        raise PersistenceError("OBSERVATION_NOT_OWNED", "actual production receipt required")
    return receipt


@dataclass(frozen=True)
class OwnedToolCommit:
    """Historical command proof only; not a current permission/freshness capability."""

    receipt: StateCommitReceipt
    production: SourceObservationReceipt
    operation: SourceToolOperation


async def resolve_owned_tool_commit(store: "PostgresStore", receipt_id: str) -> OwnedToolCommit:
    """Resolve a committed operation without invoking a tool or incrementing again.

    The actual immutable State receipt, accepted audit and producer ledger must
    all agree. Generic artifact retention, actor/cause text and a matching hash
    cannot supply a missing ownership association. Fresh use still requires the
    independent current source/permission view at its original State basis.
    """
    from incident_platform.persistence.records import checked_id
    from incident_platform.persistence.transaction import read_transaction

    selected = checked_id(receipt_id)
    receipt = await store.receipt(selected)
    audit = await store.accepted_artifact(selected)
    if receipt is None or audit is None or audit.receipt != receipt:
        raise PersistenceError("TOOL_COMMIT_NOT_OWNED", "actual State receipt and source audit required")
    owned_id = await store.owned_production_for(audit.artifact)
    async with read_transaction(store.engine) as connection:
        production = await resolve_owned_production(connection, owned_id)
    before = await store.state_at(receipt.before)
    after = await store.state_at(receipt.after)
    return _check_owned_commit(receipt, audit.artifact, production, before, after)


def _check_owned_commit(
    receipt: StateCommitReceipt, audit: AuditArtifact,
    production: SourceObservationReceipt, before: IncidentState, after: IncidentState,
) -> OwnedToolCommit:
    """Pure consistency check; only the installed store resolves owning records."""
    if (production.basis != receipt.before
        or bind_incident_state(before) != receipt.before
        or artifact_identity(production.artifact)[0] != artifact_identity(audit)[0]):
        raise PersistenceError("TOOL_COMMIT_NOT_OWNED", "production differs from accepted audit")
    owned_id = production.receipt_id
    operations: tuple[SourceToolOperation, ...] = (("sop_missing", "sop_applicability")
        if isinstance(production.artifact, SopEvaluation) else ("dt_context",))
    matched = tuple(op for op in operations if receipt.delta.cause == owned_tool_cause(owned_id, op))
    if len(matched) != 1:
        raise PersistenceError("TOOL_COMMIT_NOT_OWNED", "command selection differs from actual ownership")
    operation = matched[0]
    changes = (*source_changes(before, production.artifact, operation),
               IncrementRoutingCounter(op="increment_routing_counter", counter="retrieval"))
    if rfc8785.dumps([c.model_dump(mode="json") for c in changes]) != rfc8785.dumps(
        [c.model_dump(mode="json") for c in receipt.delta.changes]
    ):
        raise PersistenceError("TOOL_COMMIT_NOT_OWNED", "committed source/count changes mismatch")
    expected_after = bind_incident_state(apply_state_delta(before, receipt.delta))
    if expected_after != receipt.after or bind_incident_state(after) != expected_after:
        raise PersistenceError("TOOL_COMMIT_NOT_OWNED", "committed State transition mismatch")
    return OwnedToolCommit(receipt, production, operation)
