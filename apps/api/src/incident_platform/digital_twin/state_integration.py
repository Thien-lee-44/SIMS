"""Verified retained DT context through unchanged explicit StateDelta v1."""

from dataclasses import dataclass

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.errors import ContractViolation
from incident_platform.digital_twin.context import DtContextValidationError, hash_dt_context
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.delta import SetDigitalTwinContext, StateDelta, revalidate_state_delta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta


@dataclass(frozen=True)
class DtContextTransition:
    """Pure accepted result; retaining this association is an application obligation."""

    state: IncidentState
    delta: StateDelta
    context: DtContext
    context_ref: DtContextArtifactRef


def apply_dt_context_delta(
    state: IncidentState,
    delta: StateDelta,
    reference: object,
    *,
    context_service: ContextService,
) -> DtContextTransition:
    """Record exactly the independently verified context, without granting authority."""
    checked = revalidate_state_delta(delta)
    context = context_service.verify_retained(reference)
    verify_state_binding(context.query.state, state)
    if len(checked.changes) != 1 or not isinstance(checked.changes[0], SetDigitalTwinContext):
        raise DtContextValidationError((ContractViolation(
            "DT_RESULT_MISMATCH", ("delta", "changes"),
            "context integration requires one explicit context change",
        ),))
    selected = checked.changes[0].digital_twin_context
    snapshot = context.query.snapshot
    if (
        selected.dt_snapshot_id != snapshot.dt_snapshot_id
        or selected.dt_snapshot_version != snapshot.dt_snapshot_version
        or set(selected.entity_ids) != {item.entity_id for item in context.entities}
        or set(selected.relation_ids) != {item.relation_id for item in context.relations}
        or selected.resolution_status != context.resolution_status
    ):
        raise DtContextValidationError((ContractViolation(
            "DT_RESULT_MISMATCH", ("delta", "changes", 0, "digital_twin_context"),
            "context change differs from the independently verified artifact",
        ),))
    accepted = apply_state_delta(state, checked)
    retained_ref = DtContextArtifactRef(
        schema_id="dt_context", schema_version="1.0.0", context_id=context.context_id,
        artifact_hash=hash_dt_context(context),
    )
    return DtContextTransition(accepted, checked, context, retained_ref)
