"""Build a state change from checked Digital Twin context."""

from dataclasses import dataclass

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.map_check_codes import DT_RESULT_MISMATCH
from incident_platform.digital_twin.context import DtContextValidationError, hash_dt_context
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.delta import SetDigitalTwinContext, StateDelta, revalidate_state_delta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta


@dataclass(frozen=True)
class DtContextTransition:
    """The application must save this approved link."""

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
    """Add the checked Digital Twin context to the incident state."""
    checked = revalidate_state_delta(delta)
    context = context_service.check_saved_context(reference)
    verify_state_binding(context.query.state, state)
    if len(checked.changes) != 1 or not isinstance(checked.changes[0], SetDigitalTwinContext):
        raise DtContextValidationError((ContractViolation(
            DT_RESULT_MISMATCH, ("delta", "changes"),
            "context integration requires one explicit context change",
        ),))
    selected = checked.changes[0].digital_twin_context
    map_ref = context.query.map_ref
    if (
        selected.map_id != map_ref.map_id
        or selected.map_revision != map_ref.map_revision
        or set(selected.entity_ids) != {item.entity_id for item in context.entities}
        or set(selected.relation_ids) != {item.relation_id for item in context.relations}
        or selected.resolution_status != context.resolution_status
    ):
        raise DtContextValidationError((ContractViolation(
            DT_RESULT_MISMATCH, ("delta", "changes", 0, "digital_twin_context"),
            "context change differs from the independently verified artifact",
        ),))
    accepted = apply_state_delta(state, checked)
    saved_reference = DtContextArtifactRef(
        schema_id="dt_context", context_id=context.context_id,
        artifact_hash=hash_dt_context(context),
    )
    return DtContextTransition(accepted, checked, context, saved_reference)
