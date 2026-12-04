"""Read the sources needed to check a final decision in its database transaction."""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.output.check_output_references import CommonSources, validate_common_output
from incident_platform.output.final_decision import _material
from incident_platform.output.full_validator import validate_full_output
from incident_platform.output.reference_acceptance import _claim_material
from incident_platform.persistence.associations import state_source_reader
from incident_platform.persistence.decisions.final_decision_records import (
    DecisionCommandRequest,
    OperatorIntent,
    StateReviewIntent,
)
from incident_platform.persistence.errors import DECISION_SOURCE_REJECTED, PersistenceError
from incident_platform.persistence.observation_records import read_observation
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import source_document
from incident_platform.persistence.state_rows import read_state_row, state_from_row
from incident_platform.sop.source_interfaces import SopEvaluationReader, SopSourceReader
from incident_platform.state.model import IncidentState


@dataclass(frozen=True)
class LoadedDecisionSources:
    state: IncidentState
    reader: SopSourceReader
    evaluations: SopEvaluationReader | None
    contexts: ContextService | None

    def material(self, request: DecisionCommandRequest) -> bytes:
        intent = request.intent
        if isinstance(intent, OperatorIntent):
            raise TypeError("operator commands do not manufacture active source views")
        permissions = []
        if self.contexts is not None:
            for ref in intent.context.dt_contexts:
                saved = self.contexts.check_saved_context(ref)
                permissions.append(
                    self.contexts.check_current_access(saved.query).model_dump(mode="json")
                )
        if isinstance(intent, StateReviewIntent):
            result = validate_full_output(
                intent.candidate,
                intent.context,
                saved_state=self.state,
                source_reader=self.reader,
                evaluation_reader=self.evaluations,
                context_service=self.contexts,
            )
            claims = _material(result.claims)
        else:
            common = validate_common_output(
                intent.candidate,
                intent.context,
                saved_state=self.state,
                sources=CommonSources(
                    state_sources=self.reader,
                    state_evaluation_reader=self.evaluations,
                    state_context=self.contexts,
                ),
            )
            if common.output is None:
                raise PersistenceError(
                    DECISION_SOURCE_REJECTED,
                    "The original reply no longer passes the output rules.",
                )
            claims = _claim_material(common.claims)
            return write_stable_json({"claims": claims.decode(), "current_permissions": permissions})
        if result.output is None:
            raise PersistenceError(
                DECISION_SOURCE_REJECTED,
                "The original reply no longer passes the output rules.",
            )
        return write_stable_json({"claims": claims.decode(), "current_permissions": permissions})


async def load_decision_sources(
    store: SourceObservationStore, connection: AsyncConnection, request: DecisionCommandRequest
) -> LoadedDecisionSources:
    intent = request.intent
    if isinstance(intent, OperatorIntent) or intent.context.basis.kind != "state":
        raise ValueError("final sources require original active-State intent")
    if connection.engine is not store.engine or not connection.in_transaction():
        raise ValueError("Final source reads require an active transaction from the installed store.")
    basis = intent.context.basis.state
    state = state_from_row(await read_state_row(connection, basis))
    # Use database evidence and state history even when there is no procedure.
    reader = await state_source_reader(connection, state, (), store._resolver)
    if not intent.source_receipt_ids:
        if intent.context.sop_evaluations or intent.context.dt_contexts:
            raise PersistenceError(
                "DECISION_OBSERVATIONS_REQUIRED",
                "Source references need the records from the original reads.",
            )
        return LoadedDecisionSources(state, reader, None, None)
    view = await store.load_verified_view_on(
        connection, intent.source_receipt_ids, basis, position="current"
    )
    references = []
    for identity in intent.source_receipt_ids:
        receipt = await read_observation(connection, identity)
        if receipt is None:
            raise PersistenceError("DECISION_OBSERVATION_MISSING", "verified receipt disappeared")
        references.append(
            type(receipt.reference).model_validate(source_document(receipt.reference))
        )
    if set(intent.context.sop_evaluations) != {
        r for r in references if isinstance(r, EvaluationRef)
    } or set(intent.context.dt_contexts) != {
        r for r in references if isinstance(r, DtContextArtifactRef)
    }:
        raise PersistenceError(
            "DECISION_OBSERVATION_SCOPE",
            "selected receipts differ from exact acceptance source scope",
        )
    return LoadedDecisionSources(
        state, view.sop_reader or reader, view.evaluation_reader, view.context_service
    )
