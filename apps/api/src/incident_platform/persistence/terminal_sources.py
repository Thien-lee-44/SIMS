"""Transaction-scoped terminal source composition from real canonical/ledger owners."""

from dataclasses import dataclass

import rfc8785
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.output.common_acceptance import _claim_material
from incident_platform.output.common_validator import CommonSources, validate_common_output
from incident_platform.output.full_validator import validate_full_output
from incident_platform.output.terminal import _material
from incident_platform.persistence.associations import state_source_reader
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.records import source_document
from incident_platform.persistence.store import _state, _version
from incident_platform.persistence.terminal_records import (
    OperatorIntent,
    Output2Intent,
    TerminalCommandRequest,
)
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader
from incident_platform.state.model import IncidentState


@dataclass(frozen=True)
class LoadedTerminalSources:
    state: IncidentState
    reader: SopSourceReader
    evaluations: EvaluationOwner | None
    contexts: ContextService | None

    def material(self, request: TerminalCommandRequest) -> bytes:
        intent = request.intent
        if isinstance(intent, OperatorIntent):
            raise TypeError("operator commands do not manufacture active source views")
        permissions = []
        if self.contexts is not None:
            for ref in intent.context.dt_contexts:
                retained = self.contexts.verify_retained(ref)
                permissions.append(
                    self.contexts.check_current_access(retained.query).model_dump(mode="json")
                )
        if isinstance(intent, Output2Intent):
            result = validate_full_output(
                intent.candidate,
                intent.context,
                retained_state=self.state,
                source_reader=self.reader,
                evaluation_owner=self.evaluations,
                context_service=self.contexts,
            )
            claims = _material(result.claims)
        else:
            common = validate_common_output(
                intent.candidate,
                intent.context,
                retained_state=self.state,
                sources=CommonSources(
                    state_sources=self.reader,
                    state_evaluation_owner=self.evaluations,
                    state_context=self.contexts,
                ),
            )
            if common.output is None:
                raise PersistenceError(
                    "TERMINAL_SOURCE_REJECTED",
                    "original candidate is no longer deterministically valid",
                )
            claims = _claim_material(common.claims)
            return rfc8785.dumps({"claims": claims.decode(), "current_permissions": permissions})
        if result.output is None:
            raise PersistenceError(
                "TERMINAL_SOURCE_REJECTED",
                "original candidate is no longer deterministically valid",
            )
        return rfc8785.dumps({"claims": claims.decode(), "current_permissions": permissions})


async def load_terminal_sources(
    store: SourceObservationStore, connection: AsyncConnection, request: TerminalCommandRequest
) -> LoadedTerminalSources:
    intent = request.intent
    if isinstance(intent, OperatorIntent) or intent.context.basis.kind != "state":
        raise ValueError("terminal sources require original active-State intent")
    if connection.engine is not store.engine or not connection.in_transaction():
        raise ValueError("terminal source reads require the installed owner's transaction")
    basis = intent.context.basis.state
    state = _state(await _version(connection, basis))
    # Canonical Evidence/history are real DB-owned values even when no SOP exists.
    reader = await state_source_reader(connection, state, (), store._resolver)
    if not intent.source_receipt_ids:
        if intent.context.sop_evaluations or intent.context.dt_contexts:
            raise PersistenceError(
                "TERMINAL_OBSERVATIONS_REQUIRED",
                "source references require their owned production receipts",
            )
        return LoadedTerminalSources(state, reader, None, None)
    view = await store.load_verified_view_on(
        connection, intent.source_receipt_ids, basis, position="current"
    )
    references = []
    for identity in intent.source_receipt_ids:
        receipt = await _known(connection, identity)
        if receipt is None:
            raise PersistenceError("TERMINAL_OBSERVATION_MISSING", "verified receipt disappeared")
        references.append(
            type(receipt.reference).model_validate(source_document(receipt.reference))
        )
    if set(intent.context.sop_evaluations) != {
        r for r in references if isinstance(r, EvaluationRef)
    } or set(intent.context.dt_contexts) != {
        r for r in references if isinstance(r, DtContextArtifactRef)
    }:
        raise PersistenceError(
            "TERMINAL_OBSERVATION_SCOPE",
            "selected receipts differ from exact acceptance source scope",
        )
    return LoadedTerminalSources(
        state, view.sop_reader or reader, view.evaluation_owner, view.context_service
    )
