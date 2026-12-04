"""Read Digital Twin contexts from the original observations."""

from dataclasses import replace

from sqlalchemy import select
from sqlalchemy.engine import Connection

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.digital_twin.context_model import DT_CONTEXT_SCHEMA_ID
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.persistence.associations import (
    DtVerificationDependencies,
    artifact_identity,
    dt_context_service,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observation_records import observation_from_row
from incident_platform.persistence.records import source_document
from incident_platform.persistence.schema import source_observations
from incident_platform.persistence.state_rows import incident_scope
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState


class SavedObservationContexts:
    def __init__(self, connection: Connection, basis: StateBinding) -> None:
        self.connection, self.basis = connection, basis

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        expected = DtContextArtifactRef.model_validate(source_document(reference))
        row = (
            self.connection.execute(
                select(source_observations).where(
                    incident_scope(source_observations, self.basis.run_id, self.basis.incident_id),
                    source_observations.c.schema_id == DT_CONTEXT_SCHEMA_ID,
                    source_observations.c.native_id == expected.context_id,
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        receipt = observation_from_row(row)
        if receipt.basis != self.basis or receipt.reference != expected:
            raise PersistenceError(
                "OBSERVATION_IDENTITY_MISMATCH", "The context differs from the original source read record."
            )
        return artifact_identity(receipt.artifact)[0]


def observed_context_service(
    connection: Connection,
    state: IncidentState,
    dependencies: DtVerificationDependencies,
) -> ContextService:
    return dt_context_service(
        connection,
        state,
        replace(
            dependencies,
            context_reader=SavedObservationContexts(connection, bind_incident_state(state)),
        ),
        require_current_access=True,
    )
