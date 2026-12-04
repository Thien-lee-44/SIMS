"""Install the existing evidence intake for a building exercise."""

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Final, Protocol

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.buildings.simulation.observations import now_utc
from incident_platform.evidence.model import AnyEvidenceRecord, EvidenceWithSource
from incident_platform.ingestion.api_router import IngestEvidence
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceIngestionService,
    EvidenceRegistration,
)
from incident_platform.persistence.errors import PracticeReportError
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.scheduler import (
    SUBMISSION_REJECTED,
    SubmissionResult,
)
from incident_platform.state.assembly import create_initial_incident_state
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import STATE_DELTA_KIND, DeltaActor
from incident_platform.state.model import RISK_UNKNOWN, RiskSeverity, RoutingMetadata
from incident_platform.state.saved_state import (
    SAVED_STATE_KIND,
    InitialStateCheckpoint,
    SavedIncidentState,
    SavedStateDeltaRules,
)
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE

PRACTICE_REPORTS: Final = "practice_reports"
PRACTICE_INTAKE: Final = "practice_intake"
_EXERCISE_ID = re.compile(r"practice_[0-9a-f]{32}")
_ACTOR = DeltaActor(kind="service", actor_id=PRACTICE_INTAKE, role=None)


class IncidentContextWriter(Protocol):
    async def save(self, connection: AsyncConnection, accepted: AcceptedEvidence, received: datetime) -> None: ...


class IncidentEvidenceStore:
    def __init__(
        self, store: PostgresStore, context: IncidentContextWriter | None, received_at: datetime,
    ) -> None:
        self._store = store
        self._context = context
        self._received_at = received_at

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        run_id = accepted.delivery.run_id
        first_state = create_initial_incident_state(
            run_id=run_id, incident_id=run_id,
            hypotheses=(), evidence_refs=(), conflicts=(), mandatory_missing_information=(),
            sop_applicability=(), digital_twin_context_refs=(), current_plan=(),
            recommendation_verification=None, risk_severity=RiskSeverity(assessment=RISK_UNKNOWN),
            routing_metadata=RoutingMetadata(rule_set=PRACTICE_INTAKE, retrieval_count=0, replan_count=0),
        )
        start = SavedIncidentState(
            schema_id=SAVED_STATE_KIND, saved_state_id=run_id, saved_at=accepted.record.received_at,
            state_binding=bind_incident_state(first_state),
            delta_contract=SavedStateDeltaRules(
                schema_id=STATE_DELTA_KIND, change_rule=OPEN_INCIDENT_CHANGE_RULE,
            ),
            checkpoint=InitialStateCheckpoint(kind="initial"), state=first_state,
        )
        return await self._store.register_practice_report(
            start, accepted, identity, _ACTOR,
            save_report_context=self._save_context if self._context is not None else None,
        )

    async def _save_context(self, connection: AsyncConnection, accepted: AcceptedEvidence) -> None:
        if self._context is not None:
            await self._context.save(connection, accepted, self._received_at)


class PracticeIntake:
    def __init__(self, store: PostgresStore, context: IncidentContextWriter | None = None) -> None:
        self._store = store
        self._context = context

    async def ingest(self, record: AnyEvidenceRecord, delivery: EvidenceDelivery) -> SubmissionResult:
        received_at = now_utc()
        if (
            not isinstance(record, EvidenceWithSource)
            or not _EXERCISE_ID.fullmatch(delivery.run_id)
            or delivery.scenario_input_id != PRACTICE_REPORTS
            or delivery.event_id != f"deliver_{record.evidence_id}"
            or record.raw_ref != f"simulation:{delivery.scenario_id}/{record.source_id}/{record.evidence_id}"
            or record.parent_evidence_ids
        ):
            return SubmissionResult(SUBMISSION_REJECTED, {"code": "INVALID_PRACTICE_REPORT"})
        ingestion = EvidenceIngestionService(IncidentEvidenceStore(self._store, self._context, received_at))
        try:
            result = await ingestion.ingest(record, delivery)
        except PracticeReportError as error:
            return SubmissionResult(SUBMISSION_REJECTED, error.to_dict())
        if result.status == SUBMISSION_REJECTED:
            return result
        return SubmissionResult(result.status, {"incident_id": delivery.run_id, "sequence": delivery.sequence})


@asynccontextmanager
async def open_practice_intake(database_url: str) -> AsyncIterator[IngestEvidence]:
    store = PostgresStore.from_url(database_url)
    try:
        yield PracticeIntake(store).ingest
    finally:
        await store.close()
