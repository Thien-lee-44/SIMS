"""Save the building readings visible when SIMS reads the database for a report."""

from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.reports.reading_map import ReadingMap, ReadingPath
from incident_platform.buildings.simulation.collect_readings import ReportDeliveryNotReady
from incident_platform.buildings.simulation.observations import BuildingRun, PointReading, now_utc
from incident_platform.buildings.simulation.telemetry import Second, measurement_payload
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.persistence.building_observations import (
    BuildingObservationStore,
    BuildingSourceEnd,
)

HISTORY_STEPS = 12
MAX_MISSED_COLLECTIONS = 3


class SourceState(StrEnum):
    CURRENT = "current"
    OLD = "old"
    UNKNOWN = "unknown"


def reading_source_state(
    checked_at: datetime, last_received: datetime | None, end: BuildingSourceEnd | None,
    collect_every_seconds: int,
) -> SourceState:
    if last_received is None:
        return SourceState.UNKNOWN
    if end is not None or checked_at - last_received > timedelta(seconds=MAX_MISSED_COLLECTIONS * collect_every_seconds):
        return SourceState.OLD
    return SourceState.CURRENT


class ReviewSourceStatus(DesignRecord):
    checked_at: UtcTimestamp
    state: SourceState
    end: BuildingSourceEnd | None


class TimedReading(DesignRecord):
    simulation_second: Second
    simulated_observed_at: UtcTimestamp
    received_at: UtcTimestamp
    reading: PointReading


class IndicatorObservation(DesignRecord):
    room_id: str
    source_id: str
    signal: Literal["smoke_reported"]
    value: bool
    observed_at: UtcTimestamp
    illustration: Literal[True]


class ReportBuildingContext(DesignRecord):
    run: BuildingRun
    report_received_at: UtcTimestamp
    intake_received_at: UtcTimestamp
    read_at: UtcTimestamp
    through_simulation_second: Second | None
    source_state: SourceState
    source_end: BuildingSourceEnd | None
    paths: tuple[ReadingPath, ...]
    equipment_outside_rooms: tuple[str, ...]
    latest: tuple[TimedReading, ...]
    history: tuple[TimedReading, ...]
    indicators: tuple[IndicatorObservation, ...] = ()
    observation_basis: Literal["recorded", "published_controller"] = "recorded"


def require_report_reading(
    record: EvidenceWithSource, latest: tuple[TimedReading, ...], cutoff: datetime,
) -> None:
    """Wait for this report's physical sample to be visible at the database cutoff."""
    if datetime.fromisoformat(record.received_at) > cutoff:
        raise ReportDeliveryNotReady("The database clock has not reached the report receipt time.")
    if record.modality != "sensor":
        return
    matches = [
        item for item in latest
        if item.reading.entity_id in record.entity_refs
        and datetime.fromisoformat(item.received_at) == datetime.fromisoformat(record.observed_at)
        and item.reading.unit is not None
        and measurement_payload(item.reading.kind.value, item.reading.value, item.reading.unit) == record.payload
    ]
    if len(matches) != 1:
        raise ReportDeliveryNotReady("The report's physical reading is not visible at the database cutoff.")


class IncidentBuildingContext:
    def __init__(self, run: BuildingRun, reading_map: ReadingMap, *,
                 observation_basis: Literal["recorded", "published_controller"] = "recorded") -> None:
        self._run = run
        self._map = reading_map
        self._observation_basis = observation_basis

    async def save(self, connection: AsyncConnection, accepted: AcceptedEvidence, received: datetime) -> None:
        scope = self._map.for_analysis_report(accepted.record.entity_refs)
        paths = scope.paths
        links = {(path.point, path.entity_id) for path in paths}
        cutoff, batches, end = (await BuildingObservationStore.recent(
            connection, self._run.run_id, limit=HISTORY_STEPS,
        )) if paths else (now_utc(), (), None)
        through = batches[0].simulation_second if batches else None
        since = through - (HISTORY_STEPS - 1) * self._run.step_seconds if through is not None else 0
        history = tuple(
            TimedReading(
                simulated_observed_at=self._run.observed_at(batch.simulation_second).isoformat(),
                received_at=batch.received_at, simulation_second=batch.simulation_second, reading=reading,
            )
            for batch in reversed(batches) if batch.simulation_second >= since
            for reading in batch.readings if (reading.point, reading.entity_id) in links
        )
        latest = {item.reading.point: item for item in history}
        if isinstance(accepted.record, EvidenceWithSource):
            require_report_reading(accepted.record, tuple(latest.values()), cutoff)
        last_received = max((datetime.fromisoformat(item.received_at) for item in latest.values()), default=None)
        source_state = reading_source_state(cutoff, last_received, end, self._run.collect_every_seconds)
        context = ReportBuildingContext(
            run=self._run,
            report_received_at=accepted.record.received_at,
            intake_received_at=received.isoformat(),
            read_at=cutoff.isoformat(),
            through_simulation_second=through,
            source_state=source_state, source_end=end, paths=paths,
            equipment_outside_rooms=scope.equipment_outside_rooms,
            latest=tuple(latest.values()), history=history, observation_basis=self._observation_basis,
        )
        await BuildingObservationStore.save_context(
            connection, accepted.delivery.run_id, accepted.record.evidence_id,
            self._run.run_id, context.model_dump(mode="json"),
        )
