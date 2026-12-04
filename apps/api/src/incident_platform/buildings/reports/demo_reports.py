"""Save scheduled and operator reports for the same exercise."""

from asyncio import Lock
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Final, Literal
from uuid import UUID, uuid5

from pydantic import JsonValue, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from incident_platform.buildings.analysis.source_readings import SourceAssessmentResult
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.reports.incident_context import ReportBuildingContext
from incident_platform.buildings.reports.practice_intake import PRACTICE_REPORTS
from incident_platform.buildings.simulation.collect_readings import (
    ReportDeliveryFailed,
    ReportDeliveryNotReady,
    temporary_storage_error,
)
from incident_platform.buildings.simulation.demo_catalog import AuthoredReport, DemoScenario
from incident_platform.buildings.simulation.observations import (
    ObservationBatch,
    PointReading,
    ReadingKind,
    now_utc,
)
from incident_platform.buildings.simulation.telemetry import (
    Second,
    TelemetryReading,
    measurement_payload,
)
from incident_platform.contracts.fields import Modality, StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.model import EvidenceKind, EvidenceWithSource
from incident_platform.ingestion.api_router import IngestEvidence
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.persistence.building_analysis_queue import BuildingAnalysisQueue
from incident_platform.persistence.errors import PersistenceError
from incident_platform.scenario.scheduler import SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE

_REPORT_CASE: Final = "building_exercise"
_SENSOR: Final = "sensor"
_FIELD_REPORT: Final = "field_report"
_OPERATOR_REPORT: Final = "operator_report"
OPERATOR_REPORT_MAX_LENGTH: Final = 2000
READ_OPERATOR_REPORT: Final = "read_operator_report"


def building_incident_id(run_id: str, number: int = 1) -> str:
    if number < 1:
        raise ValueError("An incident number must be positive.")
    if number == 1:
        return run_id.replace("building_", "practice_", 1)
    # The native run owns the namespace; retries retain the same incident identity.
    namespace = UUID(hex=run_id.removeprefix("building_"))
    return f"practice_{uuid5(namespace, f'incident:{number}').hex}"


def supporting_measurement_records(
    batch: ObservationBatch, *, allowed_points: frozenset[tuple[str, str]],
    reported_points: frozenset[tuple[str, str]],
) -> tuple[EvidenceWithSource, ...]:
    """Keep committed comparison samples citable without creating extra alerts."""
    received_at = now_utc().isoformat()
    records = []
    for order, reading in enumerate(batch.readings, start=1):
        point = (reading.point, reading.entity_id)
        if (reading.kind not in (ReadingKind.TEMPERATURE, ReadingKind.AIRFLOW)
                or point not in allowed_points or point in reported_points):
            continue
        if reading.unit is None:
            raise ValueError("A supporting physical measurement needs its recorded unit.")
        records.append(EvidenceWithSource.model_validate({
            "schema_id": EvidenceKind.WITH_SOURCE,
            "evidence_id": f"building_sample_{batch.simulation_second}_{order}",
            "source_id": reading.entity_id, "modality": _SENSOR,
            "entity_refs": (reading.entity_id,),
            "observed_at": batch.received_at, "received_at": received_at,
            "payload": {
                **measurement_payload(reading.kind.value, reading.value, reading.unit),
                "measurement_role": "supporting_observation",
            },
            "raw_ref": f"simulation:{_REPORT_CASE}/{reading.entity_id}/building_sample_{batch.simulation_second}_{order}",
            "processing_steps": [{
                "operation": "read_saved_simulation_measurement",
                "producer": "building_simulation",
            }],
            "parent_evidence_ids": (),
        }))
    return tuple(records)


class OperatorReport(DesignRecord):
    run_id: StableId
    floor_id: StableId
    room_id: StableId
    text: Annotated[
        str, StringConstraints(strict=True, strip_whitespace=True, min_length=1,
                               max_length=OPERATOR_REPORT_MAX_LENGTH),
    ]


class DemoReportView(DesignRecord):
    id: StableId
    entity_id: StableId
    source: Literal["sensor", "field_report", "operator_report"]
    origin: Literal["simulation", "operator"]
    simulation_second: Second
    observed_at: UtcTimestamp
    received_at: UtcTimestamp
    reading: TelemetryReading | None = None
    text: str | None = None
    scenario_observed_at: UtcTimestamp | None = None


class OperatorReportConflict(ValueError):
    """The same request key cannot identify two different reports."""


@dataclass(frozen=True, slots=True)
class _ReportToSave:
    record: EvidenceWithSource
    delivery: EvidenceDelivery
    view: DemoReportView


@dataclass(frozen=True, slots=True)
class _ReportTime:
    observed_second: int
    send_second: int
    source_id: str
    authored: AuthoredReport | None = None


def _report_times(scenario: DemoScenario) -> dict[int, tuple[tuple[int, _ReportTime], ...]]:
    times = [
        _ReportTime(time.observed_second, time.send_second, entity_id)
        for time in scenario.report_times for entity_id in scenario.reading_ids
    ]
    times.extend(
        _ReportTime(report.observed_second, report.send_second, report.source_id, report)
        for report in scenario.authored_reports
    )
    times.sort(key=lambda item: item.send_second)
    by_step: dict[int, list[tuple[int, _ReportTime]]] = {}
    for sequence, time in enumerate(times, start=1):
        by_step.setdefault(time.observed_second, []).append((sequence, time))
    return {step: tuple(events) for step, events in by_step.items()}


class DemoReports:
    def __init__(
        self, *, intake: IngestEvidence, run_id: str, scenario: DemoScenario | None,
        save_report: Callable[[str, DemoReportView], None],
        incident_id: str | None = None, report_prefix: str = "building_report",
        detect_readings: Callable[[ObservationBatch], tuple[PointReading, ...]] | None = None,
        analysis_queue: BuildingAnalysisQueue | None = None,
        assess_observations: Callable[[ReportBuildingContext], SourceAssessmentResult | None] | None = None,
        supporting_records: Callable[[ObservationBatch], tuple[EvidenceWithSource, ...]] | None = None,
        supporting_intake: IngestEvidence | None = None,
    ) -> None:
        self.watch_findings: Callable[[], list[dict[str, JsonValue]]] = list
        self._intake = intake
        self._incident_id = incident_id or building_incident_id(run_id)
        self._report_prefix = report_prefix
        self._times = _report_times(scenario) if detect_readings is None and scenario is not None else {}
        self._detect_readings = detect_readings
        self._analysis_queue = analysis_queue
        self._assess_observations = assess_observations
        self._alert_saved = False
        self._supporting_records = supporting_records
        self._supporting_intake = supporting_intake
        self._supporting: tuple[EvidenceWithSource, ...] | None = None
        self._supporting_saved = 0
        self._save_report = save_report
        self._lock = Lock()
        self._saved: dict[str, DemoReportView] = {}
        self._report_waiting: _ReportToSave | None = None
        self.last_saved_second: int | None = None

    async def send(self, batch: ObservationBatch, next_second: int) -> None:
        async with self._lock:
            self.last_saved_second = batch.simulation_second
            await self._save_waiting_report()
            if self._detect_readings is None:
                await self._send_scheduled_reports(batch, next_second)
            elif not self._alert_saved:
                await self._send_detected_readings(batch)

    async def _send_detected_readings(self, batch: ObservationBatch) -> None:
        if self._detect_readings is None:
            return
        readings = self._detect_readings(batch)
        if not readings:
            return
        await self._save_supporting_records(batch)
        last: DemoReportView | None = None
        for order, reading in enumerate(readings, start=1):
            evidence_id = f"{self._report_prefix}_{order}"
            saved = self._saved.get(evidence_id)
            if saved is None:
                telemetry = TelemetryReading.model_validate({
                    "entity_id": reading.entity_id, "point": reading.point,
                    "quantity": reading.kind.value, "unit": reading.unit, "value": reading.value,
                })
                saved = await self._save_report_data(
                    evidence_id=evidence_id, source_id=reading.entity_id, refs=(reading.entity_id,),
                    modality=_SENSOR,
                    payload=measurement_payload(telemetry.quantity, telemetry.value, telemetry.unit),
                    step="read_simulation_signal", producer="building_simulation",
                    observed_at=batch.received_at, received_at=now_utc().isoformat(),
                    display_source=_SENSOR, origin="simulation", simulation_second=batch.simulation_second,
                    reading=telemetry, text=None,
                )
            last = saved
        if last is not None and self._analysis_queue is not None:
            # Select the last committed report so all same-batch evidence remains visible.
            context = await self._analysis_queue.context(self._incident_id, last.id)
            assessment = self._assess_observations(context) if self._assess_observations is not None else None
            await self._analysis_queue.enqueue(self._incident_id, last.id, assessment)
        self._alert_saved = True

    async def _save_supporting_records(self, batch: ObservationBatch) -> None:
        if self._supporting_records is None:
            return
        if self._supporting_intake is None:
            raise ReportDeliveryFailed("The supporting evidence intake is not installed.")
        if self._supporting is None:
            self._supporting = self._supporting_records(batch)
        for record in self._supporting[self._supporting_saved:]:
            delivery = EvidenceDelivery(
                run_id=self._incident_id, scenario_id=_REPORT_CASE, scenario_input_id=PRACTICE_REPORTS,
                event_id=f"deliver_{record.evidence_id}", sequence=self._supporting_saved + 1,
            )
            result = await self._supporting_intake(record, delivery)
            if result.status not in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE):
                raise ReportDeliveryFailed("The checked operating reference could not be saved.")
            self._supporting_saved += 1

    async def _send_scheduled_reports(self, batch: ObservationBatch, next_second: int) -> None:
        measured = {
            reading.entity_id: reading
            for reading in batch.readings if reading.kind in (ReadingKind.TEMPERATURE, ReadingKind.AIRFLOW)
        }
        for order, time in self._times.get(batch.simulation_second, ()):
            evidence_id = f"{self._report_prefix}_{order}"
            if evidence_id in self._saved:
                continue
            if not batch.simulation_second <= time.send_second < next_second:
                raise ReportDeliveryFailed("A report must be sent before the next reading replaces its context.")
            payload: dict[str, JsonValue]
            modality: Modality
            report_reading: TelemetryReading | None = None
            if time.authored is not None:
                modality = _FIELD_REPORT
                refs = time.authored.entity_ids
                payload = {"text": time.authored.text}
                step = "read_practice_report"
            else:
                modality = _SENSOR
                reading = measured.get(time.source_id)
                if reading is None or reading.unit is None:
                    raise ReportDeliveryFailed("The scheduled sensor did not provide a reading.")
                refs = (reading.entity_id,)
                report_reading = TelemetryReading.model_validate({
                    "entity_id": reading.entity_id, "point": reading.point,
                    "quantity": reading.kind.value, "unit": reading.unit, "value": reading.value,
                })
                payload = measurement_payload(
                    report_reading.quantity, report_reading.value, report_reading.unit,
                )
                step = "read_simulation_signal"
            await self._save_scheduled_report(evidence_id, time, refs, modality, payload, step, batch, report_reading)

    async def _save_scheduled_report(
        self, evidence_id: str, time: _ReportTime, refs: tuple[str, ...], modality: Modality,
        payload: dict[str, JsonValue], step: str, batch: ObservationBatch,
        reading: TelemetryReading | None,
    ) -> None:
        await self._save_report_data(
            evidence_id=evidence_id, source_id=time.source_id, refs=refs, modality=modality,
            payload=payload, step=step, producer="building_simulation",
            observed_at=batch.received_at, received_at=now_utc().isoformat(),
            display_source=_FIELD_REPORT if time.authored is not None else _SENSOR,
            origin="simulation", simulation_second=batch.simulation_second,
            reading=reading, text=time.authored.text if time.authored else None,
        )

    async def save_operator_report(
        self, report: OperatorReport, simulation_second: int, request_id: UUID,
    ) -> DemoReportView:
        async with self._lock:
            await self._save_waiting_report()
            evidence_id = f"{_OPERATOR_REPORT}_{request_id.hex}"
            saved = self._saved.get(evidence_id)
            if saved is not None:
                if saved.entity_id != report.room_id or saved.text != report.text:
                    raise OperatorReportConflict("Use a new request key for a different report.")
                return saved
            reported_at = now_utc().isoformat()
            return await self._save_report_data(
                evidence_id=evidence_id,
                source_id=_OPERATOR_REPORT, refs=(report.room_id,), modality=_FIELD_REPORT,
                payload={"text": report.text}, step=READ_OPERATOR_REPORT, producer="building_viewer",
                observed_at=reported_at, received_at=reported_at, display_source=_OPERATOR_REPORT,
                origin="operator", simulation_second=simulation_second, reading=None, text=report.text,
            )

    async def _save_report_data(
        self, *, evidence_id: str, source_id: str, refs: tuple[str, ...], modality: Modality,
        payload: dict[str, JsonValue], step: str, producer: str, observed_at: str, received_at: str,
        display_source: Literal["sensor", "field_report", "operator_report"],
        origin: Literal["simulation", "operator"], simulation_second: int,
        reading: TelemetryReading | None, text: str | None,
    ) -> DemoReportView:
        required_time = max(
            (datetime.fromisoformat(observed_at),
             *(datetime.fromisoformat(report.received_at) for report in self._saved.values())),
        )
        if datetime.fromisoformat(received_at) < required_time:
            raise ReportDeliveryNotReady("Wait for the report clock before sending this reading.")
        record = EvidenceWithSource.model_validate({
            "schema_id": EvidenceKind.WITH_SOURCE,
            "evidence_id": evidence_id,
            "source_id": source_id,
            "modality": modality,
            "entity_refs": refs,
            "observed_at": observed_at,
            "received_at": received_at,
            "payload": payload,
            "raw_ref": f"simulation:{_REPORT_CASE}/{source_id}/{evidence_id}",
            "processing_steps": [{"operation": step, "producer": producer}],
            "parent_evidence_ids": (),
        })
        delivery = EvidenceDelivery.model_validate({
            "run_id": self._incident_id, "scenario_id": _REPORT_CASE,
            "scenario_input_id": PRACTICE_REPORTS, "event_id": f"deliver_{evidence_id}",
            "sequence": self._supporting_saved + len(self._saved) + 1,
        })
        view = DemoReportView(
            id=evidence_id, entity_id=refs[0], source=display_source, origin=origin,
            simulation_second=simulation_second, observed_at=record.observed_at,
            received_at=record.received_at, reading=reading, text=text,
        )
        self._report_waiting = _ReportToSave(record, delivery, view)
        await self._save_waiting_report()
        return view

    async def _save_waiting_report(self) -> None:
        waiting = self._report_waiting
        if waiting is None:
            return
        # Keep the same ID, sequence and times if a database reply is lost.
        try:
            result = await self._intake(waiting.record, waiting.delivery)
        except (PersistenceError, OSError, SQLAlchemyError) as error:
            if temporary_storage_error(error):
                raise ReportDeliveryNotReady("Check the report list before sending this report again.") from error
            self._report_waiting = None
            raise ReportDeliveryFailed("The report could not be saved.") from error
        self._report_waiting = None
        if result.status not in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE):
            raise ReportDeliveryFailed("The building report was not saved.")
        self._saved[waiting.record.evidence_id] = waiting.view
        self._save_report(self._incident_id, waiting.view)
