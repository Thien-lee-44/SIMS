"""Turn committed physical observations into incident evidence and queued analysis."""
import os
from collections.abc import Callable
from pathlib import Path

from pydantic import JsonValue

from incident_platform.buildings.analysis.observation_detection import (
    ObservationDetector,
    physical_batch,
)
from incident_platform.buildings.analysis.thermal_observation import SENSOR_BIAS_CAUSES, Cause
from incident_platform.buildings.design.components import AirOutlet
from incident_platform.buildings.design.spec import BuildingSpec
from incident_platform.buildings.reports.demo_reports import (
    DemoReports,
    DemoReportView,
    building_incident_id,
    supporting_measurement_records,
)
from incident_platform.buildings.reports.incident_context import (
    HISTORY_STEPS,
    ReportBuildingContext,
    SourceState,
    TimedReading,
)
from incident_platform.buildings.reports.reading_map import ReadingMap
from incident_platform.buildings.simulation.observations import (
    BuildingRun,
    ObservationBatch,
    PointReading,
    now_utc,
)
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.ingestion.api_router import IngestEvidence
from incident_platform.persistence.building_analysis_queue import BuildingAnalysisQueue


class ObservationIntake:
    def __init__(self, *, design: BuildingSpec, signals: SignalMap, run: BuildingRun,
                 reading_map: ReadingMap, intake: IngestEvidence, supporting_intake: IngestEvidence,
                 save_report: Callable[[str, DemoReportView], None], queue: BuildingAnalysisQueue | None,
                 decisions_file: Path) -> None:
        self.run, self.reading_map = run, reading_map
        self.detector = ObservationDetector(design=design, signals=signals, step_seconds=run.step_seconds)
        self.detector.bind_run(run)
        self.decisions_file = decisions_file
        self.recorded_second = -1
        self._intake, self._supporting_intake = intake, supporting_intake
        self._save_report, self._queue = save_report, queue
        self._floors = {space.entity_id: space.floor_id for space in design.spaces}
        self._branches = {item.served_room_id: item.air_handler_id for item in design.equipment
                          if isinstance(item, AirOutlet)}
        self._active: dict[tuple[str, str], tuple[DemoReports, set[str]]] = {}
        self._incident_count = 0
        # The manual composer keeps its existing neutral path. Automatic incidents
        # below are scoped by observed condition, never by scenario identity.
        self.reports = DemoReports(intake=intake, run_id=run.run_id, scenario=None,
                                   save_report=save_report)
        self.reports.watch_findings = self.watch_findings

    def inspect(self, batch: ObservationBatch) -> tuple[PointReading, ...]:
        readings = self.detector.inspect(physical_batch(batch))
        if batch.simulation_second != self.recorded_second:
            self.decisions_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            descriptor = os.open(self.decisions_file, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(write_stable_json({"simulation_second": batch.simulation_second,
                    "collected_at": batch.received_at, "rooms": self.detector.assessments,
                    "reported_points": [value.point for value in readings]}) + b"\n")
            self.recorded_second = batch.simulation_second
        return readings

    def supporting_records(self, batch: ObservationBatch, detected: tuple[PointReading, ...] | None = None) -> tuple[EvidenceWithSource, ...]:
        detected = self.inspect(batch) if detected is None else detected
        scope = self.reading_map.for_analysis_report(tuple(item.entity_id for item in detected))
        points = {(path.point, path.entity_id) for path in scope.paths}
        readings = tuple(TimedReading(simulation_second=batch.simulation_second,
            simulated_observed_at=self.run.observed_at(batch.simulation_second).isoformat(),
            received_at=batch.received_at, reading=item) for item in batch.readings
            if (item.point, item.entity_id) in points)
        checked_at = now_utc().isoformat()
        context = ReportBuildingContext(run=self.run, report_received_at=checked_at,
            intake_received_at=checked_at, read_at=checked_at,
            through_simulation_second=batch.simulation_second, source_state=SourceState.CURRENT,
            source_end=None, paths=scope.paths, equipment_outside_rooms=scope.equipment_outside_rooms,
            latest=readings, history=readings, observation_basis="published_controller")
        records = list(self.detector.operating_records(context))
        history = {observed.simulation_second: observed for observed in (*self.detector.watch_history(batch),
                   *self.detector.committed_history(batch, limit=HISTORY_STEPS))}
        for observed in history.values():
            records.extend(supporting_measurement_records(observed, allowed_points=frozenset(points),
                reported_points=frozenset((item.point, item.entity_id) for item in detected)
                    if observed.simulation_second == batch.simulation_second else frozenset()))
        return tuple(records)

    def watch_findings(self) -> list[dict[str, JsonValue]]:
        findings: list[dict[str, JsonValue]] = []
        for room, raw in self.detector.assessments.items():
            if not isinstance(raw, dict) or not isinstance(raw.get("sensor_watch"), dict):
                continue
            watch = raw["sensor_watch"]
            if watch["first_second"] is None:
                continue
            observed_at = self.detector.recorded_at(watch["last_second"])
            points = {path.point for path in self.reading_map.paths if path.room_id == room}
            samples: list[JsonValue] = [{"entity_id":reading.entity_id,"value":reading.value,"unit":reading.unit}
                for reading in self.detector.recorded_readings(watch["last_second"])
                if reading.point in points and reading.kind.value == "temperature"]
            findings.append({"room_id":room,"floor_id":self._floors[room],"reason":watch["reason"], "confirmed":watch["confirmed"],
                "observed_at":observed_at,
                "episodes":watch["episodes"],"readings":samples})
        return sorted(findings, key=lambda row: (not bool(row["confirmed"]), str(row["observed_at"])), reverse=False)

    def _condition_groups(self, readings: tuple[PointReading, ...]) -> dict[tuple[str, str], tuple[tuple[PointReading, ...], set[str]]]:
        """Group observable conditions by mapped service branch and evidence family.

        An estimated source is only used to distinguish measurement families, not
        as a confirmed cause. Unknown and missing evidence never establish recovery.
        """
        groups: dict[tuple[str, str], tuple[list[PointReading], set[str]]] = {}
        assessments = self.detector.assessments
        by_point = {path.point: path.room_id for path in self.reading_map.paths}
        for reading in readings:
            room = by_point[reading.point]
            decision = assessments[room]
            if not isinstance(decision, dict):
                continue
            source = decision.get("source_class")
            if source in SENSOR_BIAS_CAUSES:
                key = (room, "sensor_comparison")
            elif source == Cause.FLOW:
                key = (self._branches[room], "air_delivery")
            elif source in (Cause.COOLING, Cause.LOAD):
                key = (self._branches[room], "thermal")
            else:
                key = (self._branches[room], "unresolved_observation")
            selected, rooms = groups.setdefault(key, ([], set()))
            selected.append(reading)
            rooms.add(room)
        return {key: (tuple(values), rooms) for key, (values, rooms) in groups.items()}

    async def receive(self, batch: ObservationBatch, next_second: int) -> None:
        # Always observe committed ticks, including while an earlier B3 job runs.
        detected = self.inspect(batch)
        assessments = self.detector.assessments
        for key, (_, rooms) in tuple(self._active.items()):
            states = [assessments.get(room) for room in rooms]
            if key[1] == "sensor_comparison" and any(
                isinstance(value, dict) and isinstance(value.get("sensor_watch"), dict)
                and value["sensor_watch"].get("confirmed") is True for value in states
            ):
                # A normal sample in a recovery gap does not close a confirmed
                # recurring sensor condition that the observer still watches.
                continue
            if all(isinstance(value, dict) and value.get("incident") == "normal_for_observed_context" for value in states):
                del self._active[key]
        for key, (readings, rooms) in self._condition_groups(detected).items():
            active = self._active.get(key)
            if active is None:
                related = [(old_key, value) for old_key, value in self._active.items()
                           if rooms.intersection(value[1])
                           and "unresolved_observation" in (key[1], old_key[1])]
                if len(related) == 1:
                    old_key, active = related[0]
                    if key[1] != "unresolved_observation":
                        del self._active[old_key]
                        self._active[key] = active
            if active is None:
                self._incident_count += 1
                number = self._incident_count
                incident = building_incident_id(self.run.run_id, number)
                def selected_readings(_batch: ObservationBatch, selected: tuple[PointReading, ...] = readings) -> tuple[PointReading, ...]:
                    return selected
                def supporting(observed: ObservationBatch, selected: tuple[PointReading, ...] = readings) -> tuple[EvidenceWithSource, ...]:
                    return self.supporting_records(observed, selected)
                delivery = DemoReports(intake=self._intake, run_id=self.run.run_id, scenario=None,
                    incident_id=incident, report_prefix=f"building_report_{number}", save_report=self._save_report,
                    detect_readings=selected_readings,
                    analysis_queue=self._queue, assess_observations=self.detector.source_result,
                    supporting_records=supporting,
                    supporting_intake=self._supporting_intake)
                self._active[key] = (delivery, rooms)
            else:
                delivery, known_rooms = active
                known_rooms.update(rooms)
            # Per-incident delivery is idempotent; it does not suppress monitoring.
            await delivery.send(batch, next_second)
