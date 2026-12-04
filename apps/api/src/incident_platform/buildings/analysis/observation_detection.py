"""Choose observations from published telemetry and the building's physical model."""
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
from pydantic import JsonValue, TypeAdapter

from incident_platform.buildings.analysis.adaptive_observation import (
    Action,
    FloatArray,
    Sample,
    Search,
    Settings,
)
from incident_platform.buildings.analysis.sensor_watch import SensorWatch
from incident_platform.buildings.analysis.source_readings import SourceAssessmentResult
from incident_platform.buildings.analysis.thermal_observation import (
    ROOM_CONDITION_CAUSES,
    SENSOR_BIAS_CAUSES,
    OperatingChange,
    Room,
)
from incident_platform.buildings.design.components import (
    AirflowSensor,
    AirHandler,
    AirOutlet,
    TemperatureSensor,
)
from incident_platform.buildings.design.spec import BuildingSpec
from incident_platform.buildings.reports.incident_context import (
    HISTORY_STEPS,
    ReportBuildingContext,
    TimedReading,
)
from incident_platform.buildings.simulation.observations import (
    BuildingRun,
    ObservationBatch,
    OperatingQuantity,
    OperatingReading,
    PointReading,
    ReadingKind,
)
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.common.temperature import celsius_to_kelvin, kelvin_to_celsius
from incident_platform.evidence.model import EvidenceWithSource

_PHYSICAL = frozenset((ReadingKind.TEMPERATURE, ReadingKind.AIRFLOW))


def physical_batch(batch: ObservationBatch) -> ObservationBatch:
    return batch.model_copy(update={"readings": tuple(v for v in batch.readings if v.kind in _PHYSICAL)})


def physical_points(batch: ObservationBatch) -> dict[str, PointReading]:
    points = {v.point: v for v in batch.readings if v.kind in _PHYSICAL}
    if not points:
        raise ValueError("Physical observations are unavailable.")
    return points


@dataclass
class _RoomSearch:
    points: tuple[str, str | None, str]
    outlet_id: str
    room: Room
    search: Search
    next_read: Action | None = None
    sensor_watch: SensorWatch | None = None


class ObservationDetector:
    """No schedule, reference trace, scenario identity or truth is accepted here."""

    def __init__(self, *, design: BuildingSpec, signals: SignalMap, step_seconds: int) -> None:
        if design.building_id != signals.building_id or step_seconds <= 0:
            raise ValueError("Use the checked building map and observation cadence.")
        self._design, self._signals, self._step = design, signals, step_seconds
        self._cached_second = -1
        self._cached_batch: ObservationBatch | None = None
        self._cached_result: tuple[PointReading, ...] = ()
        self._unavailable: str | None = None
        self._run: BuildingRun | None = None
        self._batches: dict[int, ObservationBatch] = {}
        self._saved_decisions: dict[int, dict[str, object]] = {}
        self._expected: dict[int, dict[str, float]] = {}
        self._rooms: dict[str, _RoomSearch] = {}
        points = {v.entity_id: v.point for v in signals.measurements}
        outlets = {v.served_room_id: v for v in design.equipment if isinstance(v, AirOutlet)}
        handlers = {v.entity_id: v for v in design.equipment if isinstance(v, AirHandler)}
        self._settings = Settings(step=step_seconds)
        for space in design.spaces:
            if space.thermal is None:
                continue
            outlet = outlets[space.entity_id]
            thermometers = [v for v in design.sensors if isinstance(v, TemperatureSensor) and v.room_id == space.entity_id]
            flow = [v for v in design.sensors if isinstance(v, AirflowSensor) and v.outlet_id == outlet.entity_id]
            if not thermometers or not flow:
                raise ValueError("The room needs a physical temperature and airflow sensor.")
            channels = (points[thermometers[0].entity_id], points[thermometers[1].entity_id] if len(thermometers)>1 else None, points[flow[0].entity_id])
            thermal = space.thermal
            room = Room(thermal.heat_capacity_j_per_k, thermal.outside_heat_transfer_w_per_k,
                        max(thermal.internal_heat_w, 1.0), outlet.rated_airflow_kg_s,
                        kelvin_to_celsius(handlers[outlet.air_handler_id].supply_temperature_k),
                        kelvin_to_celsius(design.outdoor_temperature_k), kelvin_to_celsius(thermal.initial_temperature_k))
            self._rooms[space.entity_id] = _RoomSearch(channels, outlet.entity_id, room,
                Search(room, self._settings, tuple(i for i,p in enumerate(channels) if p is not None)))
        self._room_ids = tuple(self._rooms)
        self._temperature = np.asarray([self._rooms[key].room.initial for key in self._room_ids])
        self._links = np.zeros((len(self._rooms), len(self._rooms)))
        for link in design.room_heat_links:
            a, b = (self._room_ids.index(key) for key in link.room_ids)
            self._links[a,b] = self._links[b,a] = link.heat_transfer_w_per_k

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def assessments(self) -> dict[str, object]:
        return {key: {**state.search.decision(), "context_unavailable": self._unavailable,
                      "selected_samples": [asdict(v) for v in state.search.samples],
                      "point_reads": len(state.search.used), "planning": state.search.log,
                      "incident": "missing_evidence" if self._unavailable else "observation_pending" if state.next_read is not None else state.search.decision()["incident"],
                      "sensor_watch": ({"first_second":state.sensor_watch.first,"last_second":state.sensor_watch.last,
                                        "episodes":state.sensor_watch.episodes,"confirmed":state.sensor_watch.confirmed,
                                        "reason":state.sensor_watch.reason} if state.sensor_watch else None),
                      "pending_observation": {"second": state.next_read.second, "channels": list(state.next_read.channels)} if state.next_read is not None else None}
                for key,state in self._rooms.items()}

    def _operating(self, batch: ObservationBatch) -> dict[tuple[str, OperatingQuantity], OperatingReading]:
        known = {v.point: v for v in self._signals.inputs if v.quantity in set(OperatingQuantity)}
        values = {}
        for value in batch.operating:
            point = known.get(value.point)
            if point is None or (point.entity_id, point.quantity, point.unit) != (value.entity_id, value.quantity, value.unit):
                raise ValueError("Operating context does not match the registered controller signal.")
            if value.applied_at_second > batch.simulation_second or value.applied_at_second < max(0,batch.simulation_second-self._step):
                raise ValueError("The controller observation is future or stale.")
            values[value.entity_id,value.quantity] = value
        if {v.point for v in batch.operating} != set(known):
            raise ValueError("Published controller or weather context is missing.")
        return values

    def _forecast(self, temperature: FloatArray, controls: Mapping[tuple[str, OperatingQuantity], OperatingReading], duration: int) -> FloatArray:
        rooms = [self._rooms[key].room for key in self._room_ids]
        outside = next(kelvin_to_celsius(v.value) for (_,q),v in controls.items() if q == OperatingQuantity.OUTDOOR_TEMPERATURE)
        heat = np.asarray([controls[key,OperatingQuantity.ROOM_HEAT].value for key in self._room_ids])
        flow = np.asarray([state.room.flow*controls[state.outlet_id,OperatingQuantity.OUTLET_OPENING].value for state in self._rooms.values()])
        capacity = np.asarray([v.capacity for v in rooms])
        conductance = np.asarray([v.conductance for v in rooms])
        supply = np.asarray([v.supply for v in rooms])
        result = temperature.copy()
        # One-second integration is bounded by the delivered communication interval.
        for _ in range(duration):
            neighbor = self._links @ result - self._links.sum(axis=1)*result
            result += (conductance*(outside-result)+heat+1005.0*flow*(supply-result)+neighbor)/capacity
        return result

    def inspect(self, batch: ObservationBatch) -> tuple[PointReading, ...]:
        second = batch.simulation_second
        if second == self._cached_second:
            if batch != self._cached_batch:
                raise ValueError("A published sample cannot change at the same timestamp.")
            return self._cached_result
        if second != max(0,self._cached_second+self._step) and self._cached_second >= 0:
            self._unavailable = "Observation cadence was interrupted."
            return ()
        try:
            controls = self._operating(batch)
            measured = physical_points(batch)
            expected = {v.point:(v.entity_id,v.quantity,v.unit) for v in self._signals.measurements}
            if set(measured) != set(expected) or any((v.entity_id,v.kind,v.unit) != expected[p] for p,v in measured.items()):
                raise ValueError("A physical point is missing or has the wrong identity or unit.")
        except ValueError as error:
            self._unavailable = str(error)
            return ()
        if self._unavailable is not None:
            return ()
        if self._cached_second >= 0:
            self._temperature = self._forecast(self._temperature, controls, self._step)
        following = self._forecast(self._temperature, controls, self._step)
        outside = next(kelvin_to_celsius(v.value) for (_,q),v in controls.items() if q == OperatingQuantity.OUTDOOR_TEMPERATURE)
        found = {}
        for index,(room_id,state) in enumerate(self._rooms.items()):
            opening = controls[state.outlet_id,OperatingQuantity.OUTLET_OPENING]
            heat = controls[room_id,OperatingQuantity.ROOM_HEAT]
            flow = state.room.flow*opening.value
            state.search.publish_context(second, OperatingChange(opening.applied_at_second,opening.value,heat.value/state.room.heat,outside),
                (float(self._temperature[index]),float(self._temperature[index]),flow),
                (float(following[index]),float(following[index]),flow))
            def read(channels: tuple[int, ...], points: tuple[str, str | None, str] = state.points) -> tuple[float, ...]:
                selected = [(c,points[c]) for c in channels]
                if any(point is None for _,point in selected):
                    raise ValueError("A selected observation has no registered sensor.")
                return tuple(
                    kelvin_to_celsius(measured[point].value) if channel < 2 else float(measured[point].value)
                    for channel, point in selected if point is not None
                )
            state.next_read = state.search.observe_available(second, read)
            decision = state.search.decision()
            sensor_only = decision["source_class"] in SENSOR_BIAS_CAUSES
            if (state.search.current_pair_state(second) == "disagreement"
                    and decision["source_class"] not in ROOM_CONDITION_CAUSES):
                sensor_only = True
            if sensor_only and state.sensor_watch is None:
                state.sensor_watch = SensorWatch(self._settings.sensor_review_seconds, self._settings.max_sample_age_seconds)
            if state.sensor_watch is not None:
                state.search.read_pair_for_review(second, read)
                state.sensor_watch.observe(second, state.search.current_pair_state(second))
            decision = state.search.decision()
            sensor_only = (decision["source_class"] in SENSOR_BIAS_CAUSES
                           or (state.search.current_pair_state(second) == "disagreement"
                               and decision["source_class"] not in ROOM_CONDITION_CAUSES))
            physical_support = decision["source_class"] in ROOM_CONDITION_CAUSES
            # A recovered pulse can invalidate the persistent-bias model. That
            # mismatch is not new corroboration of a physical room incident.
            allow_sensor = state.sensor_watch is None or state.sensor_watch.confirmed or physical_support
            if state.next_read is None and decision["incident"] in ("incident", "outside_model") and allow_sensor:
                found.update({p:measured[p] for p in state.points if p is not None})
        self._cached_second, self._cached_batch = second, batch
        self._cached_result = tuple(found.values())
        self._batches[second] = batch
        self._saved_decisions[second] = self.assessments
        self._expected[second] = {point: celsius_to_kelvin(float(self._temperature[i])) if channel<2 else
            state.room.flow*controls[state.outlet_id,OperatingQuantity.OUTLET_OPENING].value
            for i,state in enumerate(self._rooms.values()) for channel,point in enumerate(state.points) if point is not None}
        return self._cached_result


    def bind_run(self, run: BuildingRun) -> None:
        if run.source.building_id != self._design.building_id or run.step_seconds != self._step:
            raise ValueError("The published observation reader belongs to another building or cadence.")
        if self._run is not None and self._run != run:
            raise ValueError("The observation reader is already attached to another run.")
        self._run = run

    def _checked_batch(self, context: ReportBuildingContext) -> ObservationBatch:
        if self._run != context.run or context.through_simulation_second not in self._batches:
            raise ValueError("The report has no matching published observation batch.")
        batch = self._batches[context.through_simulation_second]
        if datetime.fromisoformat(batch.received_at) > datetime.fromisoformat(context.read_at):
            raise ValueError("Published observations are newer than the report cutoff.")
        return batch

    def source_result(self, context: ReportBuildingContext) -> SourceAssessmentResult:
        batch = self._checked_batch(context)
        identities = {(p.point,p.entity_id) for p in context.paths}
        allowed = {p for p,_ in identities}
        saved = self._saved_decisions[batch.simulation_second]
        decisions = TypeAdapter(dict[str, dict[str, JsonValue]]).validate_python(saved)
        chosen = set()
        relevant = {}
        for room_id,state in self._rooms.items():
            if not any(p in allowed for p in state.points):
                continue
            decision = decisions[room_id]
            samples = TypeAdapter(list[Sample]).validate_python(decision['selected_samples'])
            for sample in samples:
                point = state.points[sample.channel]
                if point in allowed:
                    chosen.add((sample.second,point))
            relevant[room_id] = {k:v for k,v in decision.items() if k in ('incident','source_class','probabilities','decision_second','source_limit','context_unavailable','sensor_watch')}
        # The observer is bound to this exact run and receives each batch only
        # after CollectReadings has committed it. Retain the actual selected
        # samples even when the general report history is shorter.
        selected_values = []
        for second, point in sorted(chosen):
            actual = self._batches.get(second)
            if actual is None or second > batch.simulation_second or datetime.fromisoformat(actual.received_at) > datetime.fromisoformat(context.read_at):
                raise ValueError("Selected observations are outside this report cutoff.")
            matches = [r for r in actual.readings if r.point == point and (r.point,r.entity_id) in identities]
            if len(matches) != 1:
                raise ValueError("Selected observation identity is ambiguous.")
            selected_values.append(TimedReading(
                simulation_second=second, simulated_observed_at=context.run.observed_at(second).isoformat(),
                received_at=actual.received_at, reading=matches[0]))
        selected = tuple(selected_values)
        sources = {v['source_class'] for v in relevant.values() if v['incident']=='incident' and isinstance(v['source_class'],str)}
        outside = any(v['incident']=='outside_model' for v in relevant.values())
        source = next(iter(sources)) if len(sources)==1 and not outside else None
        return SourceAssessmentResult(
            source=source, reading_order=tuple(f"{item.reading.point}_at_{item.simulation_second}" for item in selected),
            reads=len(selected), rooms_to_watch=tuple(k for k,v in relevant.items() if v['incident']!='normal_for_observed_context'),
            recovered_reads=(), outside_model=outside, selected_readings=selected,
            saved_readings_checked=len(context.history),
            observation_decisions=TypeAdapter(dict[str, JsonValue]).validate_python(relevant),
        )

    def recorded_readings(self, second: int) -> tuple[PointReading, ...]:
        batch = self._batches.get(second)
        return batch.readings if batch is not None else ()

    def recorded_at(self, second: int) -> str | None:
        batch = self._batches.get(second)
        return batch.received_at if batch is not None else None

    def watch_history(self, through: ObservationBatch) -> tuple[ObservationBatch, ...]:
        """Retain observed episode/recovery evidence even before any incident opens."""
        seconds = {second for state in self._rooms.values() if state.sensor_watch is not None
                   for second in state.sensor_watch.evidence_seconds if second <= through.simulation_second}
        return tuple(self._batches[second] for second in sorted(seconds) if second in self._batches)

    def committed_history(self, through: ObservationBatch, *, limit: int) -> tuple[ObservationBatch, ...]:
        if self._batches.get(through.simulation_second) != through or limit <= 0:
            raise ValueError("Use an immutable committed observation as the history cutoff.")
        return tuple(self._batches[second] for second in sorted(self._batches)
                     if through.simulation_second - (limit - 1) * self._step <= second <= through.simulation_second)

    def operating_records(self, context: ReportBuildingContext) -> tuple[EvidenceWithSource, ...]:
        batch = self._checked_batch(context)
        allowed = {(p.point,p.entity_id) for p in context.paths}
        records = []
        for room_id,state in self._rooms.items():
            measurements = [r for r in batch.readings if r.point in state.points and (r.point,r.entity_id) in allowed]
            if not measurements:
                continue
            controller = [v.model_dump(mode='json') for v in batch.operating
                          if v.entity_id in (room_id,state.outlet_id) or v.quantity==OperatingQuantity.OUTDOOR_TEMPERATURE]
            payload = {
                'measurement_role':'physical_model_expectation',
                'scope':'Model expectation from published controller/weather context and fixed Digital Twin physics. This is not an independently measured healthy reference or proof of a specific failed component.',
                 'published_at':batch.received_at, 'controller_observations':controller,
                'uncertainty_basis': {
                    'kind':'configured_physical_observation_model_assumptions_not_operational_thresholds',
                    'temperature_shared_standard_deviation_c':self._settings.temperature_shared_sigma,
                    'temperature_sensor_standard_deviation_c':self._settings.temperature_sensor_sigma,
                    'persistent_sensor_fraction':0.4,
                    'note':'Small disagreement between room probes is not itself a confirmed fault. Persistent sensor bias and shared process uncertainty are correlated, not independent repeated confirmations.'},
                'model_supply_temperature':{'value':celsius_to_kelvin(state.room.supply),'unit':'K','basis':'Digital Twin design setpoint, not measured delivered cooling'},
                'readings':[{'point':r.point,'entity_id':r.entity_id,'quantity':r.kind.value,'unit':r.unit,
                             'value':r.value,'model_expected_value':self._expected[observed.simulation_second][r.point],
                             'collected_at':observed.received_at} for observed in self.committed_history(batch, limit=HISTORY_STEPS)
                            for r in observed.readings if r.point in state.points and (r.point,r.entity_id) in allowed],
            }
            evidence_id='model_context_'+hash_bytes(write_stable_json(payload))
            records.append(EvidenceWithSource.model_validate({
                'schema_id':'evidence_with_source','evidence_id':evidence_id,'source_id':room_id,
                'modality':'sensor','entity_refs':tuple(r.entity_id for r in measurements),
                'observed_at':batch.received_at,'received_at':context.read_at,'payload':payload,
                'raw_ref':f'simulation:building_exercise/{room_id}/{evidence_id}',
                'processing_steps':[{'operation':'read_published_controller_and_model_expectation','producer':'building_observation'}],
                'parent_evidence_ids':(),
            }))
        return tuple(records)
