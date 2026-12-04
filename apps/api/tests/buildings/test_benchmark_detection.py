from types import SimpleNamespace

import pytest

from incident_platform.buildings.analysis.observation_detection import (
    ObservationDetector,
)
from incident_platform.buildings.simulation.benchmark_schedule import (
    OnsetWindow,
    normal_schedule,
    randomize_onset,
)
from incident_platform.buildings.simulation.observations import (
    ObservationBatch,
    PointReading,
    ReadingKind,
)
from incident_platform.buildings.simulation.recording import ControlChange, RunSchedule
from incident_platform.buildings.simulation.signal_map import FAN_HEALTH


def batch(second=0, value=300.0, *, override=0.0):
    return ObservationBatch(simulation_second=second, received_at="2026-11-30T10:00:00Z", readings=(
        PointReading(point="room_temperature", entity_id="thermometer", kind=ReadingKind.TEMPERATURE,
                     value=value, unit="K"),
        PointReading(point="fan_command", entity_id="fan", kind=ReadingKind.FAN_SETTING,
                     value=override, unit="1"),
    ))


def design():
    from pathlib import Path

    from incident_platform.buildings.design.spec import load_building_spec
    root=Path(__file__).resolve().parents[4]
    return load_building_spec((root/'simulation/one_room/building.json').read_bytes())


def signal_map():
    from incident_platform.buildings.design.modelica import generate_model
    from incident_platform.buildings.simulation.signal_map import SignalMap
    return SignalMap.model_validate_json(generate_model(design(), use_operating_inputs=True)['signal_map.json'])


def physical_sample(second, temperature=300.0, airflow=0.5, opening=1.0):
    from incident_platform.buildings.simulation.observations import (
        OperatingQuantity,
        OperatingReading,
    )
    signals = signal_map()
    return ObservationBatch(simulation_second=second,received_at="2026-11-30T10:00:00Z",readings=tuple(
        PointReading(point=p.point,entity_id=p.entity_id,kind=ReadingKind(p.quantity),
                     value=temperature if p.quantity=='temperature' else airflow,unit=p.unit)
        for p in signals.measurements),operating=tuple(
        OperatingReading(entity_id=p.entity_id,point=p.point,quantity=OperatingQuantity(p.quantity),
                         unit=p.unit,value=opening if p.quantity=='outlet_opening' else p.normal,
                         applied_at_second=max(0,second-10))
        for p in signals.inputs if p.quantity in set(OperatingQuantity)))


def detector():
    return ObservationDetector(design=design(),signals=signal_map(),step_seconds=10)


def test_equal_published_prefixes_have_identical_choices_despite_different_future():
    # Future scripts stay in the generator/test harness, not in the detector.
    prefix = [physical_sample(t) for t in range(0,31,10)]
    first_future = [physical_sample(40,temperature=310.0)]
    second_future = [physical_sample(40,temperature=299.0,airflow=0.2,opening=0.4)]
    assert first_future != second_future
    left,right = detector(),detector()
    for sample in prefix:
        assert left.inspect(sample) == right.inspect(sample)
        assert left.assessments == right.assessments
        assert left.inspect(sample) == right.inspect(sample)
    before = left.assessments
    left.inspect(first_future[0])
    right.inspect(second_future[0])
    assert left._saved_decisions[30] == right._saved_decisions[30] == before


def test_schedule_reference_truth_and_future_controller_fields_cannot_enter():
    from pydantic import ValidationError
    with pytest.raises(TypeError):
        ObservationDetector(design=design(),signals=signal_map(),step_seconds=10,schedule=object())
    with pytest.raises(TypeError):
        ObservationDetector(design=design(),signals=signal_map(),step_seconds=10,reference=object())
    for hidden in ('seed','scenario_id','truth','onset_second','future_commands'):
        with pytest.raises(ValidationError):
            ObservationBatch.model_validate({**physical_sample(0).model_dump(),hidden:'hidden'})
    saved=physical_sample(10).model_dump()
    saved['operating'][0]['applied_at_second']=20
    with pytest.raises(ValidationError,match='future'):
        ObservationBatch.model_validate(saved)
    saved=physical_sample(10).model_dump()
    saved['operating'][0]['quantity']='cooling_health'
    with pytest.raises(ValidationError):
        ObservationBatch.model_validate(saved)


def test_missing_operating_context_is_unknown_not_normal():
    checked=detector()
    assert checked.inspect(physical_sample(0).model_copy(update={'operating':()})) == ()
    assert all(v['incident']=='missing_evidence' for v in checked.assessments.values())


def test_onset_is_seeded_step_aligned_and_only_changes_fault_time():
    signals = SimpleNamespace(inputs=(SimpleNamespace(entity_id="fan", quantity=FAN_HEALTH,
        point="fan_input", activation_point="fan_active", min=0, max=1, normal=1),))
    schedule = RunSchedule(step_seconds=300, duration_seconds=7200, controls=(
        ControlChange(entity_id="fan",quantity=FAN_HEALTH,time_seconds=1800,value=0.4),
        ControlChange(entity_id="fan",quantity=FAN_HEALTH,time_seconds=5400,value=1),
    ))
    window = OnsetWindow(30,150)
    args = {"step_seconds":10,"duration_seconds":7200,"window":window,"seed":42}
    selected,onset = randomize_onset(schedule,signals,**args)
    assert (selected,onset) == randomize_onset(schedule,signals,**args)
    assert onset in window.choices(10) and onset+10<=180
    assert selected.controls[0].value == 0.4
    assert selected.controls[1].time_seconds-selected.controls[0].time_seconds == 3600
    assert len({randomize_onset(schedule,signals,**{**args,"seed":seed})[1] for seed in range(20)})>1
    assert normal_schedule(selected).controls == ()
    normal,onset = randomize_onset(normal_schedule(schedule),signals,**args)
    assert onset is None and normal.controls == ()


@pytest.mark.parametrize("first,last,step", [(0,100,10),(10,181,10),(170,180,10),(10,100,300)])
def test_invalid_or_single_choice_onset_window_is_rejected(first,last,step):
    with pytest.raises(ValueError):
        OnsetWindow(first,last).choices(step)


@pytest.mark.asyncio
@pytest.mark.parametrize("sensor_count", [1, 2])
@pytest.mark.parametrize("with_reference", [False, True])
async def test_automatic_reports_ignore_authored_schedule_and_queue_after_commits(sensor_count, with_reference):

    from incident_platform.buildings.reports.demo_reports import DemoReports
    from incident_platform.buildings.simulation.demo_catalog import DemoScenario
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.scenario.scheduler import SUBMISSION_ACCEPTED

    events = []
    sequences = []
    async def ingest(record, delivery):
        sequences.append(delivery.sequence)
        events.append(("saved", record))
        return SimpleNamespace(status=SUBMISSION_ACCEPTED)
    class Queue:
        async def context(self, incident, report):
            return events[-1][1]
        async def enqueue(self, incident, report, assessment):
            events.append(("queued", SimpleNamespace(id=report, received_at=events[-1][1].received_at)))
    scenario = DemoScenario.model_validate({"id":"exercise", "name":"Exercise",
        "schedule":{"path":"schedule.json","checksum":hash_bytes(b"schedule")},
        "authored_reports":[{"source_id":"person", "entity_ids":["thermometer"],
            "observed_second":0,"send_second":1,"text":"Answer label must never enter detector output."}]})
    def detected(observation):
        # This intake test supplies a fixed physical alert; model decisions have separate tests.
        found = (observation.readings[0],) if observation.simulation_second == 10 else ()
        return tuple(reading.model_copy(update={"entity_id": f"thermometer_{index}", "point": f"temperature_{index}"})
                     for reading in found for index in range(sensor_count))
    from incident_platform.evidence.model import EvidenceWithSource
    reference = EvidenceWithSource.model_validate({
        "schema_id": "evidence_with_source", "evidence_id": "reference", "source_id": "thermometer_0",
        "modality": "sensor", "entity_refs": ["thermometer_0"],
        "observed_at": "2026-11-30T09:00:00Z", "received_at": "2026-11-30T09:00:00Z",
        "payload": {"measurement_role": "independent_operating_reference", "signal": "temperature",
                    "unit": "K", "point": "temperature_0", "readings": [{"simulation_second": 10, "value": 300.0}]},
        "raw_ref": "simulation:building_exercise/thermometer_0/reference",
        "processing_steps": [{"operation": "check_saved_run_and_matched_operating_inputs", "producer": "building_operating_reference"}],
        "parent_evidence_ids": [],
    })
    async def supporting_intake(record, delivery):
        assert not events
        sequences.append(delivery.sequence)
        events.append(("reference", record))
        return SimpleNamespace(status=SUBMISSION_ACCEPTED)
    delivery = DemoReports(intake=ingest, run_id="building_test", scenario=scenario,
        save_report=lambda *args: None, detect_readings=detected, analysis_queue=Queue(),
        supporting_records=(lambda batch: (reference,)) if with_reference else None,
        supporting_intake=supporting_intake)
    await delivery.send(batch(0),10)
    assert events == []
    await delivery.send(batch(10,301.0),20)
    await delivery.send(batch(10,301.0),20)
    assert [item[0] for item in events] == (["reference"] if with_reference else []) + ["saved"] * sensor_count + ["queued"]
    assert sequences == list(range(1, sensor_count + int(with_reference) + 1))
    assert events[-1][1].id == f"building_report_{sensor_count}"
    assert events[-1][1].received_at == events[-2][1].received_at
    evidence = events[int(with_reference)][1]
    assert evidence.modality == "sensor" and evidence.entity_refs == ("thermometer_0",)
    assert "Answer label" not in str(evidence.payload)
    assert "fan_command" not in str(evidence.payload)
    assert evidence.observed_at == batch(10).received_at


@pytest.mark.asyncio
async def test_preparation_finishes_before_start_and_stop_does_not_run_it():
    import asyncio
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from incident_platform.buildings.simulation.demo_run import DemoRun, DemoStatus

    opened = asyncio.Event()
    @asynccontextmanager
    async def open_session(choice, run_id, save_report):
        opened.set()
        yield SimpleNamespace(simulation=SimpleNamespace(check_connection=lambda: True))
    collect = AsyncMock(return_value=DemoStatus.COMPLETED)
    runner = DemoRun(open_session, collect)
    choice = SimpleNamespace(profile=SimpleNamespace(id="building"), scenario=SimpleNamespace(id="exercise"))
    await runner.prepare(choice)
    await opened.wait()
    await asyncio.sleep(0)
    assert runner.view.status == DemoStatus.READY and runner.view.started_at is None
    collect.assert_not_awaited()
    await runner.stop(wait=True)
    assert runner.view.status == DemoStatus.STOPPED
    collect.assert_not_awaited()
    opened.clear()
    await runner.prepare(choice)
    await opened.wait()
    await asyncio.sleep(0)
    result = await runner.start_prepared(choice)
    assert result.started_at is not None
    await asyncio.sleep(0)
    await runner.stop(wait=True)
    collect.assert_awaited_once()


@pytest.mark.asyncio
async def test_automatic_analysis_cannot_call_model_without_source_assessment():
    from unittest.mock import AsyncMock

    from incident_platform.buildings.analysis.building_analysis import (
        BuildingAnalysisError,
        BuildingAnalysisService,
    )
    from incident_platform.contracts.baselines import B3

    installed = SimpleNamespace(runners={B3:object()}, check_sources=AsyncMock())
    service = SimpleNamespace(_installation=installed,
        _read_current_report=AsyncMock(return_value=(object(),object(),object())),
        _check_source_readings=AsyncMock(return_value=(None,"matched_operating_reference_unavailable")),
        _run_analysis=AsyncMock())
    with pytest.raises(BuildingAnalysisError, match="Source search is not ready"):
        await BuildingAnalysisService.analyze_current(service,"incident",B3,require_source_assessment=True)
    service._run_analysis.assert_not_awaited()

@pytest.mark.asyncio
async def test_start_audit_must_be_durable_before_collection_begins():
    import asyncio
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from incident_platform.buildings.simulation.demo_run import DemoRun, DemoStatus

    opened = asyncio.Event()

    @asynccontextmanager
    async def session(choice, run_id, save_report):
        opened.set()
        yield SimpleNamespace(simulation=SimpleNamespace(check_connection=lambda: True))

    collect = AsyncMock(return_value=DemoStatus.COMPLETED)
    runner = DemoRun(session, collect)
    choice = SimpleNamespace(profile=SimpleNamespace(id="building"), scenario=SimpleNamespace(id="exercise"))
    await runner.prepare(choice)
    await opened.wait()
    await asyncio.sleep(0)

    def cannot_save(view):
        raise OSError("Storage unavailable")

    with pytest.raises(OSError):
        await runner.start_prepared(choice, save_start=cannot_save)
    assert runner.view.status == DemoStatus.READY
    assert runner.view.started_at is None
    collect.assert_not_awaited()
    await runner.stop(wait=True)


def test_benchmark_evidence_files_are_private_and_not_overwritten(tmp_path):
    from incident_platform.buildings.simulation.benchmark_runtime import write_benchmark_record
    tmp_path.chmod(0o700)
    path = tmp_path / "record.json"
    write_benchmark_record(path, b"{}")
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        write_benchmark_record(path, b"changed")
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        write_benchmark_record(tmp_path / "other.json", b"{}")


@pytest.mark.parametrize("quantity,unit,value", [
    (ReadingKind.TEMPERATURE, "K", 299.125),
    (ReadingKind.AIRFLOW, "kg/s", 0.23),
])
def test_supporting_samples_are_exact_citable_physical_evidence(quantity, unit, value):
    import json

    from incident_platform.buildings.analysis.request_context import report_measurement_times
    from incident_platform.buildings.reports.demo_reports import supporting_measurement_records
    from incident_platform.buildings.reports.incident_context import TimedReading
    from incident_platform.buildings.reports.reading_map import ReadingPath
    from incident_platform.inference.model import Message

    supporting = PointReading(
        point="comparison_point", entity_id="comparison_sensor",
        kind=quantity, unit=unit, value=value,
    )
    outside = supporting.model_copy(update={"point": "outside_point", "entity_id": "outside_sensor"})
    observed = batch(10, 301.0).model_copy(update={
        "readings": (*batch(10, 301.0).readings, supporting, outside),
    })
    allowed = frozenset((item.point, item.entity_id) for item in observed.readings[:-1])
    records = supporting_measurement_records(
        observed, allowed_points=allowed,
        reported_points=frozenset({("room_temperature", "thermometer")}),
    )
    assert len(records) == 1
    record = records[0]
    assert record.entity_refs == ("comparison_sensor",)
    assert record.payload["value"] == value and record.payload["unit"] == unit
    assert record.observed_at == observed.received_at
    assert record.processing_steps[0].operation == "read_saved_simulation_measurement"
    assert "fan_command" not in str(record.payload)
    reading = TimedReading(
        simulation_second=10, simulated_observed_at="2026-01-01T00:00:10Z",
        received_at=observed.received_at, reading=supporting,
    )
    paths = (ReadingPath(point=supporting.point, entity_id=supporting.entity_id,
                         room_id="comparison_room", equipment_ids=(), relation_ids=()),)
    messages = (Message(role="user", content=json.dumps({
        "stored_evidence_records": [record.model_dump(mode="json")],
    })),)
    linked = report_measurement_times(messages, (reading,), paths)
    assert len(linked) == 1
    assert linked[0]["evidence_id"] == record.evidence_id
    assert linked[0]["collected_at"] == observed.received_at
    assert linked[0]["value"] == value and linked[0]["unit"] == unit
    wrong_time = reading.model_copy(update={"received_at": "2026-11-30T10:00:01Z"})
    assert report_measurement_times(messages, (wrong_time,), paths) == []


def test_supporting_sample_without_recorded_unit_fails_closed():
    from incident_platform.buildings.reports.demo_reports import supporting_measurement_records

    value = batch()
    value = value.model_copy(update={"readings": (
        value.readings[0].model_copy(update={"unit": None}),
    )})
    with pytest.raises(ValueError, match="recorded unit"):
        supporting_measurement_records(value, allowed_points=frozenset({
            ("room_temperature", "thermometer"),
        }), reported_points=frozenset())
