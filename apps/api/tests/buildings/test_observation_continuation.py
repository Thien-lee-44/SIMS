"""Focused observation stopping and evidence-cutoff regressions; no provider calls."""
import json
from types import SimpleNamespace

from incident_platform.buildings.analysis.adaptive_observation import Action, Search
from incident_platform.common.temperature import celsius_to_kelvin


def test_replan_after_read_does_not_turn_pending_future_into_stop():
    choices=iter((Action(20,(0,)),Action(30,(2,))))
    read=[];updated=[]
    search=SimpleNamespace(available_channels={0,2},choose=lambda:next(choices),
        update=lambda action,values:updated.append((action,values)))
    def measure(channels):read.extend(channels);return (25.0,)
    assert Search.observe_available(search,20,measure)==Action(30,(2,))
    assert read==[0] and updated==[(Action(20,(0,)),(25.0,))]


def test_current_complementary_sample_is_consumed_before_stop():
    choices=iter((Action(20,(0,)),Action(20,(2,)),None))
    search=SimpleNamespace(available_channels={0,2},choose=lambda:next(choices),update=lambda *_:None)
    read=[]
    def measure(channels):read.extend(channels);return tuple(1.0 for _ in channels)
    assert Search.observe_available(search,20,measure) is None
    assert read==[0,2]


def test_prior_frames_are_citable_at_exact_time_without_future():
    from test_benchmark_detection import detector, physical_sample

    from incident_platform.buildings.analysis.request_context import report_measurement_times
    from incident_platform.buildings.reports.demo_reports import supporting_measurement_records
    from incident_platform.buildings.reports.incident_context import TimedReading
    from incident_platform.buildings.reports.reading_map import ReadingPath
    from incident_platform.inference.model import Message
    reader=detector()
    for second in range(0,41,10):reader.inspect(physical_sample(second).model_copy(update={
        "received_at":f"2026-11-30T10:00:{second:02d}Z"}))
    cutoff=reader._batches[30]
    history=reader.committed_history(cutoff,limit=3)
    assert [b.simulation_second for b in history]==[10,20,30]
    records=[];readings=[];paths=[]
    for batch in history:
        allowed=frozenset((r.point,r.entity_id) for r in batch.readings)
        records.extend(supporting_measurement_records(batch,allowed_points=allowed,reported_points=frozenset()))
        readings.extend(TimedReading(simulation_second=batch.simulation_second,
            simulated_observed_at=batch.received_at,received_at=batch.received_at,reading=r) for r in batch.readings)
    for r in history[0].readings:paths.append(ReadingPath(point=r.point,entity_id=r.entity_id,
        room_id="room",equipment_ids=(),relation_ids=()))
    assert len({r.evidence_id for r in records})==len(records)
    messages=(Message(role="user",content=json.dumps({"stored_evidence_records":[r.model_dump(mode="json") for r in records]})),)
    linked=report_measurement_times(messages,tuple(readings),tuple(paths))
    assert {r["simulation_second"] for r in linked}=={10,20,30}
    assert len(linked)==len(readings)


def test_normal_command_variations_and_persistent_bias_do_not_alert():
    # Independent numerical integration supplies a synthetic healthy control.
    # These are unit-test observations, not BOPTEST operational results.
    import math

    from scipy.integrate import solve_ivp
    from test_benchmark_detection import detector, physical_sample

    from incident_platform.buildings.simulation.observations import OperatingQuantity
    reader=detector();state=next(iter(reader._rooms.values()));room=state.room
    temperature=room.initial
    alerts=[]
    for second in range(0,301,10):
        opening=(1.0,.45,.75,.35,.9)[(max(0,second-10)//60)%5]
        heat_fraction=1+.15*math.sin(max(0,second-10)/80)
        outdoor=room.outside+math.sin(max(0,second-10)/120)
        if second:
            def derivative(_,values,outdoor=outdoor,heat_fraction=heat_fraction,opening=opening):
                return [(room.conductance*1.03*(outdoor-values[0])+room.heat*heat_fraction
                         +1005*room.flow*opening*(room.supply-values[0]))/(room.capacity*1.08)]
            temperature=float(solve_ivp(derivative,(0,10),[temperature],rtol=1e-9,atol=1e-10).y[0,-1])
        sample=physical_sample(second,temperature=celsius_to_kelvin(temperature)+.04+.02*math.sin(second/70),
                               airflow=room.flow*opening,opening=opening)
        sample=sample.model_copy(update={"operating":tuple(v.model_copy(update={"value":
            celsius_to_kelvin(outdoor) if v.quantity==OperatingQuantity.OUTDOOR_TEMPERATURE else
            room.heat*heat_fraction if v.quantity==OperatingQuantity.ROOM_HEAT else v.value}) for v in sample.operating)})
        if reader.inspect(sample):alerts.append(second)
    assert alerts==[]
    assert all(d["incident"] not in ("incident","outside_model") for d in reader.assessments.values())


def test_pending_actions_remain_valid_at_source_assessment_json_boundary():
    from pydantic import JsonValue, TypeAdapter
    from test_benchmark_detection import detector, physical_sample

    reader = detector()
    reader.inspect(physical_sample(0))
    state = next(iter(reader._rooms.values()))
    state.next_read = Action(10, (0, 2))
    saved = reader.assessments
    checked = TypeAdapter(dict[str, dict[str, JsonValue]]).validate_python(saved)
    decision = next(iter(checked.values()))
    assert decision["incident"] == "observation_pending"
    assert decision["pending_observation"] == {"second": 10, "channels": [0, 2]}
    assert reader._saved_decisions[0] != saved
