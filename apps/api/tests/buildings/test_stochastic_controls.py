from dataclasses import replace

import pytest
from test_benchmark_detection import signal_map

from incident_platform.buildings.analysis.adaptive_observation import Search, Settings
from incident_platform.buildings.analysis.thermal_observation import OperatingChange, Room
from incident_platform.buildings.simulation.stochastic_controls import (
    EquipmentChange,
    OperatingExperiment,
    StochasticControls,
)


def test_online_generator_is_reproducible_without_a_future_timetable():
    left = StochasticControls(signal_map(),OperatingExperiment(),seed=17,step_seconds=10)
    right = StochasticControls(signal_map(),OperatingExperiment(),seed=17,step_seconds=10)
    assert left.events == []
    for second in range(0,601,10):
        assert left.at(second) == right.at(second)
        assert all(event["second"] <= second for event in left.events)
        assert left.at(second) == right.at(second)  # duplicate delivery draws nothing
    assert len(left.events) > 3
    assert any(e["quantity"]=="outlet_opening" for e in left.events)
    assert all(e["kind"]!="fault" for e in left.events)
    with pytest.raises(ValueError,match="next simulator tick"):
        left.at(620)


def test_fault_is_drawn_at_a_tick_once_and_never_put_in_operating_context():
    signals=signal_map()
    port=next(v for v in signals.inputs if v.quantity=="fan_health")
    case=OperatingExperiment(equipment_changes=(EquipmentChange(quantity="fan_health",entity_id=port.entity_id,
                             target_min=float(port.min),target_max=float(port.min)),))
    generator=StochasticControls(signals,case,seed=9,step_seconds=10)
    assert generator.events == []
    for second in range(0,901,10):
        generator.at(second)
    faults=[e for e in generator.events if e["kind"]=="fault"]
    assert len(faults)==1
    assert faults[0]["second"] <= 900
    assert generator.equipment[0].target is not None


def test_monitoring_does_not_exhaust_its_lifetime_budget():
    room=Room(100000,10,500,.3,18,30,25)
    settings=replace(Settings(),step=10,point_budget=3,quadrature_samples=2)
    search=Search(room,settings)
    search.used={(0,0),(0,1),(0,2)}
    for second in range(0,81,10):
        search.publish_context(second,OperatingChange(second,1,1),(25,25,.3),(25,25,.3))
    assert search.choose() is not None


def test_causal_b3_scope_excludes_future_scripts_and_matched_benchmark_references():
    import json

    from test_calibrated_readings import context

    from incident_platform.buildings.analysis.request_context import _scope_messages
    from incident_platform.inference.model import Message
    building=context().model_copy(update={"observation_basis":"published_controller"})
    common={"schema_id":"evidence_with_source","entity_refs":["thermometer"],
            "received_at":building.read_at,"observed_at":building.read_at,
            "source_id":"thermometer","processing_steps":[]}
    observed={**common,"evidence_id":"observed","payload":{"signal":"temperature","unit":"K","value":300}}
    reference={**common,"evidence_id":"paired","payload":{"signal":"temperature",
               "measurement_role":"independent_operating_reference","readings":[{"value":300}]}}
    def scoped(future):
        hidden={**common,"evidence_id":"hidden","payload":{"signal":"temperature","future_commands":future}}
        messages=(Message(role="user",content=json.dumps({"stored_evidence_records":[observed,reference,hidden]})),)
        return _scope_messages(messages,frozenset({"thermometer"}),building)
    assert scoped([1,2])==scoped([9,0])
    records=json.loads(scoped([])[0].content)["stored_evidence_records"]
    assert records==[observed]


def test_source_snapshot_and_model_expectation_cannot_change_after_future_arrives():
    from test_benchmark_detection import design, detector, physical_sample
    from test_calibrated_readings import context

    from incident_platform.buildings.reports.incident_context import TimedReading
    from incident_platform.buildings.reports.reading_map import ReadingPath
    base=context()
    run=base.run.model_copy(update={"source":base.run.source.model_copy(update={"building_id":design().building_id}),
                                    "step_seconds":10,"collect_every_seconds":10})
    left,right=detector(),detector()
    for value in (left,right):
        value.bind_run(run)
        for second in range(0,31,10):
            value.inspect(physical_sample(second))
    sample=physical_sample(30)
    room=next(r.entity_id for r in design().spaces if r.thermal is not None)
    paths=tuple(ReadingPath(point=r.point,entity_id=r.entity_id,room_id=room,equipment_ids=(),relation_ids=())
                for r in sample.readings)
    latest=tuple(TimedReading(simulation_second=30,simulated_observed_at=run.observed_at(30).isoformat(),
                             received_at=sample.received_at,reading=r) for r in sample.readings)
    selected=base.model_copy(update={"run":run,"read_at":sample.received_at,
        "through_simulation_second":30,"paths":paths,"latest":latest,"history":latest,
        "observation_basis":"published_controller"})
    before=left.source_result(selected)
    records=left.operating_records(selected)
    left.inspect(physical_sample(40,temperature=310))
    right.inspect(physical_sample(40,temperature=299,airflow=.2,opening=.4))
    assert left.source_result(selected)==right.source_result(selected)==before
    assert left.operating_records(selected)==right.operating_records(selected)==records
    assert all("independent_operating_reference" not in str(r.payload) for r in records)
    with pytest.raises(ValueError,match="matching published"):
        left.source_result(selected.model_copy(update={"run":run.model_copy(update={"run_id":"other_run"})}))


def test_boptest_publishes_applied_controls_under_input_names():
    from types import SimpleNamespace

    from test_benchmark_detection import design

    from incident_platform.buildings.simulation.observations import OperatingQuantity
    from incident_platform.buildings.simulation.operate_building import OperateBuilding
    signals=signal_map()
    sample={"time":0,**{p.point:float(p.normal) for p in signals.inputs},
            **{p.activation_point:False for p in signals.inputs},
            **{p.point:296.0 if p.quantity=="temperature" else .5 for p in signals.measurements}}
    fake=SimpleNamespace(
        initialize=lambda:sample,step_seconds=lambda:10,
        measurements=lambda:{p.point:{"Unit":p.unit} for p in signals.measurements},
        inputs=lambda:{**{p.point:{"Unit":p.unit,"Minimum":p.min,"Maximum":p.max} for p in signals.inputs},
                       **{p.activation_point:{"Unit":None} for p in signals.inputs}},
    )
    service=OperateBuilding(fake,design(),signals)
    observed=service.observation_batch()
    expected={p.point:float(p.normal) for p in signals.inputs if p.quantity in set(OperatingQuantity)}
    assert {p.point:p.value for p in observed.operating}==expected
    assert not any(p.quantity in ("fan_health","cooling_health","temperature_bias") for p in observed.operating)
    assert all(p.applied_at_second==0 for p in observed.operating)


def test_multiple_equipment_changes_are_separate_bounded_and_causal():
    signals=signal_map()
    ports=[next(p for p in signals.inputs if p.quantity==quantity) for quantity in ("fan_health","cooling_health")]
    changes=tuple(EquipmentChange(quantity=p.quantity,entity_id=p.entity_id,target_min=.35 if i==0 else .55,
                 target_max=.45 if i==0 else .65,ramp_seconds=30 if i==0 else 120,mean_wait_seconds=35 if i==0 else 55)
                 for i,p in enumerate(ports))
    generator=StochasticControls(signals,OperatingExperiment(equipment_changes=changes),seed=781,step_seconds=10)
    realized=[]
    for second in range(0,601,10):
        values=generator.at(second);realized.append(values)
        assert all(e["second"]<=second for e in generator.events)
        assert values==generator.at(second)
    starts=[e for e in generator.events if e["kind"]=="fault"]
    assert len(starts)==2 and starts[0]["second"]!=starts[1]["second"]
    assert {e["quantity"] for e in starts}=={"fan_health","cooling_health"}
    for state in generator.equipment:
        assert state.change.target_min<=state.value<=state.change.target_max
        assert float(state.port.min)<=state.value<float(state.port.normal)
        assert any(state.value<float(row.get(state.port.point,1))<1 for row in realized)
    with pytest.raises(ValueError,match="compiled model"):
        StochasticControls(signals,OperatingExperiment(equipment_changes=(changes[0].model_copy(update={"target_min":-1}),)),seed=1,step_seconds=10)


def test_intermittent_sensor_is_causal_independent_of_sampling_and_never_changes_controls():
    from incident_platform.buildings.simulation.stochastic_controls import IntermittentSensor
    signals=signal_map();probe=next(p for p in signals.measurements if p.quantity=="temperature")
    spec=OperatingExperiment(intermittent_sensor=IntermittentSensor(entity_id=probe.entity_id,
        amplitude_min=.9,amplitude_max=2.4))
    fast=StochasticControls(signals,spec,seed=275,step_seconds=5)
    slow=StochasticControls(signals,spec,seed=275,step_seconds=5)
    for second in range(0,301,5):
        raw={"time":second,probe.point:298.15,"independent_probe":298.15}
        sampled=fast.instrument(raw)
        assert sampled["independent_probe"]==298.15
        assert raw[probe.point]==298.15
        assert fast.instrument(raw)==sampled
        assert all(e["second"]<=second for e in fast.events)
        if second%10==0:assert slow.instrument(raw)==sampled
    assert fast.events==slow.events
    assert len(fast.events)>3
    assert any(e["second"]%5 for e in fast.events)
    assert all(5<=e["end_second"]-e["second"]<=20 for e in fast.events)
    assert any(e["amplitude_K"]<0 for e in fast.events) and any(e["amplitude_K"]>0 for e in fast.events)
    assert any(row["sensor_offset_K"]==0 for row in fast.sensor_samples)
    with pytest.raises(ValueError,match="rewind"):
        fast.instrument({"time":295,probe.point:298.15})


def test_instrumented_simulator_only_changes_the_registered_sensor_measurement():
    from types import SimpleNamespace

    from incident_platform.buildings.simulation.stochastic_controls import (
        InstrumentedSimulator,
        IntermittentSensor,
    )
    signals=signal_map();probe=next(p for p in signals.measurements if p.quantity=="temperature")
    controls=StochasticControls(signals,OperatingExperiment(intermittent_sensor=IntermittentSensor(
        entity_id=probe.entity_id,amplitude_min=1,amplitude_max=2)),seed=275,step_seconds=5)
    current=[0]
    def sample():return {"time":current[0],probe.point:298.15,"flow":.23,"command":1}
    def advance(values):
        current[0]+=5
        assert values=={"command":1}
        return sample()
    plant=SimpleNamespace(initialize=sample,advance=advance,step_seconds=lambda:5,measurements=dict,inputs=dict)
    simulated=InstrumentedSimulator(plant,controls)
    assert simulated.initialize()==sample()
    outputs=[simulated.advance({"command":1}) for _ in range(60)]
    assert any(row[probe.point]!=298.15 for row in outputs)
    assert all(row["flow"]==.23 and row["command"]==1 for row in outputs)
