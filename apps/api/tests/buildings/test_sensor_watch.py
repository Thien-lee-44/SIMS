"""Temporal review policy tests, independent of the recorded live excursion timings."""
import pytest

from incident_platform.buildings.analysis.sensor_watch import SensorWatch


@pytest.mark.parametrize("cadence", [2,5,10,15])
@pytest.mark.parametrize("duration", [6,17,35,55])
def test_one_short_pulse_remains_watched_not_multiple_episodes(cadence,duration):
    watch=SensorWatch(review_seconds=120,max_gap_seconds=60)
    for second in range(7,7+duration,cadence):watch.observe(second,"disagreement")
    watch.observe(7+duration+cadence,"agreement")
    assert watch.episodes==1 and not watch.confirmed
    assert watch.first==7 and watch.evidence_seconds[0]==7


@pytest.mark.parametrize("cadence", [2,5,10,15])
def test_recovery_then_recurrence_and_sustained_evidence(cadence):
    watch=SensorWatch(120,60)
    for second in range(13,42,cadence):watch.observe(second,"disagreement")
    watch.observe(60,"agreement")
    watch.observe(97,"disagreement")
    assert watch.confirmed and watch.episodes==2 and watch.evidence_seconds==[13,60,97]
    sustained=SensorWatch(120,60)
    for second in range(0,181,cadence):sustained.observe(second,"disagreement")
    assert sustained.confirmed and sustained.episodes==1


def test_missing_samples_never_manufacture_recovery_or_sustained_evidence():
    watch=SensorWatch(120,60)
    watch.observe(0,"disagreement");watch.observe(60,None);watch.observe(140,"disagreement")
    assert not watch.confirmed and watch.episodes==1


@pytest.mark.parametrize("amplitude", [-2.3,-0.9,0.9,2.3])
def test_selected_pair_uses_existing_noise_likelihood_not_trial_label(amplitude):
    from incident_platform.buildings.analysis.adaptive_observation import Action, Search, Settings
    from incident_platform.buildings.analysis.thermal_observation import OperatingChange, Room
    room=Room(600000,100,500,0.2,15,30,25)
    search=Search(room,Settings(step=5),(0,1,2))
    search.publish_context(0,OperatingChange(0,1,1,30),(25,25,0.2),(25,25,0.2))
    search.update(Action(0,(0,1)),(25+amplitude,25))
    assert search.current_pair_state(0)=="disagreement"
    assert search.current_pair_state(5) is None


def test_small_correlated_pair_variation_is_not_sensor_disagreement():
    from incident_platform.buildings.analysis.adaptive_observation import Action, Search, Settings
    from incident_platform.buildings.analysis.thermal_observation import OperatingChange, Room
    search=Search(Room(600000,100,500,0.2,15,30,25),Settings(step=5),(0,1,2))
    search.publish_context(0,OperatingChange(0,1,1,30),(25,25,0.2),(25,25,0.2))
    search.update(Action(0,(0,1)),(25.04,25.02))
    assert search.current_pair_state(0)=="agreement"


def test_strong_isolated_disagreement_is_retained_without_incident():
    from pathlib import Path

    from incident_platform.buildings.analysis.observation_detection import ObservationDetector
    from incident_platform.buildings.design.modelica import generate_model
    from incident_platform.buildings.design.spec import load_building_spec
    from incident_platform.buildings.simulation.observations import (
        ObservationBatch,
        OperatingQuantity,
        OperatingReading,
        PointReading,
        ReadingKind,
    )
    from incident_platform.buildings.simulation.signal_map import SignalMap
    root=Path(__file__).resolve().parents[4]
    design=load_building_spec((root/'simulation/ho_chi_minh_city_public_office/building.json').read_bytes())
    signals=SignalMap.model_validate_json(generate_model(design,use_operating_inputs=True)['signal_map.json'])
    outlets={item.entity_id:item for item in design.equipment if item.kind=='air_outlet'}
    sensors={item.entity_id:item for item in design.sensors}
    detector=ObservationDetector(design=design,signals=signals,step_seconds=5)
    batches=[]
    for second in (0,5,10,15,20):
        readings=[]
        for point in signals.measurements:
            value=298.15 if point.quantity=='temperature' else outlets[sensors[point.entity_id].outlet_id].rated_airflow_kg_s
            if point.entity_id=='permit_office_temperature_sensor' and second==10:value+=1.8
            readings.append(PointReading(point=point.point,entity_id=point.entity_id,kind=ReadingKind(point.quantity),value=value,unit=point.unit))
        batch=ObservationBatch(simulation_second=second,received_at=f"2026-12-01T01:00:{second:02d}Z",readings=tuple(readings),operating=tuple(
            OperatingReading(entity_id=p.entity_id,point=p.point,quantity=OperatingQuantity(p.quantity),unit=p.unit,value=p.normal,applied_at_second=max(0,second-5))
            for p in signals.inputs if p.quantity in set(OperatingQuantity)))
        batches.append(batch)
        found=detector.inspect(batch)
        assert not found
    watch=detector.assessments['permit_office']['sensor_watch']
    assert watch and watch['first_second']==10 and not watch['confirmed']
    assert 10 in [batch.simulation_second for batch in detector.watch_history(batches[-1])]
