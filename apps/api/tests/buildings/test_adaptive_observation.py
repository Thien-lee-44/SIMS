import numpy as np
import pytest

from incident_platform.buildings.analysis.adaptive_observation import Action, Search, Settings
from incident_platform.buildings.analysis.thermal_observation import (
    Cause,
    Hypothesis,
    OperatingChange,
    Room,
    trajectory,
)


def test_duplicate_sample_and_future_time_are_rejected():
    search=Search(Room(440000,80,1500,0.35,15,32,24),Settings(quadrature_samples=2))
    publish(search, 60)
    search.update(Action(60,(0,)),(24.0,))
    with pytest.raises(ValueError,match="twice"):
        search.update(Action(60,(0,)),(24.0,))
    with pytest.raises(ValueError,match="window"):
        search.update(Action(1860,(1,)),(24.0,))


def test_shared_room_and_persistent_sensor_errors_are_not_independent():
    search=Search(Room(440000,80,1500,0.35,15,32,24),Settings(quadrature_samples=2))
    covariance=search.covariance([(60,0),(60,1),(1800,0)])
    assert covariance[0,1]>0
    assert covariance[0,2]>=search.settings.temperature_sensor_sigma**2*0.4
    # Averaging repeated samples cannot remove the persistent offset variance.
    many=search.covariance([(60*i,0) for i in range(30)])
    assert many.sum()/900>search.settings.temperature_sensor_sigma**2*0.4


def test_missing_observations_do_not_become_normal():
    search=Search(Room(440000,80,1500,0.35,15,32,24),Settings(quadrature_samples=2))
    publish(search, 60)
    search.update(Action(60,(0,1,2)),(None,None,None))
    assert search.decision()["incident"]=="missing_evidence"


def test_candidate_selection_cannot_access_scenario_truth_or_unread_values():
    search=Search(Room(440000,80,1500,0.35,15,32,24),Settings(quadrature_samples=2))
    publish(search, 0)
    first=search.choose()
    other=Search(Room(440000,80,1500,0.35,15,32,24),Settings(quadrature_samples=2))
    publish(other, 0)
    assert other.choose()==first
    assert not hasattr(search,"truth")
    assert not hasattr(search,"trace")


def test_commanded_flow_changes_healthy_temperature_and_airflow():
    room=Room(440000,80,1500,0.35,15,32,24)
    healthy=Hypothesis(Cause.HEALTHY,0,1,room)
    commanded=trajectory(healthy,(OperatingChange(120,0.4,0.3),),(0,120,600))
    assert commanded[1,2]==pytest.approx(0.14)
    assert commanded[2,2]==pytest.approx(0.14)
    assert commanded[2,0]==commanded[2,1]


def test_equivalent_fan_and_unreported_outlet_restriction_share_observations():
    room=Room(440000,80,1500,0.35,15,32,24)
    fan=trajectory(Hypothesis(Cause.FLOW,120,0.4,room),(),(0,120,300,600))
    outlet=trajectory(Hypothesis(Cause.HEALTHY,0,1,room),(OperatingChange(120,0.4,1),),(0,120,300,600))
    np.testing.assert_allclose(fan,outlet)


def test_reference_sensor_rejects_a_single_channel_bias_as_physical_heat():
    room=Room(440000,80,1500,0.35,15,32,24)
    values=trajectory(Hypothesis(Cause.BIAS_A,120,4,room),(),(0,120,300))
    assert values[-1,0]-values[-1,1]==pytest.approx(4)
    heated=trajectory(Hypothesis(Cause.COOLING,120,0.25,room),(),(0,120,300))
    assert heated[-1,0]==heated[-1,1]


def test_nonexistent_second_sensor_has_no_latent_bias_hypothesis():
    search=Search(Room(440000,80,1500,0.35,15,32,24),Settings(quadrature_samples=2),available_channels=(0,2))
    assert all(h.cause != Cause.BIAS_B for h in search.hypotheses)
    publish(search, 0)
    assert 1 not in search.choose().channels


def test_repeated_persistent_bias_is_not_a_physical_heating_vote():
    room = Room(440000, 80, 1500, 0.35, 15, 32, 24)
    settings = Settings(horizon=600, quadrature_samples=2)
    search = Search(room, settings)
    times = (120, 240, 360, 480)
    healthy = trajectory(Hypothesis(Cause.HEALTHY, 0, 1, room), (), times)
    for second, values in zip(times, healthy, strict=True):
        publish(search, second)
        search.update(Action(second, (0,)), (float(values[0] + 2),))
    search.update(Action(480, (1, 2)), (float(healthy[-1, 1]), float(healthy[-1, 2])))
    probabilities = search.probabilities(search.posterior)
    assert probabilities[Cause.BIAS_A] > probabilities[Cause.COOLING] + probabilities[Cause.LOAD]
    assert search.decision()['source_class'] == Cause.BIAS_A


def publish(search, through):
    room = search.room
    step = search.settings.step
    first = 0 if search.current_second < 0 else search.current_second + step
    for second in range(first, through+1, step):
        values = trajectory(Hypothesis(Cause.HEALTHY,0,1,room),(),(second,second+step))
        search.publish_context(second,OperatingChange(second,1,1,room.outside),tuple(values[0]),tuple(values[1]))
