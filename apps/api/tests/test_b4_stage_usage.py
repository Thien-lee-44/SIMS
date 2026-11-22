"""Stage-level original-owner metric projection with unavailable-value boundaries.

These are scripted structural fixtures, not executed performance results.
"""

from types import SimpleNamespace

import pytest

from incident_platform.experiments import b4_stage_usage as stage_usage
from incident_platform.experiments.records import CostMeasurement
from incident_platform.inference.model import Measurement


class Reserved:
    pass


class Observed:
    pass


def _observation(monkeypatch, *, retained: bool, settled: bool):
    monkeypatch.setattr(stage_usage, "SourceToolReserved", Reserved)
    monkeypatch.setattr(stage_usage, "SourceToolObserved", Observed)
    zero = Measurement.reported(0)
    unavailable = Measurement.unavailable("child-history-not-supplied")
    episode = SimpleNamespace(
        decision_id="route-one", child_execution_id="child-one",
        role_id="planning", outcome="completed" if retained else None,
        child_history_available=retained,
        agent_calls=1 if retained else None,
        provider_calls=1 if retained else None,
        handler_calls=1 if retained and settled else None,
        input_tokens=zero if retained else unavailable,
        output_tokens=zero if retained else unavailable,
        provider_latency_ms=zero if retained else unavailable,
        provider_cost=CostMeasurement.unavailable("cost-unreported"),
    )
    events = [SimpleNamespace(observation=Reserved())]
    if settled:
        events.append(SimpleNamespace(observation=Observed()))
    children = (
        (SimpleNamespace(
            execution=SimpleNamespace(execution_id="child-one"),
            events=tuple(events),
        ),)
        if retained else ()
    )
    observation = SimpleNamespace(
        audit=SimpleNamespace(
            routing=SimpleNamespace(episodes=(episode,)),
        ),
        result=SimpleNamespace(
            snapshot=SimpleNamespace(
                history=SimpleNamespace(
                    verification_result=None,
                    verification_started=False,
                    verification_request=None,
                ),
            ),
        ),
        child_histories=children,
        action_inventory=SimpleNamespace(
            missing_child_histories=() if retained else ("child-one",),
            source_tool_observations=1 if settled and retained else 0,
        ),
    )
    monkeypatch.setattr(
        stage_usage, "inspect_b4_common_usage",
        lambda _observation: SimpleNamespace(
            run_id="run-one", parent_trace_id="trace-one",
            usage=SimpleNamespace(llm_calls=zero),
        ),
    )
    return observation


@pytest.mark.parametrize(
    ("retained", "settled", "tool_calls"),
    [(False, False, None), (True, False, None), (True, True, 1)],
)
def test_stage_metrics_preserve_missing_or_unfinished_tool_count(
    monkeypatch, retained, settled, tool_calls,
) -> None:
    original = _observation(monkeypatch, retained=retained, settled=settled)
    inventory = stage_usage.inspect_b4_stage_usage(original)
    assert inventory.publication_status == "engineering_only"
    assert len(inventory.stages) == 2
    child, verifier = inventory.stages
    assert child.origin == "child"
    assert child.usage.tool_calls.value == tool_calls
    if tool_calls is None:
        assert child.usage.tool_calls.reason is not None
    assert verifier.origin == "verifier"
    assert verifier.outcome == "not_started"
    assert verifier.usage.llm_calls.value == 0
    assert inventory.run_id == "run-one"


def test_per_stage_view_refuses_forged_child_availability(monkeypatch) -> None:
    original = _observation(monkeypatch, retained=True, settled=True)
    original.audit.routing.episodes[0].child_history_available = False
    with pytest.raises(ValueError, match="availability differs"):
        stage_usage.inspect_b4_stage_usage(original)
