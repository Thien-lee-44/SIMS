"""Immutable prefix rules over actual port observations, no imported authority."""

import pytest
from test_action_trace_runtime import scope
from test_benchmark_checkpoint import execution
from test_inference_port import make_request
from test_owned_common_calls import current, owner

from incident_platform.experiments.benchmark_checkpoint import pending_progress
from incident_platform.experiments.benchmark_plan import PendingBenchmarkAttempt
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.inference import FakeInferenceAdapter, FakeReply


@pytest.fixture
async def prefix():
    observed = []
    async def publish(value):
        observed.append(value)
    request = make_request()
    calls = owner(FakeInferenceAdapter([FakeReply(completion_text="original")]), publish)
    await calls.invoke(request, scope=scope(), verify_current=current)
    reservation = ReservedAttempt(run_id=request.context.run_id, trace_id=request.context.trace_id,
        config_id="config", retry_of_run_id=None, usage=_unknown_usage())
    pending = PendingBenchmarkAttempt(reservation=reservation, execution=execution(request, observed[0]),
        action_trace=None, ingestion_trace=None, recovery=None, inputs={"original": "bytes"}, terminal_actions=())
    complete = pending.model_copy(update={"execution": execution(request, observed[1])})
    return pending, complete


@pytest.mark.parametrize("change", ["reservation", "input", "missing-execution", "identity", "scenario-type", "removed-call", "request", "scope", "result", "unknown-bypass", "new-observed-call", "multiple-new-calls", "imported-observation"])
def test_pending_prefix_rejects_each_non_append_only_change(prefix, change):
    pending, complete = prefix
    old, new = complete, complete
    actual = complete.execution.call_prefix[0]
    if change == "reservation":
        new = complete.model_copy(update={"reservation": complete.reservation.model_copy(update={"run_id": "other"})})
    elif change == "input":
        new = complete.model_copy(update={"inputs": {"original": "replacement"}})
    elif change == "missing-execution":
        new = complete.model_copy(update={"execution": None})
    elif change == "identity":
        new = complete.model_copy(update={"execution": complete.execution.model_copy(update={"incident_id": "other"})})
    elif change == "scenario-type":
        old = complete.model_copy(update={"execution": complete.execution.model_copy(update={"scenario_run": {"value": True}})})
        new = complete.model_copy(update={"execution": complete.execution.model_copy(update={"scenario_run": {"value": 1}})})
    elif change == "imported-observation":
        old = pending.model_copy(update={"execution": None})
    else:
        if change == "removed-call":
            calls = ()
        elif change == "request":
            calls = (actual.model_copy(update={"request": actual.request.model_copy(update={"timeout_ms": actual.request.timeout_ms + 1})}),)
        elif change == "scope":
            calls = (actual.model_copy(update={"scope": actual.scope.model_copy(update={"parent_action_id": "other"})}),)
        elif change == "result":
            calls = (actual.model_copy(update={"result": actual.result.model_copy(update={"completion_text": "replacement"})}),)
        elif change == "unknown-bypass":
            old = pending
            calls = (pending.execution.call_prefix[0], actual)
        elif change == "multiple-new-calls":
            calls = (*complete.execution.call_prefix, actual.model_copy(update={"result": None}), actual.model_copy(update={"result": None}))
        else:
            calls = (*complete.execution.call_prefix, actual)
        new = complete.model_copy(update={"execution": complete.execution.model_copy(update={"call_prefix": calls})})
    with pytest.raises(CheckpointConflictError):
        pending_progress(old, new)


def test_original_reservation_then_observation_is_allowed(prefix):
    pending, complete = prefix
    pending_progress(pending, complete)
    pending_progress(complete, complete)
