"""Immutable prefix rules over actual port observations, no imported authority."""

import pytest
from test_action_trace_runtime import scope
from test_batch_checkpoint_recovery import execution
from test_inference_port import make_request
from test_recorded_model_calls import current, make_call_runner

from incident_platform.experiments.inputs.benchmark_plan import UnfinishedBenchmarkAttempt
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.paired_execution import _unknown_usage
from incident_platform.experiments.storage.benchmark_checkpoints import check_attempt_progress
from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
from incident_platform.inference import FakeInferenceAdapter, FakeReply


@pytest.fixture
async def prefix():
    observed = []
    async def publish(value):
        observed.append(value)
    request = make_request()
    calls = make_call_runner(FakeInferenceAdapter([FakeReply(completion_text="original")]), publish)
    await calls.invoke(request, scope=scope(), verify_current=current)
    reservation = ReservedAttempt(run_id=request.context.run_id, trace_id=request.context.trace_id,
        config_id="config", retry_of_run_id=None, usage=_unknown_usage())
    unfinished_attempt = UnfinishedBenchmarkAttempt(reservation=reservation, execution=execution(request, observed[0]),
        action_trace=None, ingestion_trace=None, recovery=None, inputs={"original": "bytes"}, finish_attempts=())
    complete = unfinished_attempt.model_copy(update={"execution": execution(request, observed[1])})
    return unfinished_attempt, complete


@pytest.mark.parametrize("change", ["reservation", "input", "missing-execution", "identity", "scenario-type", "removed-call", "request", "scope", "result", "unknown-bypass", "new-observed-call", "multiple-new-calls", "imported-observation"])
def test_unfinished_call_history_accepts_only_added_records(prefix, change):
    unfinished_attempt, complete = prefix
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
        old = unfinished_attempt.model_copy(update={"execution": None})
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
            old = unfinished_attempt
            calls = (unfinished_attempt.execution.call_prefix[0], actual)
        elif change == "multiple-new-calls":
            calls = (*complete.execution.call_prefix, actual.model_copy(update={"result": None}), actual.model_copy(update={"result": None}))
        else:
            calls = (*complete.execution.call_prefix, actual)
        new = complete.model_copy(update={"execution": complete.execution.model_copy(update={"call_prefix": calls})})
    with pytest.raises(CheckpointConflictError):
        check_attempt_progress(old, new)


def test_original_reservation_then_observation_is_allowed(prefix):
    unfinished_attempt, complete = prefix
    check_attempt_progress(unfinished_attempt, complete)
    check_attempt_progress(complete, complete)
