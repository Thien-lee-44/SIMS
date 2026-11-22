"""Synthetic completion ordering; these records grant no execution authority."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_observed_native_archive import failed_attempt
from test_observed_native_trace import observed_trace
from test_observed_scenario_serialization import scenario

from incident_platform.experiments.observed_campaign_checkpoint import pending_progress
from incident_platform.experiments.observed_campaign_runner import (
    ObservedCampaignPendingError,
    OwnedObservedCampaignProducer,
)
from incident_platform.experiments.observed_native_archive import (
    ObservedPendingAttempt,
    observed_usage,
)
from incident_platform.experiments.observed_native_hash import ObservedSharedHashV8
from incident_platform.experiments.observed_native_records import ObservedNativeRun
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.tools.model import ToolExecution


@pytest.mark.parametrize("unresolved", [False, True])
async def test_final_observations_are_committed_before_completion_marker(unresolved):
    trace = observed_trace()
    shared = trace.config.config_hash.model_dump(mode="json")
    shared["projection_id"] = "shared-factors-observed-r1"
    config = SimpleNamespace(config_id=trace.config.config_id, config_hash=trace.config.config_hash,
        shared_factors_fingerprint=ObservedSharedHashV8.model_validate(shared),
        suite_id="completion-unit", batch_id="completion-unit", configuration="B1",
        dt_condition="on", repetition_index=1, common_factors=SimpleNamespace(trace_limits=trace.limits))
    before = failed_attempt(config, scenario())
    record = before.record
    pending = ObservedPendingAttempt(reservation=ReservedAttempt(run_id=record.run_id,
        trace_id=record.trace_id, config_id=record.config_id, retry_of_run_id=None, usage=record.usage),
        incident_id=record.incident_id, ingestion_trace_id=record.ingestion_trace_id,
        execution_id="completion-unit-execution", reference_b3_run_id=None, started_at=record.started_at,
        scenario=before.scenario, stage="reasoning", initial_snapshot_id=None, current_basis=None,
        execution=before.execution, action_trace=before.action_trace, ingestion_trace=before.ingestion_trace,
        inputs={}, journals={}, terminal_artifacts={}, completed_attempt=None)
    tool = ToolExecution("final-failed-tool", "timeout" if unresolved else "rejected", None,
                         "TIMEOUT" if unresolved else "NOT_ALLOWED", unresolved)
    completed = replace(before, tools=(tool,), inputs={"original-input": b"original bytes"},
        record=ObservedNativeRun.model_validate(record.model_copy(update={
            "usage": observed_usage((), (tool,)),
            "execution_status": "unresolved" if unresolved else "failed",
        })))
    producer = object.__new__(OwnedObservedCampaignProducer)
    producer.head = SimpleNamespace(verified=SimpleNamespace(
        manifest=SimpleNamespace(in_flight=pending), attempts=()))
    published = []

    async def publish(value, attempts=None):
        previous = producer.head.verified.manifest.in_flight
        if value is not None:
            pending_progress(previous, value)
            assert value.reservation.usage == observed_usage(value.execution.call_prefix,
                tuple(item.restored() for item in value.execution.tools))
            if value.completed_attempt is not None:
                # Completion must be supported by the earlier committed prefix,
                # never by observations first appearing in its own publication.
                assert value.completed_attempt.execution == previous.execution
                assert value.completed_attempt.inputs == previous.inputs
            producer.head = SimpleNamespace(verified=SimpleNamespace(
                manifest=SimpleNamespace(in_flight=value), attempts=()))
        else:
            assert previous.completed_attempt is not None
            assert attempts == (completed,)
        published.append(value)

    producer._publish = publish
    if unresolved:
        with pytest.raises(ObservedCampaignPendingError, match="remains unresolved"):
            await producer._complete(completed)
        with pytest.raises(ObservedCampaignPendingError, match="unresolved external effects"):
            await producer._resume_pending()
    else:
        await producer._complete(completed)
    assert published[0].completed_attempt is None
    assert published[0].execution.tools[0].status == tool.status
    assert published[0].reservation == pending.reservation.model_copy(update={"usage": completed.record.usage})
    assert published[0].current_basis == pending.current_basis
    assert published[1].completed_attempt.restored() == completed
    assert len(published) == (2 if unresolved else 3)
