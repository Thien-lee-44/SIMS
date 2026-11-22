"""Actual failure/retry lineage through the common owned lifecycle, no model calls."""

import asyncio

import pytest
from test_neutral_benchmark import raw_environment, selected_config

from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.port import ProviderError


def retry_config():
    config, _ = selected_config()
    document = config.model_dump(mode="json")
    document["common_factors"]["inference"]["retry"].update(max_attempts=2, retry_on=["provider_error"])
    config = ExperimentConfigV6.model_validate(document)
    return ExperimentConfigV6.model_validate(config.model_copy(update={"config_hash": config_hash_v6(config),
        "shared_factors_fingerprint": shared_hash_v6(config)}))


async def test_actual_provider_failure_then_invalid_payload_keeps_both_attempts_and_retry(tmp_path):
    config = retry_config()
    adapter = FakeInferenceAdapter([FakeReply(error=ProviderError(provider_code="synthetic-unavailable")),
                                    FakeReply(completion_text="not a semantic payload")])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="failure-owner")
    completed = await owner.execute()
    first, second = completed.verified.attempts
    assert [attempt.record.failure_class for attempt in (first, second)] == ["provider_error", "invalid_output"]
    assert second.record.retry_of_run_id == first.record.run_id
    assert first.record.run_id != second.record.run_id
    assert len(adapter.received) == 2 and not completed.verified.manifest.missing_or_unexecuted
    assert all(attempt.execution.acceptance is None and not attempt.terminal_actions for attempt in (first, second))
    assert completed.verified.manifest.total_attempt_usage.llm_calls.value == 2
    assert (await owner.execute()).manifest_sha256 == completed.manifest_sha256
    assert len(adapter.received) == 2


async def test_released_archive_redacts_provider_exception_message(tmp_path):
    config, _ = selected_config()
    secret = "credential-and-input-must-not-enter-export"
    adapter = FakeInferenceAdapter([FakeReply(error=RuntimeError(secret))])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(
        plan,
        environment,
        authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles",
        owner_id="redaction-owner",
    )

    completed = await owner.execute()
    attempt, = completed.verified.attempts
    result = attempt.execution.calls[-1]
    assert attempt.record.failure_class == "provider_error"
    assert result.error is not None
    assert result.error.error_type == "RuntimeError"
    assert result.error.provider_code is None
    assert secret.encode() not in b"\n".join(completed.verified.content.values())
    assert len(adapter.received) == 1


async def test_actual_provider_cancellation_retains_original_call_without_terminal_or_redispatch(tmp_path):
    config, _ = selected_config()
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="cancelled-owner")
    task = asyncio.create_task(owner.execute())
    await asyncio.wait_for(adapter.call_started(0).wait(), 10)
    from incident_platform.experiments.paired_execution import UncertainExecutionError
    with pytest.raises(UncertainExecutionError, match="active execution"):
        await owner.execute()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    retained = await owner.inspect()
    assert retained is not None
    assert retained.verified.manifest.in_flight is None
    assert len(retained.verified.attempts) == 1
    assert len(adapter.received) == 1
    attempt, = retained.verified.attempts
    assert attempt.record.failure_class == "cancelled"
    assert attempt.execution.calls[-1].status == "cancelled"
    assert attempt.execution.acceptance is None and not attempt.terminal_actions
    assert (await owner.execute()).manifest_sha256 == retained.manifest_sha256
    assert len(adapter.received) == 1


async def test_actual_rejected_provider_response_is_not_a_runner_error(tmp_path):
    config, _ = selected_config()
    adapter = FakeInferenceAdapter([FakeReply(completion_text="unused",
        resolved_model=config.common_factors.model.model_copy(update={"provider": "different-provider"}))])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="response-owner")
    outcome = await owner.execute()
    attempt, = outcome.verified.attempts
    assert attempt.record.failure_class == "inference_rejected"
    assert attempt.execution.calls[-1].status == "rejected" and attempt.execution.calls[-1].adapter_invoked
    assert attempt.execution.acceptance is None and len(adapter.received) == 1


async def test_cancelled_trace_cannot_invent_usage_but_may_omit_observation(tmp_path):
    from dataclasses import replace

    from incident_platform.experiments.benchmark_observations import check_benchmark_observations
    from incident_platform.experiments.export import ExportIntegrityError
    from incident_platform.inference.model import Measurement
    from incident_platform.tracing.inference import _observation, _request_observation
    from incident_platform.tracing.model import FinishedEvent, LlmResult, UnavailableResult

    config, _ = selected_config()
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    environment, _ = raw_environment(config, adapter)
    owner = OwnedBenchmarkProducer(FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,)),
        environment, authority_directory=tmp_path / "authority", bundle_directory=tmp_path / "bundles", owner_id="cancel-owner")
    task = asyncio.create_task(owner.execute())
    await asyncio.wait_for(adapter.call_started(0).wait(), 10)
    from incident_platform.experiments.paired_execution import UncertainExecutionError
    with pytest.raises(UncertainExecutionError, match="active execution"):
        await owner.execute()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    attempt, = owner._log.attempts
    captured, = attempt.execution.call_prefix
    assert captured.result.status == "cancelled"
    check_benchmark_observations(config, attempt)
    ending = next(event for event in attempt.action_trace.events if isinstance(event, FinishedEvent))
    actual = _observation(captured.result, captured.request, _request_observation(captured.request, captured.scope)).result
    assert isinstance(actual, LlmResult)

    def with_result(result, status="cancelled"):
        replacement = ending.model_copy(update={"details": ending.details.model_copy(update={"result": result, "status": status})})
        return replace(attempt, action_trace=attempt.action_trace.model_copy(update={"events": tuple(
            replacement if event is ending else event for event in attempt.action_trace.events)}))

    check_benchmark_observations(config, with_result(actual))
    check_benchmark_observations(config, with_result(UnavailableResult(kind="llm_call", observation="unavailable", reason="cancelled")))
    check_benchmark_observations(config, replace(attempt, action_trace=attempt.action_trace.model_copy(update={
        "events": tuple(event for event in attempt.action_trace.events if event is not ending)})))
    for field in ("input_tokens", "output_tokens", "provider_latency_ms"):
        invented = actual.model_copy(update={"inference": actual.inference.model_copy(update={"usage":
            actual.inference.usage.model_copy(update={field: Measurement.reported(999)})})})
        with pytest.raises(ExportIntegrityError, match="measurements"):
            check_benchmark_observations(config, with_result(invented))
    with pytest.raises(ExportIntegrityError, match="metadata"):
        check_benchmark_observations(config, with_result(actual.model_copy(update={"inference":
            actual.inference.model_copy(update={"resolved_model": captured.request.model})})))
    with pytest.raises(ExportIntegrityError, match="status"):
        check_benchmark_observations(config, with_result(actual, "error"))
    with pytest.raises(ExportIntegrityError, match="reason"):
        check_benchmark_observations(config, with_result(UnavailableResult(kind="llm_call", observation="unavailable", reason="operation-error")))
    # Public importer must reject the same contradiction even when the byte
    # inventory accurately describes the altered (non-authoritative) trace.
    import json
    from hashlib import sha256

    from incident_platform.experiments.benchmark_archive import inspect_benchmark, write_benchmark
    from incident_platform.experiments.export import MANIFEST_PATH
    directory = tmp_path / "cancelled-import"
    source = lambda _: attempt.planned_scenario
    await write_benchmark(directory,
        plan=FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,)),
        attempts=(with_result(actual),), source=source, export_id="cancelled-original",
        created_at="2026-01-01T00:00:00.000000Z")
    trace_path = attempt.record.artifact_refs.trace
    document = json.loads((directory / trace_path).read_bytes())
    event = next(item for item in document["events"] if item["event_id"] == ending.event_id)
    event["details"]["result"]["inference"]["usage"]["input_tokens"] = Measurement.reported(999).model_dump(mode="json")
    data = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    (directory / trace_path).write_bytes(data)
    manifest = json.loads((directory / MANIFEST_PATH).read_bytes())
    next(item for item in manifest["artifact_index"] if item["path"] == trace_path)["sha256"] = sha256(data).hexdigest()
    (directory / MANIFEST_PATH).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ExportIntegrityError, match="measurements"):
        await inspect_benchmark(directory, source=source)
    assert len(adapter.received) == 1


@pytest.mark.parametrize("fault", ["missing-state-owner", "foreign-reservation"])
async def test_invalid_installed_attempt_rejects_before_scenario_or_dispatch(fault):
    from incident_platform.experiments.batch import BatchPreflightError
    from incident_platform.experiments.benchmark_runner import (
        BenchmarkAttemptLog,
        run_benchmark_attempt,
    )
    from incident_platform.experiments.paired_execution import _unknown_usage
    from incident_platform.experiments.paired_plan import ReservedAttempt

    config, _ = selected_config("B2" if fault == "missing-state-owner" else "B1")
    adapter = FakeInferenceAdapter([])
    environment, _ = raw_environment(config, adapter)
    reservation = ReservedAttempt(run_id="not-started", trace_id="not-started-trace",
        config_id=config.config_id if fault == "missing-state-owner" else "different", retry_of_run_id=None,
        usage=_unknown_usage())
    async def forbidden(*args):
        raise AssertionError("preflight failure must not publish or enter terminal service")
    with pytest.raises(BatchPreflightError):
        await run_benchmark_attempt(config, environment, BenchmarkAttemptLog(), reservation=reservation,
            publish=forbidden, terminal=forbidden)
    assert not adapter.received
