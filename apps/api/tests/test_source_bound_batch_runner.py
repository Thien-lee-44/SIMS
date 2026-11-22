"""Fake-backed B1/B2 execution via the common runner; no empirical comparison claim."""

import asyncio
import dataclasses
import json

import pytest
from pydantic import ValidationError
from state_fixtures import initial_state
from test_b1_pilot_runner import (
    CATALOG,
    ORIGIN,
    PROMPT,
    SCENARIO_IDS,
    StubValidator,
    environment,
    make_plan,
)
from test_paired_batch_planning import make_v2_plan

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.batch import BatchPreflightError, PlannedInstance
from incident_platform.experiments.paired_identities import (
    configure_input_v3,
    shared_factors_v3,
    verify_identities_v3,
)
from incident_platform.experiments.paired_records import (
    B2ConfigurationSpecific,
    ExperimentConfigV3,
    InitialStateDeclarations,
    dump_experiment_config_v3,
    dump_run_record_v3,
    load_experiment_config_v3_json,
    load_run_record_v3_json,
    parse_experiment_config_v3,
    parse_run_record_v3,
)
from incident_platform.experiments.paired_runner import InMemoryAttemptLogV3, run_attempt_v3
from incident_platform.experiments.pilot_batch import plan_configs_v2
from incident_platform.experiments.pilot_records import (
    parse_experiment_config_v2,
    parse_run_record_v2,
)
from incident_platform.experiments.records import ConfigurationSpecific, RetryPolicy
from incident_platform.experiments.runner import OutputCheck
from incident_platform.inference import FakeInferenceAdapter, FakeReply, ProviderError
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.replay import replay_state_deltas
from incident_platform.tracing.errors import TraceValidationError
from incident_platform.tracing.loader import (
    dump_trace_record_v3,
    load_trace_record_v3_json,
    parse_trace_record_v2,
)
from incident_platform.tracing.model import (
    FinishedEvent,
    LlmOperation,
    NotCommitted,
    StartedEvent,
    StateBasis,
    StateOperation,
    StateResult,
    TraceLimits,
)

CAPTURE_ACTIONS = 1 + max(len(generate_variant(seed.base, variant).instance.events)
                          for seed in CATALOG.seeds for variant in EVIDENCE_VARIANTS)
TRACE_LIMITS = TraceLimits(
    max_actions=CAPTURE_ACTIONS,
    max_events=2 * CAPTURE_ACTIONS,
    max_total_bytes=2 * CAPTURE_ACTIONS * 40_000,
    max_event_bytes=40_000,
    max_diagnostics_per_action=4,
    max_source_links_per_action=4,
    max_parent_depth=4,
)
RETRY = RetryPolicy(policy_version="b2-fake-retry-r1", max_attempts=2, retry_on=("provider_error",))


def declarations() -> InitialStateDeclarations:
    state = initial_state()
    return InitialStateDeclarations.model_validate(
        {name: getattr(state, name) for name in InitialStateDeclarations.model_fields}
    )


def configuration(
    flag: str = "B2",
    variant: EvidenceVariant = "clean",
    scenario_id: str = SCENARIO_IDS[0],
    *,
    retry: RetryPolicy | None = None,
    timeout_ms: int = 5_000,
) -> ExperimentConfigV3:
    plan = make_v2_plan(
        instances=(
            PlannedInstance(
                scenario_id=scenario_id,
                scenario_version="r2",
                evidence_variant=variant,
            ),
        )
    )
    common = make_plan(
        retry=retry or make_plan().common_factors.inference.retry, timeout_ms=timeout_ms
    ).common_factors.model_dump(mode="python")
    common["replay"] = plan.common_factors.replay.model_dump(mode="python")
    plan = type(plan).model_validate({**plan.model_dump(mode="python"), "common_factors": common})
    old = plan_configs_v2(plan, CATALOG)[0]
    seed = CATALOG.find(scenario_id, "r2")
    assert seed is not None
    source = generate_variant(seed.base, variant).instance
    specific = (
        B2ConfigurationSpecific(
            reasoning_input="canonical_incident_state",
            projection_version="b2-current-state-evidence-r1",
            agent="b2-single-agent",
            orchestration="single_agent",
            prompt=PROMPT.prompt,
            initial_state_declarations=declarations(),
        )
        if flag == "B2"
        else ConfigurationSpecific(
            reasoning_input="normalized_evidence_sequence",
            agent="b1-single-agent",
            orchestration="single_agent",
            prompt=PROMPT.prompt,
        )
    )
    before = old.model_dump(mode="json", exclude_unset=True)
    fresh = configure_input_v3(old, source, specific)
    assert old.model_dump(mode="json", exclude_unset=True) == before
    assert fresh.shared_factors_fingerprint == old.shared_factors_fingerprint
    return fresh


@pytest.mark.parametrize("flag", ["B1", "B2"])
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
async def test_same_runner_flag_executes_all_twelve_current_dev_instances(
    flag: str, scenario_id: str, variant: EvidenceVariant
) -> None:
    config = configuration(flag, variant, scenario_id)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    validator = StubValidator()
    log = InMemoryAttemptLogV3()
    attempt = await run_attempt_v3(
        config, environment(adapter, validator), log, trace_limits=TRACE_LIMITS
    )
    assert log.attempts == (attempt,)
    assert attempt.record.configuration == flag
    assert attempt.record.execution_status == "completed"
    assert attempt.record.schema_version == "3.0.0"
    assert config.batch_kind == "development_execution"
    assert attempt.record.usage.llm_calls.value == 1
    assert attempt.record.usage.provider_cost.amount is None
    request = attempt.artifacts.reasoning_input
    assert request is not None and len(request.messages) == 2
    user = json.loads(request.messages[1].content)
    if flag == "B2":
        history = attempt.state_history
        assert history is not None
        assert user["current_state"]["state_version"] == request.context.state_version
        assert history.final_binding == attempt.record.final_state
        assert (
            bind_incident_state(
                replay_state_deltas(history.initial_state, history.accepted_deltas).state
            )
            == history.final_binding
        )
        inference_start = next(e for e in attempt.action_trace.events
                               if isinstance(e.details.operation, LlmOperation))
        assert isinstance(inference_start.basis, StateBasis)
        assert inference_start.basis.state == history.final_binding
        state_events = [e for e in attempt.action_trace.events
                        if isinstance(e.details.operation, StateOperation)]
        assert len(state_events) == 2 * len(history.accepted_deltas)
        before = history.initial_state
        for index, delta in enumerate(history.accepted_deltas):
            start, finish = state_events[2 * index:2 * index + 2]
            assert isinstance(start, StartedEvent) and isinstance(finish, FinishedEvent)
            assert isinstance(start.basis, StateBasis)
            assert start.basis.state == bind_incident_state(before)
            assert start.details.operation.delta.delta_id == delta.delta_id
            before = replay_state_deltas(before, (delta,)).state
            assert finish.details.status == "succeeded"
            assert finish.details.result == StateResult(
                kind="state_transition", observation="available", after=bind_incident_state(before),
                commitment=NotCommitted(status="not-committed"),
            )
        records = user["canonical_evidence_records"]
    else:
        assert request.context.state_version is None
        assert attempt.state_history is None and attempt.record.final_state is None
        assert attempt.action_trace.events[0].basis.kind == "raw_evidence"
        records = user["evidence"]
    assert validator.calls[0]["delivered"] == frozenset(r["evidence_id"] for r in records)
    assert attempt.action_trace.schema_version == "3.0.0"
    assert attempt.action_trace.config.config_hash == config.config_hash
    assert attempt.action_trace.capture_status == "sealed"
    assert len(attempt.action_trace.events) == 2 * (
        1 + (len(attempt.state_history.accepted_deltas) if attempt.state_history else 0)
    )
    for name in ("gold", "oracle", "evidence_variant", "event_id", "scenario_id"):
        assert f'"{name}":' not in request.messages[1].content
    assert load_run_record_v3_json(json.dumps(dump_run_record_v3(attempt.record))) == attempt.record
    assert (
        load_trace_record_v3_json(json.dumps(dump_trace_record_v3(attempt.action_trace)))
        == attempt.action_trace
    )
    with pytest.raises(ArtifactRejectedError):
        parse_run_record_v2(dump_run_record_v3(attempt.record))
    with pytest.raises(TraceValidationError):
        parse_trace_record_v2(dump_trace_record_v3(attempt.action_trace))


@pytest.mark.parametrize("kind", ["invalid-output", "empty-output", "timeout", "provider"])
async def test_b2_uses_common_failure_records_and_retains_state(kind: str) -> None:
    reply = FakeReply(completion_text="{}")
    validator = StubValidator()
    config = configuration(timeout_ms=1 if kind == "timeout" else 5_000)
    if kind == "invalid-output":
        validator = StubValidator(iter([OutputCheck(False, ("TEST_REJECTION",), None)]))
    elif kind == "empty-output":
        reply = FakeReply(completion_text=None)
    elif kind == "timeout":
        reply = FakeReply(hang=True)
    elif kind == "provider":
        reply = FakeReply(error=ProviderError(provider_code="fake-down"))
    attempt = await run_attempt_v3(
        config,
        environment(FakeInferenceAdapter([reply]), validator),
        InMemoryAttemptLogV3(),
        trace_limits=TRACE_LIMITS,
    )
    assert (
        attempt.record.failure_class
        == {
            "invalid-output": "invalid_output",
            "empty-output": "invalid_output",
            "timeout": "timeout",
            "provider": "provider_error",
        }[kind]
    )
    assert attempt.state_history is not None
    assert attempt.record.final_state == attempt.state_history.final_binding
    assert attempt.record.execution_status != "completed"


async def test_b2_cancelled_attempt_is_recorded_then_propagated() -> None:
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    log = InMemoryAttemptLogV3()
    task = asyncio.create_task(
        run_attempt_v3(configuration(), environment(adapter), log, trace_limits=TRACE_LIMITS)
    )
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (attempt,) = log.attempts
    assert attempt.record.failure_class == "cancelled"
    assert attempt.record.final_state == attempt.state_history.final_binding
    assert attempt.action_trace.events[-1].details.status == "cancelled"


async def test_b2_retry_starts_fresh_and_preserves_lineage() -> None:
    adapter = FakeInferenceAdapter(
        [
            FakeReply(error=ProviderError(provider_code="fake-down")),
            FakeReply(completion_text="{}"),
        ]
    )
    env, log, config = environment(adapter), InMemoryAttemptLogV3(), configuration(retry=RETRY)
    first = await run_attempt_v3(config, env, log, trace_limits=TRACE_LIMITS)
    second = await run_attempt_v3(
        config,
        env,
        log,
        trace_limits=TRACE_LIMITS,
        retry_of_run_id=first.record.run_id,
    )
    assert len(log.attempts) == 2
    assert second.record.retry_of_run_id == first.record.run_id
    assert second.action_trace.retry_of_run_id == first.record.run_id
    assert second.record.execution_status == "completed"
    assert first.record.run_id != second.record.run_id
    assert first.state_history.initial_state.run_id != second.state_history.initial_state.run_id
    assert (
        first.state_history.current_state.state_version
        == second.state_history.current_state.state_version
    )
    with pytest.raises(BatchPreflightError):
        await run_attempt_v3(
            config, env, log, trace_limits=TRACE_LIMITS, retry_of_run_id=first.record.run_id
        )


def test_v3_freezes_declarations_and_keeps_exact_v2_reader() -> None:
    config = configuration()
    document = dump_experiment_config_v3(config)
    assert load_experiment_config_v3_json(json.dumps(document)) == config
    with pytest.raises(EnvelopeError):
        parse_experiment_config_v2(document)
    seed = CATALOG.find(config.scenario.scenario_id, "r2")
    assert seed is not None
    source = generate_variant(seed.base, config.scenario.evidence_variant).instance
    verify_identities_v3(config, source, replay_origin=ORIGIN)
    assert shared_factors_v3(config, source) == config.shared_factors_fingerprint
    document["configuration_specific"]["initial_state_declarations"]["hypotheses"][0][
        "statement"
    ] = "Changed explicit declaration."
    changed = parse_experiment_config_v3(document)
    with pytest.raises(ArtifactRejectedError):
        verify_identities_v3(changed, source, replay_origin=ORIGIN)
    assert changed.shared_factors_fingerprint == config.shared_factors_fingerprint


async def test_preflight_rejections_have_no_attempt_or_provider_effects() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env, log, config = environment(adapter), InMemoryAttemptLogV3(), configuration()
    with pytest.raises(ArtifactRejectedError):
        await run_attempt_v3(
            config,
            dataclasses.replace(env, replay_origin=ORIGIN.replace(year=2025)),
            log,
            trace_limits=TRACE_LIMITS,
        )
    other = dataclasses.replace(
        env,
        prompt=PROMPT.model_copy(
            update={
                "prompt": PROMPT.prompt.model_copy(update={"prompt_version": "other"}),
            }
        ),
    )
    with pytest.raises(BatchPreflightError):
        await run_attempt_v3(config, other, log, trace_limits=TRACE_LIMITS)
    provider = FakeInferenceAdapter([FakeReply(completion_text="{}")], provider="other")
    with pytest.raises(BatchPreflightError):
        await run_attempt_v3(config, environment(provider), log, trace_limits=TRACE_LIMITS)
    assert log.attempts == () and adapter.received == [] and provider.received == []


def test_new_contract_rejects_mismatched_flag_and_preloaded_evidence() -> None:
    document = dump_experiment_config_v3(configuration())
    document["configuration"] = "B1"
    with pytest.raises(ArtifactRejectedError):
        parse_experiment_config_v3(document)
    explicit = declarations().model_dump(mode="python")
    explicit["hypotheses"][0]["evidence_refs"] = [{"run_id": "foreign", "evidence_id": "future"}]
    with pytest.raises(ValidationError):
        InitialStateDeclarations.model_validate(explicit)
    with pytest.raises(ArtifactRejectedError):
        parse_experiment_config_v3([])
    with pytest.raises(ArtifactRejectedError):
        parse_run_record_v3([])


@pytest.mark.parametrize("flag", ["B1", "B2"])
async def test_trace_finish_failure_retains_actual_output_and_open_trace(
    monkeypatch: pytest.MonkeyPatch, flag: str,
) -> None:
    from incident_platform.tracing.session import TraceSession

    original = TraceSession.finish

    def fail_finish(self: TraceSession, handle: object, **kwargs: object) -> None:
        if isinstance(kwargs["result"], StateResult):
            original(self, handle, **kwargs)
            return
        raise TraceValidationError("TRACE_ACTION_LIFECYCLE_INVALID")

    monkeypatch.setattr(TraceSession, "finish", fail_finish)
    log = InMemoryAttemptLogV3()
    with pytest.raises(TraceValidationError):
        await run_attempt_v3(
            configuration(flag),
            environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
            log,
            trace_limits=TRACE_LIMITS,
        )
    (attempt,) = log.attempts
    assert attempt.record.failure_class == "runner_error"
    assert attempt.artifacts.raw_output == "{}"
    assert attempt.record.artifact_refs.raw_output is not None
    assert attempt.action_trace.capture_status == "open"
    assert len(attempt.action_trace.events) == 1 + 2 * (
        len(attempt.state_history.accepted_deltas) if attempt.state_history else 0
    )
    assert (attempt.state_history is not None) == (flag == "B2")


async def test_retry_cannot_change_source_capture_limits_or_instruction_text() -> None:
    config = configuration(retry=RETRY)
    adapter = FakeInferenceAdapter([FakeReply(error=ProviderError(provider_code="fake-down"))])
    env, log = environment(adapter), InMemoryAttemptLogV3()
    first = await run_attempt_v3(config, env, log, trace_limits=TRACE_LIMITS)
    changed = dataclasses.replace(env, prompt=PROMPT.model_copy(update={"system_text": "Changed."}))
    with pytest.raises(BatchPreflightError):
        await run_attempt_v3(
            config,
            changed,
            log,
            trace_limits=TRACE_LIMITS,
            retry_of_run_id=first.record.run_id,
        )
    with pytest.raises(BatchPreflightError):
        await run_attempt_v3(
            config,
            env,
            log,
            trace_limits=TRACE_LIMITS.model_copy(update={"max_parent_depth": 3}),
            retry_of_run_id=first.record.run_id,
        )
    assert len(log.attempts) == len(adapter.received) == 1
