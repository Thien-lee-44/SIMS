"""Fake-backed B1/B2 execution via the common runner; no empirical comparison claim."""

import asyncio
import dataclasses
import json
from subprocess import run
from sys import executable

import pytest
from incident_state_test_data import initial_state
from pydantic import ValidationError
from test_paired_batch_plans import make_plan_with_replay_start
from test_raw_evidence_runs import (
    CATALOG,
    ORIGIN,
    PROMPT,
    SCENARIO_IDS,
    StubValidator,
    environment,
    make_plan,
)

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.inputs.evidence_run_records import (
    parse_evidence_run_record,
    parse_evidence_run_settings,
)
from incident_platform.experiments.inputs.input_hashes import (
    RUN_INPUT_IDENTITY_MISMATCH,
    ExperimentIdentityError,
)
from incident_platform.experiments.inputs.paired_hashes import (
    build_raw_or_state_config,
    check_raw_and_state_hashes,
    hash_input_comparison_settings,
)
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_INCIDENT_STATE
from incident_platform.experiments.runs.evidence_attempt import OutputCheck
from incident_platform.experiments.runs.evidence_batch import BatchPreflightError, PlannedInstance
from incident_platform.experiments.runs.paired_runner import PairedAttemptLog, run_paired_attempt
from incident_platform.experiments.runs.prepare_evidence_batch import build_evidence_run_settings
from incident_platform.experiments.storage.paired_records import (
    RAW_AND_STATE_RUN_RECORD_KIND,
    B2ConfigurationSpecific,
    InitialStateDeclarations,
    RawAndStateRunSettings,
    dump_raw_and_state_record,
    dump_raw_and_state_settings,
    load_raw_and_state_record_json,
    load_raw_and_state_settings_json,
    parse_raw_and_state_record,
    parse_raw_and_state_settings,
)
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    RUN_FAILURE_CANCELLED,
    ConfigurationSpecific,
    ExperimentRecordError,
    MissingHash,
    RetryPolicy,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply, ProviderError
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.model import BASE_REPORTS, EvidenceVariant
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.replay import replay_state_deltas
from incident_platform.tracing.errors import TRACE_ACTION_LIFECYCLE_INVALID, TraceValidationError
from incident_platform.tracing.loader import (
    dump_raw_and_state_trace,
    load_raw_and_state_trace_json,
    parse_basic_run_trace,
)
from incident_platform.tracing.model import (
    RAW_AND_STATE_TRACE_KIND,
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_SUCCEEDED,
    FinishedEvent,
    LlmOperation,
    NotCommitted,
    StartedEvent,
    StateBasis,
    StateOperation,
    StateResult,
    TraceLimits,
)

MAX_TRACED_ACTIONS = 1 + max(len(generate_variant(seed.base, variant).instance.events)
                          for seed in CATALOG.seeds for variant in EVIDENCE_VARIANTS)
TRACE_LIMITS = TraceLimits(
    max_actions=MAX_TRACED_ACTIONS,
    max_events=2 * MAX_TRACED_ACTIONS,
    max_total_bytes=2 * MAX_TRACED_ACTIONS * 40_000,
    max_event_bytes=40_000,
    max_issues_per_action=4,
    max_source_links_per_action=4,
    max_parent_depth=4,
)
RETRY = RetryPolicy(policy_version="retry_provider_error", max_attempts=2, retry_on=("provider_error",))


def declarations() -> InitialStateDeclarations:
    state = initial_state()
    return InitialStateDeclarations.model_validate(
        {name: getattr(state, name) for name in InitialStateDeclarations.model_fields}
    )


def configuration(
    flag: str = B2,
    variant: EvidenceVariant = BASE_REPORTS,
    scenario_id: str = SCENARIO_IDS[0],
    *,
    retry: RetryPolicy | None = None,
    timeout_ms: int = 5_000,
) -> RawAndStateRunSettings:
    plan = make_plan_with_replay_start(
        instances=(
            PlannedInstance(
                scenario_id=scenario_id,
                scenario_input_id=REPORTS_WITH_COPIES,
                evidence_variant=variant,
            ),
        )
    )
    common = make_plan(
        retry=retry or make_plan().common_factors.inference.retry, timeout_ms=timeout_ms
    ).common_factors.model_dump(mode="python")
    common["replay"] = plan.common_factors.replay.model_dump(mode="python")
    plan = type(plan).model_validate({**plan.model_dump(mode="python"), "common_factors": common})
    old = build_evidence_run_settings(plan, CATALOG)[0]
    seed = CATALOG.find(scenario_id, REPORTS_WITH_COPIES)
    assert seed is not None
    source = generate_variant(seed.base, variant).instance
    specific = (
        B2ConfigurationSpecific(
            reasoning_input=RUN_INPUT_INCIDENT_STATE,
            agent="b2-single-agent",
            orchestration="single_agent",
            prompt=PROMPT.prompt,
            initial_state_declarations=declarations(),
        )
        if flag == B2
        else ConfigurationSpecific(
            reasoning_input="normalized_evidence_sequence",
            agent="b1-single-agent",
            orchestration="single_agent",
            prompt=PROMPT.prompt,
        )
    )
    before = old.model_dump(mode="json", exclude_unset=True)
    updated_settings = build_raw_or_state_config(old, source, specific)
    assert old.model_dump(mode="json", exclude_unset=True) == before
    assert updated_settings.comparison_inputs_hash == old.comparison_inputs_hash
    return updated_settings


@pytest.mark.parametrize("flag", [B1, B2])
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
async def test_paired_runner_uses_the_selected_case_and_input(
    flag: str, scenario_id: str, variant: EvidenceVariant
) -> None:
    config = configuration(flag, variant, scenario_id)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    validator = StubValidator()
    log = PairedAttemptLog()
    attempt = await run_paired_attempt(
        config, environment(adapter, validator), log, trace_limits=TRACE_LIMITS
    )
    assert log.attempts == (attempt,)
    assert attempt.record.configuration == flag
    assert attempt.record.execution_status == RUN_COMPLETED
    assert attempt.record.schema_id == RAW_AND_STATE_RUN_RECORD_KIND
    assert "schema_version" not in attempt.record.model_dump()
    assert config.batch_kind == "workflow_check"
    assert attempt.record.usage.llm_calls.value == 1
    assert attempt.record.usage.provider_cost.amount is None
    request = attempt.artifacts.reasoning_input
    assert request is not None and len(request.messages) == 2
    user = json.loads(request.messages[1].content)
    if flag == B2:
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
            assert finish.details.status == TRACE_ACTION_SUCCEEDED
            assert finish.details.result == StateResult(
                kind="state_transition", observation="available", after=bind_incident_state(before),
                commitment=NotCommitted(status="not-committed"),
            )
        records = user["stored_evidence_records"]
    else:
        assert request.context.state_version is None
        assert attempt.state_history is None and attempt.record.final_state is None
        assert attempt.action_trace.events[0].basis.kind == "raw_evidence"
        records = user["evidence"]
    assert validator.calls[0]["delivered"] == frozenset(r["evidence_id"] for r in records)
    assert attempt.action_trace.schema_id == RAW_AND_STATE_TRACE_KIND
    assert attempt.action_trace.config.config_hash == config.config_hash
    assert attempt.action_trace.trace_status == "sealed"
    assert len(attempt.action_trace.events) == 2 * (
        1 + (len(attempt.state_history.accepted_deltas) if attempt.state_history else 0)
    )
    for name in ("expected_answer", "answer_key", "evidence_variant", "event_id", "scenario_id"):
        assert f'"{name}":' not in request.messages[1].content
    assert load_raw_and_state_record_json(json.dumps(dump_raw_and_state_record(attempt.record))) == attempt.record
    assert (
        load_raw_and_state_trace_json(json.dumps(dump_raw_and_state_trace(attempt.action_trace)))
        == attempt.action_trace
    )
    with pytest.raises(ArtifactRejectedError):
        parse_evidence_run_record(dump_raw_and_state_record(attempt.record))
    with pytest.raises(TraceValidationError):
        parse_basic_run_trace(dump_raw_and_state_trace(attempt.action_trace))


@pytest.mark.parametrize("kind", ["invalid-output", "empty-output", "timeout", "provider"])
async def test_b2_uses_common_failure_records_and_keeps_state(kind: str) -> None:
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
    attempt = await run_paired_attempt(
        config,
        environment(FakeInferenceAdapter([reply]), validator),
        PairedAttemptLog(),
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
    assert attempt.record.execution_status != RUN_COMPLETED


async def test_b2_cancelled_attempt_is_recorded_then_propagated() -> None:
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    log = PairedAttemptLog()
    task = asyncio.create_task(
        run_paired_attempt(configuration(), environment(adapter), log, trace_limits=TRACE_LIMITS)
    )
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (attempt,) = log.attempts
    assert attempt.record.failure_class == RUN_FAILURE_CANCELLED
    assert attempt.record.final_state == attempt.state_history.final_binding
    assert attempt.action_trace.events[-1].details.status == TRACE_ACTION_CANCELLED


async def test_state_retry_starts_a_new_attempt_and_keeps_the_parent_id() -> None:
    adapter = FakeInferenceAdapter(
        [
            FakeReply(error=ProviderError(provider_code="fake-down")),
            FakeReply(completion_text="{}"),
        ]
    )
    env, log, config = environment(adapter), PairedAttemptLog(), configuration(retry=RETRY)
    first = await run_paired_attempt(config, env, log, trace_limits=TRACE_LIMITS)
    second = await run_paired_attempt(
        config,
        env,
        log,
        trace_limits=TRACE_LIMITS,
        retry_of_run_id=first.record.run_id,
    )
    assert len(log.attempts) == 2
    assert second.record.retry_of_run_id == first.record.run_id
    assert second.action_trace.retry_of_run_id == first.record.run_id
    assert second.record.execution_status == RUN_COMPLETED
    assert first.record.run_id != second.record.run_id
    assert first.state_history.initial_state.run_id != second.state_history.initial_state.run_id
    assert (
        first.state_history.current_state.state_version
        == second.state_history.current_state.state_version
    )
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(
            config, env, log, trace_limits=TRACE_LIMITS, retry_of_run_id=first.record.run_id
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ("-c", "from incident_platform.experiments.runs.paired_runner import run_paired_attempt"),
        ("-m", "incident_platform.experiments", "batch", "--help"),
    ],
    ids=["paired_runner", "batch_command"],
)
def test_runner_entry_points_load_in_a_new_process(arguments: tuple[str, ...]) -> None:
    result = run(
        [executable, *arguments],
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_config_rejects_changed_state_declarations_and_needs_the_matching_reader() -> None:
    config = configuration()
    document = dump_raw_and_state_settings(config)
    assert load_raw_and_state_settings_json(json.dumps(document)) == config
    with pytest.raises(ExperimentRecordError) as caught:
        parse_evidence_run_settings(document)
    assert any(issue.loc == ("schema_id",) for issue in caught.value.violations)
    seed = CATALOG.find(config.scenario.scenario_id, REPORTS_WITH_COPIES)
    assert seed is not None
    source = generate_variant(seed.base, config.scenario.evidence_variant).instance
    assert check_raw_and_state_hashes(config, source, replay_origin=ORIGIN) == config.config_hash
    assert hash_input_comparison_settings(config, source) == config.comparison_inputs_hash
    document["configuration_specific"]["initial_state_declarations"]["hypotheses"][0][
        "statement"
    ] = "Changed explicit declaration."
    changed = parse_raw_and_state_settings(document)
    with pytest.raises(ArtifactRejectedError):
        check_raw_and_state_hashes(changed, source, replay_origin=ORIGIN)
    assert changed.comparison_inputs_hash == config.comparison_inputs_hash


async def test_preflight_rejections_have_no_attempt_or_provider_effects() -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env, log, config = environment(adapter), PairedAttemptLog(), configuration()
    document = dump_raw_and_state_settings(config)
    document["config_hash"] = MissingHash.unavailable("The settings have no saved hash.").model_dump()
    missing_hash = parse_raw_and_state_settings(document)
    with pytest.raises(ExperimentIdentityError) as caught:
        await run_paired_attempt(missing_hash, env, log, trace_limits=TRACE_LIMITS)
    (violation,) = caught.value.violations
    assert (violation.code, violation.loc) == (RUN_INPUT_IDENTITY_MISMATCH, ("config_hash",))
    with pytest.raises(ArtifactRejectedError):
        await run_paired_attempt(
            config,
            dataclasses.replace(env, replay_origin=ORIGIN.replace(year=2025)),
            log,
            trace_limits=TRACE_LIMITS,
        )
    other = dataclasses.replace(
        env,
        prompt=PROMPT.model_copy(
            update={
                "prompt": PROMPT.prompt.model_copy(update={"instruction_set": "other"}),
            }
        ),
    )
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(config, other, log, trace_limits=TRACE_LIMITS)
    provider = FakeInferenceAdapter([FakeReply(completion_text="{}")], provider="other")
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(config, environment(provider), log, trace_limits=TRACE_LIMITS)
    assert log.attempts == () and adapter.received == [] and provider.received == []


def test_new_contract_rejects_mismatched_flag_and_preloaded_evidence() -> None:
    document = dump_raw_and_state_settings(configuration())
    document["configuration"] = B1
    with pytest.raises(ArtifactRejectedError):
        parse_raw_and_state_settings(document)
    explicit = declarations().model_dump(mode="python")
    explicit["hypotheses"][0]["evidence_refs"] = [{"run_id": "foreign", "evidence_id": "future"}]
    with pytest.raises(ValidationError):
        InitialStateDeclarations.model_validate(explicit)
    with pytest.raises(ArtifactRejectedError):
        parse_raw_and_state_settings([])
    with pytest.raises(ArtifactRejectedError):
        parse_raw_and_state_record([])


@pytest.mark.parametrize("flag", [B1, B2])
async def test_failed_trace_close_keeps_the_output_and_open_trace(
    monkeypatch: pytest.MonkeyPatch, flag: str,
) -> None:
    from incident_platform.tracing.session import TraceSession

    original = TraceSession.finish

    def fail_finish(self: TraceSession, handle: object, **kwargs: object) -> None:
        if isinstance(kwargs["result"], StateResult):
            original(self, handle, **kwargs)
            return
        raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)

    monkeypatch.setattr(TraceSession, "finish", fail_finish)
    log = PairedAttemptLog()
    with pytest.raises(TraceValidationError):
        await run_paired_attempt(
            configuration(flag),
            environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
            log,
            trace_limits=TRACE_LIMITS,
        )
    (attempt,) = log.attempts
    assert attempt.record.failure_class == "runner_error"
    assert attempt.artifacts.raw_output == "{}"
    assert attempt.record.artifact_refs.raw_output is not None
    assert attempt.action_trace.trace_status == "open"
    assert len(attempt.action_trace.events) == 1 + 2 * (
        len(attempt.state_history.accepted_deltas) if attempt.state_history else 0
    )
    assert (attempt.state_history is not None) == (flag == B2)


async def test_retry_keeps_source_record_limits_and_instruction_text() -> None:
    config = configuration(retry=RETRY)
    adapter = FakeInferenceAdapter([FakeReply(error=ProviderError(provider_code="fake-down"))])
    env, log = environment(adapter), PairedAttemptLog()
    first = await run_paired_attempt(config, env, log, trace_limits=TRACE_LIMITS)
    changed = dataclasses.replace(env, prompt=PROMPT.model_copy(update={"system_text": "Changed."}))
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(
            config,
            changed,
            log,
            trace_limits=TRACE_LIMITS,
            retry_of_run_id=first.record.run_id,
        )
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(
            config,
            env,
            log,
            trace_limits=TRACE_LIMITS.model_copy(update={"max_parent_depth": 3}),
            retry_of_run_id=first.record.run_id,
        )
    assert len(log.attempts) == len(adapter.received) == 1
