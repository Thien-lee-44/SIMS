"""One B1 DEV-pilot attempt: scenario replay, ingestion, one inference call, one record.

Every attempt yields exactly one `RunRecord`, including a failed, timed-out or
cancelled one (contract §4.6, §5.1). The structured-output validator is injected:
the shared OUT-01 validator (#75) is available on main; this module retains the
injected seam until the integration work in #78 wires it in.
"""

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic import JsonValue, TypeAdapter, ValidationError

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import normalize_timestamp
from incident_platform.experiments.b1 import B1Prompt, b1_evidence_sequence, build_b1_request
from incident_platform.experiments.paired_records import ExperimentConfigV3
from incident_platform.experiments.pilot_records import ExperimentConfigV2
from incident_platform.experiments.records import (
    RECORD_SCHEMA_VERSION,
    RUN_RECORD_SCHEMA_ID,
    ArtifactRefs,
    CostMeasurement,
    ExecutionStatus,
    ExperimentConfig,
    FailureClass,
    RunRecord,
    RunUsage,
    SeedSupport,
    path_safe_id,
)
from incident_platform.inference.model import (
    EffectiveSetting,
    InferenceRequest,
    InferenceResult,
    Measurement,
    RunContext,
)
from incident_platform.inference.port import (
    CallRecorder,
    InferencePort,
    InMemoryCallRecorder,
    safe_exception_type_name,
)
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.runner import RunRequest, ScenarioRunRecord, run_scenario
from incident_platform.scenario.scheduler import EvidenceSink, ReplayConfig

Clock = Callable[[], datetime]
Monotonic = Callable[[], float]
IdSource = Callable[[], str]
PortFactory = Callable[[CallRecorder], InferencePort]
_STABLE_ID = TypeAdapter(StableId)
_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])
_Config = ExperimentConfig | ExperimentConfigV2 | ExperimentConfigV3
_ScenarioExecution = Callable[[EvidenceSink, RunContext], Awaitable[ScenarioRunRecord]]


@dataclass(frozen=True)
class _AttemptInput:
    sink: EvidenceSink
    build_request: Callable[[RunContext, str], InferenceRequest]
    evidence_ids: Callable[[], frozenset[str]]


_InputFactory = Callable[[RunContext], _AttemptInput]
_Invoke = Callable[[InferencePort, InferenceRequest], Awaitable[InferenceResult]]
_Validate = Callable[[str], Awaitable["OutputCheck"]]


@dataclass(frozen=True)
class OutputCheck:
    """The structural verdict on one completion. Codes only: never the output text."""

    is_valid: bool
    violation_codes: tuple[str, ...]
    terminal_outcome: str | None


class OutputValidator(Protocol):
    """The OUT-01 structural gate (#75), bound to the run that produced the output."""

    def validate(
        self,
        completion_text: str,
        *,
        run_id: str,
        incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck: ...


@dataclass(frozen=True)
class AttemptArtifacts:
    scenario_run: dict[str, JsonValue]
    reasoning_input: InferenceRequest | None
    raw_output: str | None
    trace: tuple[InferenceResult, ...]


@dataclass(frozen=True)
class AttemptResult:
    record: RunRecord
    artifacts: AttemptArtifacts


class DuplicateAttemptIdError(ValueError):
    """An ID source returned a run or trace ID the log already reserved."""


class AttemptLog(Protocol):
    """Reserves each attempt's IDs before it starts, then receives every attempt before
    `run_b1_attempt` returns or re-raises."""

    def reserve(self, run_id: str, trace_id: str) -> None:
        """Raise `DuplicateAttemptIdError` if either ID was already used."""
        ...

    def add(self, attempt: AttemptResult) -> None: ...


@dataclass(frozen=True)
class AttemptEnvironment:
    """Everything an attempt needs besides its frozen configuration."""

    catalog: ValidatedCatalog
    prompt: B1Prompt
    port_factory: PortFactory
    validator: OutputValidator
    replay_origin: datetime
    new_id: IdSource
    clock: Clock
    monotonic: Monotonic


def system_environment(
    *,
    catalog: ValidatedCatalog,
    prompt: B1Prompt,
    port_factory: PortFactory,
    validator: OutputValidator,
    replay_origin: datetime,
    new_id: IdSource,
) -> AttemptEnvironment:
    return AttemptEnvironment(
        catalog=catalog,
        prompt=prompt,
        port_factory=port_factory,
        validator=validator,
        replay_origin=replay_origin,
        new_id=new_id,
        clock=lambda: datetime.now(UTC),
        monotonic=time.monotonic,
    )


@dataclass
class _Progress:
    """What the attempt has produced so far, so a cancellation can still be recorded."""

    stage: Literal["scenario", "inference", "validation"] = "scenario"
    scenario: ScenarioRunRecord | None = None
    request: InferenceRequest | None = None
    result: InferenceResult | None = None


def config_incident_id(config: _Config) -> str:
    """The incident identity shown to the model: stable for every rerun of one frozen
    configuration, so reruns send identical model-visible input except `run_id`, and
    opaque, so it reveals neither the scenario instance nor its evidence condition."""
    digest = hashlib.sha256(
        f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode()
    ).hexdigest()
    return f"inc-{digest[:24]}"


async def run_b1_attempt(
    config: ExperimentConfig,
    environment: AttemptEnvironment,
    log: AttemptLog,
    *,
    retry_of_run_id: str | None = None,
) -> AttemptResult:
    """Run one attempt and add its result to `log`. Cancellation is recorded, then
    re-raised; failures of the scenario, provider or output become recorded results."""

    def build(
        context: RunContext,
        progress: _Progress,
        trace: tuple[InferenceResult, ...],
        outcome: _Outcome,
    ) -> AttemptResult:
        return AttemptResult(
            RunRecord.model_validate(
                _record_fields(
                    config, context, progress, trace, outcome, schema_version=RECORD_SCHEMA_VERSION
                )
            ),
            _attempt_artifacts(progress, trace),
        )

    return await _run_attempt(
        config, environment, log.reserve, log.add, build, retry_of_run_id=retry_of_run_id
    )


@dataclass(frozen=True)
class _Outcome:
    status: ExecutionStatus
    failure: tuple[FailureClass, dict[str, JsonValue]] | None
    terminal_outcome: str | None
    retry_of_run_id: str | None
    started_at: str
    finished_at: str
    duration_ms: int


async def _run_attempt[ResultT](
    config: _Config,
    environment: AttemptEnvironment,
    reserve: Callable[[str, str], None],
    add: Callable[[ResultT], None],
    build: Callable[[RunContext, _Progress, tuple[InferenceResult, ...], _Outcome], ResultT],
    *,
    retry_of_run_id: str | None,
    scenario_execution: _ScenarioExecution | None = None,
    input_factory: _InputFactory | None = None,
    invoke: _Invoke | None = None,
    validate: _Validate | None = None,
) -> ResultT:
    """Shared attempt lifecycle; the caller selects its exact fresh record producer."""
    prepared_inputs: _AttemptInput | None = None

    def prepare(context: RunContext) -> None:
        nonlocal prepared_inputs
        prepared_inputs = input_factory(context) if input_factory is not None else None

    async def execute(
        context: RunContext, recorder: InMemoryCallRecorder, progress: _Progress,
        finish: _Finish[ResultT],
    ) -> ResultT:
        return await _execute(
            config, environment, context, recorder, progress, finish,
            scenario_execution, prepared_inputs, invoke, validate,
        )

    return await run_attempt_lifecycle(
        environment, incident_id=config_incident_id(config), reserve=reserve, add=add,
        build=build, prepare=prepare, execute=execute, retry_of_run_id=retry_of_run_id,
    )


class LifecycleEnvironment(Protocol):
    @property
    def new_id(self) -> IdSource: ...

    @property
    def clock(self) -> Clock: ...

    @property
    def monotonic(self) -> Monotonic: ...


class AttemptExecution[ResultT](Protocol):
    def __call__(
        self, context: RunContext, recorder: InMemoryCallRecorder,
        progress: _Progress, finish: "_Finish[ResultT]",
    ) -> Awaitable[ResultT]: ...


async def run_attempt_lifecycle[ResultT](
    environment: LifecycleEnvironment, *, incident_id: str,
    reserve: Callable[[str, str], None], add: Callable[[ResultT], None],
    build: Callable[[RunContext, _Progress, tuple[InferenceResult, ...], _Outcome], ResultT],
    prepare: Callable[[RunContext], None], execute: AttemptExecution[ResultT],
    retry_of_run_id: str | None,
) -> ResultT:
    """Shared admission/reservation/accounting lifecycle, independent of reasoning strategy."""
    run_id = _checked_id(environment.new_id())
    trace_id = _checked_id(environment.new_id())
    context = RunContext(
        run_id=run_id,
        trace_id=trace_id,
        incident_id=incident_id,
        state_version=None,  # The supplied input strategy owns any State binding.
        role=None,
    )
    # Pure representation/trace admission happens before the attempt starts.
    prepare(context)
    reserve(run_id, trace_id)
    started_at = _utc_text(environment.clock())
    started = environment.monotonic()
    recorder = InMemoryCallRecorder()
    progress = _Progress()

    def finish(
        status: ExecutionStatus,
        failure: tuple[FailureClass, dict[str, JsonValue]] | None,
        terminal_outcome: str | None = None,
    ) -> ResultT:
        outcome = _Outcome(
            status,
            failure,
            terminal_outcome,
            retry_of_run_id,
            started_at,
            _utc_text(environment.clock()),
            _duration_ms(started, environment.monotonic()),
        )
        attempt = build(context, progress, recorder.results, outcome)
        add(attempt)
        return attempt

    try:
        return await execute(context, recorder, progress, finish)
    except asyncio.CancelledError as cancelled:
        _record_then_propagate(
            cancelled, run_id, lambda: finish("cancelled", ("cancelled", {"stage": progress.stage}))
        )
        raise
    except Exception as error:
        # A runner, validator or port-factory failure still leaves its attempt in the log
        # (AC2, §5.1); only the exception type is recorded, never its message.
        details: dict[str, JsonValue] = {
            "stage": progress.stage,
            "error_type": safe_exception_type_name(error),
        }
        _record_then_propagate(error, run_id, lambda: finish("failed", ("runner_error", details)))
        raise


def _record_then_propagate(error: BaseException, run_id: str, record: Callable[[], object]) -> None:
    """Record the attempt; if that fails too, note it on the propagating error so the
    original cancellation or failure is never replaced."""
    try:
        record()
    # CancelledError is a BaseException: a log raising its own must not replace the
    # original error either (review of #87). SystemExit/KeyboardInterrupt propagate.
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - kept as a note
        error.add_note(f"could not record attempt {run_id}: {safe_exception_type_name(exc)}")


class _Finish[ResultT](Protocol):
    def __call__(
        self,
        status: ExecutionStatus,
        failure: tuple[FailureClass, dict[str, JsonValue]] | None,
        terminal_outcome: str | None = None,
    ) -> ResultT: ...


async def _execute[ResultT](
    config: _Config,
    environment: AttemptEnvironment,
    context: RunContext,
    recorder: InMemoryCallRecorder,
    progress: _Progress,
    finish: _Finish[ResultT],
    scenario_execution: _ScenarioExecution | None,
    prepared_inputs: _AttemptInput | None,
    invoke: _Invoke | None,
    validate: _Validate | None,
) -> ResultT:
    scenario = config.scenario
    store = InMemoryEvidenceCanonicalStore()

    def build_evidence_request(scope: RunContext, call_id: str) -> InferenceRequest:
        return build_b1_request(
            config=config, prompt=environment.prompt, context=scope, call_id=call_id,
            evidence=b1_evidence_sequence(store.accepted, scope.run_id),
        )

    inputs = (
        _AttemptInput(
            EvidenceIngestionService(store), build_evidence_request,
            lambda: frozenset(record.evidence_id for record in b1_evidence_sequence(
                store.accepted, context.run_id
            )),
        )
        if prepared_inputs is None else prepared_inputs
    )
    if scenario_execution is None:
        progress.scenario = await run_scenario(
            environment.catalog,
            RunRequest(scenario.scenario_id, scenario.scenario_version, scenario.evidence_variant),
            inputs.sink,
            ReplayConfig(environment.replay_origin, "unpaced"),
            clock=environment.clock,
            monotonic=environment.monotonic,
            new_run_id=lambda: context.run_id,
        )
    else:
        progress.scenario = await scenario_execution(inputs.sink, context)
    if progress.scenario.execution_status != "completed":
        return finish("failed", ("scenario_failed", _scenario_failure(progress.scenario)))
    if progress.scenario.scenario_instance_id != scenario.scenario_instance_id:
        return finish("failed", ("scenario_failed", {"code": "SCENARIO_INSTANCE_MISMATCH"}))
    rejected = _rejected_deliveries(progress.scenario)
    if rejected:
        # Replay completes even when ingestion rejects an event, but B1 would then see
        # less than the planned instance, so the attempt is not a valid pilot run.
        return finish(
            "failed",
            ("scenario_failed", {"code": "INGESTION_REJECTED_EVENTS", "events": rejected}),
        )

    progress.stage = "inference"
    progress.request = inputs.build_request(context, _checked_id(environment.new_id()))
    port = environment.port_factory(recorder)
    if port.limits != config.common_factors.inference.limits:
        # A runner error, not a call outcome: the frozen configuration was not honoured.
        raise ValueError("the inference port limits differ from the frozen configuration")
    progress.result = result = (
        await port.invoke(progress.request) if invoke is None else await invoke(port, progress.request)
    )

    if result.status == "timeout":
        return finish("timeout", ("timeout", _call_error_details(result)))
    if result.status == "provider_error":
        return finish("failed", ("provider_error", _call_error_details(result)))
    if result.status != "completed":
        return finish("failed", ("inference_rejected", _call_error_details(result)))
    if result.completion_text is None:
        return finish("failed", ("invalid_output", {"violation_codes": ["EMPTY_COMPLETION"]}))

    progress.stage = "validation"
    check = (
        environment.validator.validate(
            result.completion_text,
            run_id=context.run_id,
            incident_id=context.incident_id,
            delivered_evidence_ids=inputs.evidence_ids(),
        ) if validate is None else await validate(result.completion_text)
    )
    if not check.is_valid:
        codes: list[JsonValue] = list(check.violation_codes)
        return finish("failed", ("invalid_output", {"violation_codes": codes}))
    if check.terminal_outcome is None:
        # §5.3 requires a terminal outcome for every completed attempt.
        return finish(
            "failed", ("invalid_output", {"violation_codes": ["MISSING_TERMINAL_OUTCOME"]})
        )
    return finish("completed", None, check.terminal_outcome)


def _record_fields(
    config: _Config,
    context: RunContext,
    progress: _Progress,
    trace: tuple[InferenceResult, ...],
    outcome: _Outcome,
    *,
    schema_version: str,
) -> dict[str, object]:
    """Shared observed fields, validated by the caller's exact record model."""
    run_id = context.run_id
    result = progress.result
    raw_output = result.completion_text if result is not None else None
    scenario = config.scenario
    failure = outcome.failure
    return {
        "schema_id": RUN_RECORD_SCHEMA_ID,
        "schema_version": schema_version,
        "run_id": run_id,
        "config_id": config.config_id,
        "suite_id": config.suite_id,
        "batch_id": config.batch_id,
        "configuration": config.configuration,
        "config_hash": config.config_hash,
        "shared_factors_fingerprint": config.shared_factors_fingerprint,
        "scenario_id": scenario.scenario_id,
        "scenario_version": scenario.scenario_version,
        "scenario_instance_id": scenario.scenario_instance_id,
        "evidence_variant": scenario.evidence_variant,
        "repetition_index": config.repetition_index,
        "seed": effective_seed(result),
        "seed_support": seed_support(result),
        "trace_id": context.trace_id,
        "incident_id": context.incident_id,
        "started_at": outcome.started_at,
        "finished_at": outcome.finished_at,
        "duration_ms": outcome.duration_ms,
        "execution_status": outcome.status,
        "terminal_outcome": outcome.terminal_outcome,
        "failure_class": failure[0] if failure is not None else None,
        "failure_details": failure[1] if failure is not None else None,
        "retry_of_run_id": outcome.retry_of_run_id,
        "artifact_refs": ArtifactRefs(
            raw_output=f"runs/{run_id}/raw-output.txt" if raw_output is not None else None,
            validated_output=None,
            trace=f"runs/{run_id}/trace.json",
        ),
        "usage": _usage(progress.request is not None, trace, result),
    }


def _attempt_artifacts(progress: _Progress, trace: tuple[InferenceResult, ...]) -> AttemptArtifacts:
    result = progress.result
    return AttemptArtifacts(
        scenario_run=_scenario_artifact(progress.scenario),
        reasoning_input=progress.request,
        raw_output=result.completion_text if result is not None else None,
        trace=trace,
    )


def _usage(
    inference_started: bool, trace: tuple[InferenceResult, ...], result: InferenceResult | None
) -> RunUsage:
    unavailable = Measurement.unavailable("no-inference-response")
    usage = result.usage if result is not None else None
    return RunUsage(
        # Measured by the runner: B1 is one agent and the pilot offers it no tools.
        agent_calls=Measurement.reported(1 if inference_started else 0),
        llm_calls=Measurement.reported(_provider_calls(trace)),
        tool_calls=Measurement.reported(0),
        retrieval_calls=Measurement.reported(0),
        input_tokens=usage.input_tokens if usage is not None else unavailable,
        output_tokens=usage.output_tokens if usage is not None else unavailable,
        provider_latency_ms=usage.provider_latency_ms if usage is not None else unavailable,
        provider_cost=CostMeasurement.unavailable("the inference port reports no provider cost"),
    )


_SEED_SUPPORT: dict[str, SeedSupport] = {
    "applied": "supported",
    "unsupported": "unsupported",
    "provider_managed": "provider_managed",
    "not_requested": "not_requested",
}


def _seed_setting(result: InferenceResult | None) -> EffectiveSetting | None:
    effective = result.effective_settings if result is not None else ()
    return next((setting for setting in effective if setting.name == "seed"), None)


def seed_support(result: InferenceResult | None) -> SeedSupport:
    """What the provider did with the seed; unknown when no response recorded it."""
    seed = _seed_setting(result)
    return _SEED_SUPPORT[seed.status] if seed is not None else "unknown"


def effective_seed(result: InferenceResult | None) -> int | None:
    """The seed the provider applied (§5.3); never the requested one when unsupported."""
    seed = _seed_setting(result)
    if seed is None or seed.status != "applied" or not isinstance(seed.effective, int):
        return None
    return seed.effective


def _rejected_deliveries(scenario: ScenarioRunRecord) -> list[JsonValue]:
    return [
        {
            "event_id": outcome.event_id,
            "sequence": outcome.sequence,
            "detail": _json_object(outcome.result.detail),
        }
        for outcome in scenario.outcomes
        if outcome.result.status == "rejected"
    ]


def _provider_calls(trace: tuple[InferenceResult, ...]) -> int:
    # The port records whether it invoked the adapter: a request rejected before the
    # call is no LLM call, but a malformed response after one is (review of #87).
    return sum(1 for result in trace if result.adapter_invoked)


def _call_error_details(result: InferenceResult) -> dict[str, JsonValue]:
    error = result.error
    if error is None:
        raise ValueError("a non-completed inference result must carry an error")
    return {
        "call_status": result.status,
        "error_code": error.code,
        "error_type": error.error_type,
        "provider_code": error.provider_code,
        "retryable": error.retryable,
    }


def _scenario_failure(scenario: ScenarioRunRecord) -> dict[str, JsonValue]:
    return {
        "scenario_failure_class": scenario.failure_class,
        "scenario_failure": _json_object(scenario.failure_details or {}),
    }


def _scenario_artifact(scenario: ScenarioRunRecord | None) -> dict[str, JsonValue]:
    if scenario is None:
        return {"recorded": False, "reason": "the attempt ended before the scenario run did"}
    return {"recorded": True, "scenario_run": _json_object(scenario.to_dict())}


def _json_object(value: dict[str, object]) -> dict[str, JsonValue]:
    # The scenario runner already guarantees JSON-exportable records; this re-checks it.
    try:
        return _JSON_OBJECT.validate_python(json.loads(json.dumps(value)))
    except (TypeError, ValueError, ValidationError) as exc:
        raise ValueError("scenario run record is not JSON-exportable") from exc


def _checked_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"new_id returned {type(value).__name__}, expected str")
    return path_safe_id(_STABLE_ID.validate_python(value))


def _utc_text(moment: datetime) -> str:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("the attempt clock must return timezone-aware datetimes")
    return normalize_timestamp(moment.astimezone(UTC).isoformat())


def _duration_ms(started: float, finished: float) -> int:
    elapsed = finished - started
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("the monotonic clock must be finite and non-decreasing")
    return round(elapsed * 1000)
