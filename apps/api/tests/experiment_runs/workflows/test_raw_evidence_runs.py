"""Check raw-evidence runs and saved results with a test model."""

import asyncio
import dataclasses
import hashlib
import itertools
import json
import os
import re
import stat
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest
from check_source_imports import (
    PACKAGE,
    check_report_imports,
    is_in_package,
    read_imports,
    source_files,
)
from pydantic import ValidationError

import incident_platform.experiments.runs.prepare_evidence_batch as settings_build
import incident_platform.experiments.storage.batch_export as export_module
from incident_platform.contracts.baselines import B1
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import NOT_AN_OBJECT, violations_from_pydantic
from incident_platform.contracts.incident_reply import FINAL_RECOMMENDATION
from incident_platform.contracts.reply_check_codes import (
    EMPTY_COMPLETION,
    MISSING_REPLY_OUTCOME,
    UNDELIVERED_EVIDENCE_REFERENCE,
)
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_RUN_RECORD_KIND,
    EVIDENCE_RUN_SETTINGS_KIND,
    EvidenceRunRecord,
    EvidenceRunSettings,
    load_evidence_run_record_json,
    load_evidence_run_settings_json,
)
from incident_platform.experiments.inputs.input_hashes import ExperimentIdentityError
from incident_platform.experiments.runs.evidence_attempt import (
    INGESTION_REJECTED_EVENTS,
    AttemptEnvironment,
    DuplicateAttemptIdError,
    OutputCheck,
    config_incident_id,
    system_environment,
)
from incident_platform.experiments.runs.evidence_batch import (
    BatchPreflightError,
    EvidenceBatchPlan,
    PlannedInstance,
)
from incident_platform.experiments.runs.prepare_evidence_batch import (
    EvidenceRunPlan,
    build_evidence_run_settings,
)
from incident_platform.experiments.runs.run_evidence_cases import (
    CheckedEvidenceAttempt,
    CheckedEvidenceBatch,
    EvidenceAttemptLog,
    check_evidence_batch,
    run_checked_evidence_attempt,
    run_checked_evidence_batch,
)
from incident_platform.experiments.runs.run_from_evidence import B1Prompt, build_b1_request
from incident_platform.experiments.storage.batch_export import (
    ExportExistsError,
    ExportIntegrityError,
)
from incident_platform.experiments.storage.evidence_archive import (
    EVIDENCE_RESULT_KIND,
    check_evidence_run_archive,
    save_evidence_results,
)
from incident_platform.experiments.storage.publish_files import FINAL_RESULT_NAME, load_final_result
from incident_platform.experiments.storage.run_records import (
    ACTION_TRACE_KIND,
    EVIDENCE_RUN_MANIFEST_KIND,
    FAILURE_DETAILS_MISMATCH,
    FINAL_OUTCOME_MISMATCH,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_CANCELLED,
    SCENARIO_FACTOR_MISMATCH,
    SEED_SUPPORTED,
    SEED_UNKNOWN,
    SEED_UNSUPPORTED,
    SELF_RETRY,
    SHARED_SEED,
    STATUS_FAILURE_MISMATCH,
    UNSUPPORTED_SEED_RECORDED,
    CommonFactors,
    CostMeasurement,
    DeclaredSeedSupport,
    EvidenceRunManifest,
    ExperimentRecordError,
    FactorReference,
    InferenceFactor,
    MissingHash,
    RetryPolicy,
    load_evidence_run_manifest_json,
    load_trace_record_json,
    path_safe_id,
)
from incident_platform.inference import (
    AdapterResponse,
    CallRecorder,
    FakeInferenceAdapter,
    FakeReply,
    GenerationSettings,
    InferenceAdapter,
    InferenceLimits,
    InferencePort,
    InferenceRequest,
    ModelIdentity,
    PromptReference,
    ProviderError,
    RunContext,
)
from incident_platform.inference.model import (
    ADAPTER_FAILURE,
    CALL_CANCELLED,
    CALL_COMPLETED,
    INPUT_TOO_LARGE,
    INVALID_ADAPTER_RESPONSE,
    CallError,
    Measurement,
    ToolDeclaration,
    Usage,
)
from incident_platform.output.model import OutputKind
from incident_platform.scenario.case_sets import (
    AIR_HANDLER_FAN_FAULT,
    REPORTS_WITH_COPIES,
    SMOKE_IN_ROOM,
)
from incident_platform.scenario.catalog import (
    ScenarioInputSelectionError,
    ValidatedCatalog,
    load_seed_catalog,
)
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.run import select_scenario_run
from incident_platform.scenario.scheduler import SUBMISSION_REJECTED
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

REPO_SCENARIOS = Path(__file__).resolve().parents[5] / "scenarios"
CATALOG = load_seed_catalog(REPO_SCENARIOS)
SCENARIO_IDS = (SMOKE_IN_ROOM, AIR_HANDLER_FAN_FAULT)
CELLS = [(scenario_id, variant) for scenario_id in SCENARIO_IDS for variant in EVIDENCE_VARIANTS]
ORIGIN = datetime(2026, 10, 22, 2, 0, tzinfo=UTC)
PROMPT = B1Prompt(
    prompt=PromptReference(prompt_id="evidence_case_test", instruction_set="read_evidence"),
    system_text="Test prompt: return one structured output.",
)
LIMITS = InferenceLimits(
    max_input_chars=200_000,
    max_tools=4,
    max_output_chars=200_000,
    max_tool_requests=4,
    max_timeout_ms=60_000,
)
NO_RETRY = RetryPolicy(policy_version="no-retry", max_attempts=1, retry_on=())


def common_factors(
    *,
    retry: RetryPolicy = NO_RETRY,
    timeout_ms: int = 5_000,
    limits: InferenceLimits = LIMITS,
) -> CommonFactors:
    output_check_unavailable = "reply checks are unavailable in this test"
    return CommonFactors(
        model=ModelIdentity(
            provider="fake", model_id="fake-model", revision=None, revision_status="unavailable"
        ),
        inference=InferenceFactor(
            settings=GenerationSettings(
                settings_id="test_model_settings",
                temperature=0.0,
                top_p=None,
                max_output_tokens=1024,
                seed=None,
            ),
            timeout_ms=timeout_ms,
            retry=retry,
            limits=limits,
        ),
        tool_registry=FactorReference.not_applicable("this test setup has no tools"),
        sop=FactorReference.not_applicable("this test setup has no SOP tools"),
        digital_twin=FactorReference.not_applicable("this test setup has no Digital Twin tools"),
        output=OutputKind.REPORT,
        validator=FactorReference.unresolved(output_check_unavailable),
        evaluation=FactorReference.unresolved("scoring is unavailable in this test"),
    )


def make_plan(
    instances: tuple[tuple[str, str], ...] = ((SMOKE_IN_ROOM, "clean"),),
    *,
    repetitions: int = 1,
    seeds: tuple[int | None, ...] | None = None,
    retry: RetryPolicy = NO_RETRY,
    timeout_ms: int = 5_000,
    declared_seed_support: str = "unknown",
    limits: InferenceLimits = LIMITS,
) -> EvidenceBatchPlan:
    return EvidenceBatchPlan(
        suite_id="sample-raw-evidence-suite",
        batch_id="smoke-1",
        instances=tuple(
            PlannedInstance(scenario_id=sid, scenario_input_id="sensor_and_staff_reports", evidence_variant=variant)
            for sid, variant in instances
        ),
        repetitions=repetitions,
        seed_policy="test_seed_policy",
        declared_seed_support=cast(DeclaredSeedSupport, declared_seed_support),
        seeds=seeds if seeds is not None else (None,) * repetitions,
        common_factors=common_factors(retry=retry, timeout_ms=timeout_ms, limits=limits),
        prompt=PROMPT.prompt,
    )


def _with_run_start(plan: EvidenceBatchPlan) -> EvidenceRunPlan:
    settings = plan.model_dump(mode="json", exclude_unset=True)
    settings["common_factors"]["replay"] = {
        "origin_policy": "fixed-utc-start",
        "replay_origin": ORIGIN.isoformat(),
    }
    return EvidenceRunPlan.model_validate(settings)


def planned_settings(
    plan: EvidenceBatchPlan, catalog: ValidatedCatalog,
) -> tuple[EvidenceRunSettings, ...]:
    return build_evidence_run_settings(_with_run_start(plan), catalog)


def check_batch_setup(
    plan: EvidenceBatchPlan,
    configs: tuple[EvidenceRunSettings, ...],
    installed: AttemptEnvironment,
) -> None:
    check_evidence_batch(_with_run_start(plan), configs, installed)


async def run_evidence_batch(
    plan: EvidenceBatchPlan, installed: AttemptEnvironment, log: EvidenceAttemptLog,
) -> CheckedEvidenceBatch:
    return await run_checked_evidence_batch(_with_run_start(plan), installed, log)


def save_batch_results(
    directory: Path,
    *,
    plan: EvidenceBatchPlan,
    catalog: ValidatedCatalog,
    export_id: str,
    created_at: str,
    attempts: tuple[CheckedEvidenceAttempt, ...],
    missing_reason: str = "not executed in this batch",
) -> EvidenceRunManifest:
    return save_evidence_results(
        directory, plan=_with_run_start(plan), catalog=catalog, export_id=export_id,
        created_at=created_at, attempts=attempts, missing_reason=missing_reason,
    )


class StubValidator:
    """Record which run supplied each reply to the test validator."""

    def __init__(self, verdicts: Iterator[OutputCheck] | None = None) -> None:
        self._verdicts = verdicts
        self.calls: list[dict[str, object]] = []

    def validate(
        self,
        completion_text: str,
        *,
        run_id: str,
        incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck:
        self.calls.append(
            {"run_id": run_id, "incident_id": incident_id, "delivered": delivered_evidence_ids}
        )
        if self._verdicts is not None:
            return next(self._verdicts)
        return OutputCheck(is_valid=True, violation_codes=(), final_outcome=FINAL_RECOMMENDATION)


def ticking(start: float, step: float) -> Callable[[], float]:
    values = itertools.count()
    return lambda: start + step * next(values)


def environment(
    adapter: InferenceAdapter,
    validator: StubValidator | None = None,
    *,
    limits: InferenceLimits = LIMITS,
) -> AttemptEnvironment:
    ids = itertools.count(1)
    wall = itertools.count()

    def port_factory(recorder: CallRecorder) -> InferencePort:
        port_wall = itertools.count()
        return InferencePort(
            adapter,
            limits=limits,
            recorder=recorder,
            clock=lambda: ORIGIN + timedelta(milliseconds=next(port_wall)),
            monotonic=ticking(500.0, 0.001),
        )

    return AttemptEnvironment(
        catalog=CATALOG,
        prompt=PROMPT,
        port_factory=port_factory,
        validator=validator or StubValidator(),
        replay_origin=ORIGIN,
        new_id=lambda: f"id-{next(ids):04d}",
        clock=lambda: ORIGIN + timedelta(milliseconds=next(wall)),
        monotonic=ticking(100.0, 0.001),
    )


def delivered_ids(scenario_id: str, variant: str) -> set[str]:
    loaded = select_scenario_run(CATALOG, scenario_id, "sensor_and_staff_reports", variant)
    return {event.evidence_input.evidence_id for event in loaded.events}


async def one_attempt(
    reply: FakeReply,
    *,
    plan: EvidenceBatchPlan | None = None,
    validator: StubValidator | None = None,
    limits: InferenceLimits = LIMITS,
) -> tuple[CheckedEvidenceAttempt, FakeInferenceAdapter, EvidenceAttemptLog]:
    config = planned_settings(plan or make_plan(limits=limits), CATALOG)[0]
    adapter = FakeInferenceAdapter([reply])
    log = EvidenceAttemptLog()
    attempt = await run_checked_evidence_attempt(config, environment(adapter, validator, limits=limits), log)
    return attempt, adapter, log


# B1 uses the original evidence as its input.


@pytest.mark.parametrize(("scenario_id", "variant"), CELLS)
async def test_raw_evidence_request_contains_only_records_for_its_run(scenario_id: str, variant: str) -> None:
    validator = StubValidator()
    plan = make_plan(((scenario_id, variant),))
    attempt, adapter, _ = await one_attempt(FakeReply(completion_text="{}"), plan=plan, validator=validator)

    [request] = adapter.received
    system, user = request.messages
    assert system.content == PROMPT.system_text
    document = json.loads(user.content)
    assert set(document) == {"run_id", "incident_id", "evidence"}
    assert document["run_id"] == attempt.record.run_id
    scenario = select_scenario_run(CATALOG, scenario_id, "sensor_and_staff_reports", variant)
    assert {record["evidence_id"] for record in document["evidence"]} == {
        event.evidence_input.evidence_id for event in scenario.events
    }
    # Keep delivery details, case labels, state and expected answers out of the raw evidence request.
    text = user.content
    for forbidden in (
        attempt.record.scenario_instance_id,
        f'"{variant}"',
        '"event_id"',
        *(json.dumps(event.event_id) for event in scenario.events),
        "evidence_variant",
        "scenario_instance_id",
        "state_version",
        "expected_decision",
        "conflicts_with",
    ):
        assert forbidden not in text
    assert request.allowed_tools == ()
    assert request.context.state_version is None
    assert validator.calls == [
        {
            "run_id": attempt.record.run_id,
            "incident_id": attempt.record.incident_id,
            "delivered": frozenset(delivered_ids(scenario_id, variant)),
        }
    ]


def test_raw_evidence_does_not_import_state_and_runners_do_not_import_answers() -> None:
    state_readers = {
        # State-based agents and shared response contracts.
        "agents.adaptive", "agents.record_actions", "agents.checked_role_workflow",
        "agents.source_role_response", "agents.draft_state_routing", "agents.role_input",
        "agents.responses", "agents.role_settings", "agents.router",
        "agents.state_session", "agents.workflow", "agents.roles", "agents.source_roles",
        # State tools use their session to record changes. Sources support both input kinds.
        "tools.checked_state_sources", "tools.state_source_tools", "tools.tool_state",
        # Shared output readers and checks have separately tested raw and State paths.
        "output.reference_output", "output.full_acceptance", "output.full_model",
        "output.full_validator", "output.output_with_source_findings", "output.check_source_read_proofs",
        "output.payload_scope", "output.policy_handoff", "output.final_decision",
        "output.check_output_references",
        # Settings for cases with State and mixed request/response wiring.
        "experiments.inputs.benchmark_plan", "experiments.inputs.model_tool_settings",
        "experiments.runs.check_role_state_reply", "experiments.runs.check_tool_output",
        "experiments.runs.source_access_for_runs", "experiments.runs.model_tool_setup",
        "experiments.runs.model_calls", "experiments.runs.model_requests",
        "experiments.runs.tool_loop",
        # State runs and shared run entry points that choose a definite input kind.
        "experiments.runs.b4_progress", "experiments.runs.b4_wait_for_context",
        "experiments.runs.run_case", "experiments.runs.finish_case",
        "experiments.runs.paired_runner", "experiments.runs.role_runner",
        "experiments.runs.adaptive_workflow", "experiments.runs.run_from_state",
        "experiments.runs.run_tool_cases", "experiments.runs.save_state_for_run",
        "experiments.runs.simulate_roles",
        # State sources and run archives with checked State records.
        "experiments.commands.check_case_sources",
        "experiments.sources.case_sources", "tools.source_updates",
        "experiments.sources.refresh_state_sources", "experiments.sources.role_sources",
        "experiments.sources.source_check", "experiments.sources.source_reads",
        "tools.select_source_reads",
        "experiments.storage.archive", "experiments.storage.benchmark_archive",
        "experiments.storage.benchmark_history", "experiments.storage.benchmark_results",
        "experiments.storage.benchmark_state_history", "experiments.storage.check_original_run",
        "experiments.storage.check_saved_acceptance", "experiments.storage.paired_archive",
        "experiments.storage.paired_records", "experiments.storage.replay_roles",
        "experiments.storage.role_records", "experiments.storage.source_archive",
    }
    watched = tuple(f"{PACKAGE}.{name}" for name in ("experiments", "agents", "output", "tools"))
    sources = source_files()
    for package in watched:
        assert f"{package}.__init__" in sources
    for module in sources:
        if not any(is_in_package(module, package) for package in watched):
            continue
        check_report_imports(module)
        if module.removeprefix(f"{PACKAGE}.") not in state_readers:
            state_imports = {
                name for name in read_imports(module, include_type_imports=False)
                if is_in_package(name, f"{PACKAGE}.state")
            }
            assert not state_imports, (module, sorted(state_imports))


def test_runner_rejects_a_prompt_that_differs_from_the_saved_settings() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    other = PROMPT.model_copy(update={"prompt": PromptReference(prompt_id="other", instruction_set="read_evidence")})
    context = RunContext(run_id="r", trace_id="t", incident_id="i", state_version=None, role=None)
    with pytest.raises(ValueError, match="saved configuration"):
        build_b1_request(config=config, prompt=other, context=context, call_id="c", evidence=())


# --- one attempt: record, trace and failure classes (AC3, AC4) ------------------------


async def test_a_completed_attempt_records_its_run_trace_and_usage() -> None:
    plan = make_plan(seeds=(7,))
    attempt, _, log = await one_attempt(FakeReply(completion_text='{"ok": true}'), plan=plan)
    record = attempt.record

    assert log.attempts == (attempt,)
    assert (record.execution_status, record.failure_class, record.failure_details) == (
        RUN_COMPLETED,
        None,
        None,
    )
    assert record.final_outcome == FINAL_RECOMMENDATION
    assert record.configuration == B1
    assert record.config_id == "smoke_in_room.sensor_and_staff_reports.clean.rep1"
    # The fake adapter does not apply seeds, so no seed is recorded.
    assert (record.seed, record.seed_support) == (None, SEED_UNSUPPORTED)
    assert record.usage.agent_calls.value == record.usage.llm_calls.value == 1
    assert record.usage.tool_calls.value == record.usage.retrieval_calls.value == 0
    assert record.usage.input_tokens.value is None
    assert record.usage.provider_cost.availability == "unavailable"
    assert record.config_hash.status == "computed"
    [call] = attempt.artifacts.trace
    assert (call.context.run_id, call.context.trace_id, call.context.incident_id) == (
        record.run_id,
        record.trace_id,
        record.incident_id,
    )
    assert attempt.artifacts.raw_output == '{"ok": true}'
    assert record.artifact_refs.raw_output == f"runs/{record.run_id}/raw-output.txt"
    assert record.artifact_refs.validated_output is None
    assert attempt.artifacts.scenario_run["recorded"] is True


async def test_seed_support_is_unknown_without_a_response_and_not_requested_without_a_seed() -> None:
    no_seed, _, _ = await one_attempt(FakeReply(completion_text="{}"))
    assert no_seed.record.seed_support == "not_requested"

    failed, _, _ = await one_attempt(FakeReply(error=ProviderError(provider_code="down")))
    assert failed.record.seed_support == SEED_UNKNOWN


@pytest.mark.parametrize(
    ("reply", "status", "failure", "detail"),
    [
        (FakeReply(error=ProviderError(provider_code="rate_limited", retryable=True)),
         "failed", "provider_error", {"error_code": "PROVIDER_ERROR", "provider_code": "rate_limited"}),
        (FakeReply(error=RuntimeError("secret sk-test")), "failed", "provider_error",
         {"error_code": ADAPTER_FAILURE, "error_type": "RuntimeError"}),
        (FakeReply(hang=True), "timeout", "timeout", {"error_code": "TIMEOUT"}),
        (FakeReply(completion_text=None), "failed", "invalid_output",
         {"violation_codes": [EMPTY_COMPLETION]}),
    ],
)
async def test_failed_attempts_keep_their_failure_class(
    reply: FakeReply, status: str, failure: str, detail: dict[str, object]
) -> None:
    # Only the deliberate hang tests a deadline; other replies test failure classification.
    plan = make_plan(timeout_ms=20) if reply.hang else make_plan()
    attempt, _, log = await one_attempt(reply, plan=plan)
    record = attempt.record

    assert (record.execution_status, record.failure_class) == (status, failure)
    assert record.failure_details is not None
    assert detail.items() <= record.failure_details.items()
    assert record.final_outcome is None
    assert "sk-test" not in json.dumps(record.model_dump(mode="json"))
    assert log.attempts == (attempt,)


async def test_invalid_output_records_the_validator_codes() -> None:
    verdicts = iter([OutputCheck(False, (UNDELIVERED_EVIDENCE_REFERENCE,), None)])
    attempt, _, _ = await one_attempt(
        FakeReply(completion_text='{"x": 1}'), validator=StubValidator(verdicts)
    )

    assert (attempt.record.execution_status, attempt.record.failure_class) == (RUN_FAILED, "invalid_output")
    assert attempt.record.failure_details == {"violation_codes": [UNDELIVERED_EVIDENCE_REFERENCE]}
    # The invalid output itself is saved for analysis, not discarded.
    assert attempt.artifacts.raw_output == '{"x": 1}'


async def test_a_request_rejected_by_the_port_is_no_llm_call() -> None:
    limits = LIMITS.model_copy(update={"max_input_chars": 10})
    attempt, adapter, _ = await one_attempt(FakeReply(completion_text="{}"), limits=limits)
    record = attempt.record

    assert (record.failure_class, record.failure_details) == (
        "inference_rejected",
        {"call_status": "rejected", "error_code": INPUT_TOO_LARGE, "error_type": None,
         "provider_code": None, "retryable": None},
    )
    assert adapter.received == []
    assert (record.usage.agent_calls.value, record.usage.llm_calls.value) == (1, 0)


class MalformedResponseAdapter:
    """The provider answered, but the adapter returned a malformed response."""

    provider = "fake"

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.calls += 1
        return cast(AdapterResponse, {"completion_text": "{}"})


async def test_a_malformed_response_after_the_call_is_still_one_llm_call() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    adapter = MalformedResponseAdapter()

    attempt = await run_checked_evidence_attempt(config, environment(adapter), EvidenceAttemptLog())

    record = attempt.record
    assert record.failure_details is not None
    assert (record.failure_class, record.failure_details["error_code"]) == (
        "inference_rejected", INVALID_ADAPTER_RESPONSE)
    assert adapter.calls == 1
    assert (record.usage.agent_calls.value, record.usage.llm_calls.value) == (1, 1)


async def test_a_changed_case_revision_is_rejected_before_inference() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    broken = EvidenceRunSettings.model_validate(
        {**config.model_dump(exclude_unset=True), "scenario": {**config.scenario.model_dump(), "scenario_input_id": "different_reports"}}
    )
    adapter = FakeInferenceAdapter([])
    log = EvidenceAttemptLog()

    with pytest.raises(BatchPreflightError, match="the settings ID does not match the planned case"):
        await run_checked_evidence_attempt(broken, environment(adapter), log)
    assert log.attempts == ()
    assert adapter.received == []


async def test_cancellation_is_recorded_and_then_propagates() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    log = EvidenceAttemptLog()
    task = asyncio.create_task(run_checked_evidence_attempt(config, environment(adapter), log))
    await asyncio.wait_for(adapter.call_started(0).wait(), timeout=3)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [attempt] = log.attempts
    assert (attempt.record.execution_status, attempt.record.failure_class) == (RUN_CANCELLED, RUN_FAILURE_CANCELLED)
    assert attempt.record.failure_details == {"stage": "inference"}
    assert [call.status for call in attempt.artifacts.trace] == [CALL_CANCELLED]


class FailingLog(EvidenceAttemptLog):
    def reserve(self, run_id: str, trace_id: str) -> None:
        pass

    def add(self, attempt: CheckedEvidenceAttempt) -> None:
        raise RuntimeError("log unavailable")


class CancellingLog(EvidenceAttemptLog):
    """Raise a cancellation while saving the cancelled run."""

    def reserve(self, run_id: str, trace_id: str) -> None:
        pass

    def add(self, attempt: CheckedEvidenceAttempt) -> None:
        raise asyncio.CancelledError("log replacement")


@pytest.mark.parametrize(("log", "error_name"), [
    pytest.param(FailingLog(), "RuntimeError", id="log-fails"),
    pytest.param(CancellingLog(), "CancelledError", id="log-is-cancelled"),
])
async def test_log_error_keeps_the_original_run_cancellation(log, error_name) -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    task = asyncio.create_task(run_checked_evidence_attempt(config, environment(adapter), log))
    await asyncio.wait_for(adapter.call_started(0).wait(), timeout=3)

    task.cancel("original cancellation")
    with pytest.raises(asyncio.CancelledError) as caught:
        await task

    assert caught.value.args == ("original cancellation",)
    assert any(error_name in note for note in getattr(caught.value, "__notes__", []))


@pytest.mark.parametrize("bad_id", [7, "id:with-colon", "not a stable id"])
async def test_attempt_ids_must_be_path_safe_stable_ids(bad_id: object) -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    env = environment(FakeInferenceAdapter([]))
    unsafe = AttemptEnvironment(**{**env.__dict__, "new_id": lambda: cast(str, bad_id)})

    with pytest.raises((TypeError, ValueError)):
        await run_checked_evidence_attempt(config, unsafe, EvidenceAttemptLog())


# --- batch, retries, reruns and export (AC2, AC3) -------------------------------------


async def test_a_retry_is_a_new_run_linked_to_the_failed_one() -> None:
    retry = RetryPolicy(policy_version="retry_provider_error", max_attempts=2, retry_on=("provider_error",))
    plan = make_plan(retry=retry)
    adapter = FakeInferenceAdapter(
        [FakeReply(error=ProviderError(provider_code="down")), FakeReply(completion_text="{}")]
    )
    log = EvidenceAttemptLog()

    result = await run_evidence_batch(plan, environment(adapter), log)

    first, second = (attempt.record for attempt in result.attempts)
    assert (first.failure_class, second.execution_status) == ("provider_error", RUN_COMPLETED)
    assert second.retry_of_run_id == first.run_id != second.run_id
    assert first.config_id == second.config_id


async def test_retries_stop_at_the_attempt_limit() -> None:
    retry = RetryPolicy(policy_version="retry_after_timeout", max_attempts=2, retry_on=("timeout",))
    plan = make_plan(retry=retry, timeout_ms=20)
    adapter = FakeInferenceAdapter([FakeReply(hang=True), FakeReply(hang=True)])

    result = await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())

    assert [attempt.record.failure_class for attempt in result.attempts] == ["timeout", "timeout"]


async def test_fake_provider_completes_and_exports_the_full_case_set(tmp_path: Path) -> None:
    plan = make_plan(tuple(CELLS), repetitions=3, seeds=(1, 2, 3))
    configs = planned_settings(plan, CATALOG)
    assert len(configs) == 36
    adapter = FakeInferenceAdapter(
        [FakeReply(completion_text=f'{{"n": {index}}}') for index in range(36)]
    )
    log = EvidenceAttemptLog()

    result = await run_evidence_batch(plan, environment(adapter), log)
    manifest = save_batch_results(
        tmp_path / "export",
        export_id="smoke-export-1",
        created_at="2026-10-22T02:00:00Z",
        plan=plan,
        catalog=CATALOG,
        attempts=result.attempts,
    )

    assert manifest.planned_run_count == len(manifest.runs) == 36
    assert manifest.missing_or_unexecuted == ()
    assert manifest.batch_kind == "evidence_check"
    for entry in manifest.artifact_index:
        content = (tmp_path / "export" / entry.path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == entry.sha256
    stored = json.loads((tmp_path / "export" / "manifest.json").read_text(encoding="utf-8"))
    assert EvidenceRunManifest.model_validate(stored) == manifest
    record = json.loads((tmp_path / "export" / manifest.runs[0]).read_text(encoding="utf-8"))
    assert EvidenceRunRecord.model_validate(record) == result.attempts[0].record


async def test_a_cancelled_batch_exports_its_unexecuted_runs(tmp_path: Path) -> None:
    plan = make_plan(repetitions=3)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}"), FakeReply(hang=True)])
    log = EvidenceAttemptLog()
    task = asyncio.create_task(run_evidence_batch(plan, environment(adapter), log))
    await adapter.call_started(1).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    manifest = save_batch_results(
        tmp_path / "export",
        export_id="cancelled-1",
        created_at="2026-10-22T02:00:00Z",
        plan=plan,
        catalog=CATALOG,
        attempts=log.attempts,
        missing_reason="batch cancelled before this run",
    )

    assert [run.split("/")[1] for run in manifest.runs] == [a.record.run_id for a in log.attempts]
    assert [a.record.execution_status for a in log.attempts] == [RUN_COMPLETED, RUN_CANCELLED]
    assert [missing.config_id for missing in manifest.missing_or_unexecuted] == [
        "smoke_in_room.sensor_and_staff_reports.clean.rep3"
    ]


async def test_repeat_run_keeps_the_same_settings_and_saves_both_outputs() -> None:
    plan = make_plan()
    assert planned_settings(plan, CATALOG) == planned_settings(plan, CATALOG)
    config = planned_settings(plan, CATALOG)[0]
    adapter = FakeInferenceAdapter([FakeReply(completion_text="first"), FakeReply(completion_text="second")])
    env = environment(adapter)
    log = EvidenceAttemptLog()

    first = await run_checked_evidence_attempt(config, env, log)
    second = await run_checked_evidence_attempt(config, env, EvidenceAttemptLog())

    first_sent, second_sent = (request.messages for request in adapter.received)
    # The run_id is the one declared per-attempt slot of the model-visible input
    # (output binding, #88); everything else the provider receives is identical.
    assert first.record.run_id != second.record.run_id
    assert first_sent[0] == second_sent[0]
    assert first_sent[1].content.replace(first.record.run_id, "<run>") == (
        second_sent[1].content.replace(second.record.run_id, "<run>")
    )
    assert json.loads(first_sent[1].content)["incident_id"] == config_incident_id(config)
    assert (first.artifacts.raw_output, second.artifacts.raw_output) == ("first", "second")


def test_an_export_never_overwrites_files(tmp_path: Path) -> None:
    (tmp_path / "old.json").write_text("{}", encoding="utf-8")
    plan = make_plan()
    with pytest.raises(ExportExistsError):
        save_batch_results(
            tmp_path, export_id="e", created_at="2026-10-22T02:00:00Z", plan=plan,
            catalog=CATALOG, attempts=(),
        )


def test_a_manifest_rejects_unplanned_attempts_and_needs_a_plan() -> None:
    from incident_platform.experiments.storage.batch_export import _build_manifest as build_manifest

    with pytest.raises(ValueError, match="not the planned batch"):
        build_manifest(
            plan=make_plan(), export_id="e", created_at="2026-10-22T02:00:00Z", configs=(),
            attempts=(),
            artifact_index=(), missing_reason="x",
        )


async def test_a_manifest_rejects_attempts_from_another_plan() -> None:
    from incident_platform.experiments.storage.batch_export import _build_manifest as build_manifest

    attempt, _, _ = await one_attempt(FakeReply(completion_text="{}"))
    other_plan = make_plan(((AIR_HANDLER_FAN_FAULT, "clean"),))
    other = planned_settings(other_plan, CATALOG)
    with pytest.raises(ValueError, match="unplanned"):
        build_manifest(
            plan=other_plan, export_id="e", created_at="2026-10-22T02:00:00Z", configs=other,
            attempts=(attempt,), artifact_index=(), missing_reason="x",
        )


def test_the_system_environment_uses_real_clocks() -> None:
    env = system_environment(
        catalog=CATALOG,
        prompt=PROMPT,
        port_factory=lambda recorder: InferencePort(FakeInferenceAdapter([]), limits=LIMITS),
        validator=StubValidator(),
        replay_origin=ORIGIN,
        new_id=lambda: "id-1",
    )
    assert env.clock().tzinfo is not None
    assert env.monotonic() >= 0


# --- record invariants ---------------------------------------------------------------


def codes_of(factory: Callable[[], object]) -> list[str]:
    with pytest.raises(ValidationError) as caught:
        factory()
    return [violation.code for violation in violations_from_pydantic(caught.value)]


def run_record_document(**changes: object) -> dict[str, object]:
    document: dict[str, object] = {
        "schema_id": EVIDENCE_RUN_RECORD_KIND,
        "run_id": "run-1", "config_id": "cfg-1", "suite_id": "s", "batch_id": "b",
        "configuration": B1,
        "config_hash": MissingHash.unavailable("hash not checked").model_dump(),
        "comparison_inputs_hash": MissingHash.unavailable("hash not checked").model_dump(),
        "scenario_id": SMOKE_IN_ROOM, "scenario_input_id": "sensor_and_staff_reports",
        "scenario_instance_id": "smoke_in_room.clean", "evidence_variant": BASE_REPORTS,
        "repetition_index": 1, "seed": None, "seed_support": SEED_UNKNOWN,
        "trace_id": "trace-1", "incident_id": "incident-1",
        "started_at": "2026-10-22T02:00:00Z", "finished_at": "2026-10-22T02:00:01Z",
        "duration_ms": 1000, "execution_status": "completed",
        "final_outcome": "final_recommendation",
        "failure_class": None, "failure_details": None, "retry_of_run_id": None,
        "artifact_refs": {"raw_output": None, "validated_output": None,
                          "trace": "runs/run-1/trace.json"},
        "usage": {
            name: {"value": None, "availability": "unavailable", "reason": "not-reported"}
            for name in ("agent_calls", "llm_calls", "tool_calls", "retrieval_calls",
                         "input_tokens", "output_tokens", "provider_latency_ms")
        } | {"provider_cost": CostMeasurement.unavailable("n/a").model_dump()},
    }
    document.update(changes)
    return document


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"failure_class": "provider_error", "failure_details": {}}, STATUS_FAILURE_MISMATCH),
        ({"execution_status": "failed"}, STATUS_FAILURE_MISMATCH),
        ({"execution_status": "failed", "failure_class": "timeout", "failure_details": {}},
         STATUS_FAILURE_MISMATCH),
        ({"execution_status": "failed", "failure_class": "provider_error", "failure_details": None},
         FAILURE_DETAILS_MISMATCH),
        ({"execution_status": "cancelled", "failure_class": "cancelled", "failure_details": {},
          "final_outcome": "human_handoff"}, FINAL_OUTCOME_MISMATCH),
        ({"final_outcome": None}, FINAL_OUTCOME_MISMATCH),
        ({"seed": 7, "seed_support": SEED_UNSUPPORTED}, UNSUPPORTED_SEED_RECORDED),
        ({"retry_of_run_id": "run-1"}, SELF_RETRY),
    ],
)
def test_run_records_are_internally_consistent(changes: dict[str, object], code: str) -> None:
    assert code in codes_of(lambda: EvidenceRunRecord.model_validate(run_record_document(**changes)))


@pytest.mark.parametrize(
    "path", ["/etc/passwd", "runs/../secret", "..", "runs/a b", "runs/a:b"]
)
def test_artifact_paths_stay_inside_the_export(path: str) -> None:
    refs = {"raw_output": None, "validated_output": None, "trace": path}
    with pytest.raises(ValidationError):
        EvidenceRunRecord.model_validate(run_record_document(artifact_refs=refs))


@pytest.mark.parametrize(
    ("factory", "code"),
    [
        (lambda: FactorReference(status="resolved", identity="x", version=None, reason=None),
         "INVALID_FACTOR_REFERENCE"),
        (lambda: FactorReference(status="unresolved", identity=None, version=None, reason=None),
         "INVALID_FACTOR_REFERENCE"),
        (lambda: CostMeasurement(amount="0.12", currency=None, availability="reported", reason=None),
         "INVALID_COST_MEASUREMENT"),
        (lambda: CostMeasurement(amount=None, currency=None, availability="unavailable", reason=None),
         "INVALID_COST_MEASUREMENT"),
        (lambda: RetryPolicy(policy_version="r", max_attempts=2, retry_on=("timeout", "timeout")),
         "DUPLICATE_RETRY_CLASS"),
        (lambda: RetryPolicy(policy_version="r", max_attempts=2, retry_on=("cancelled",)),
         "UNRETRYABLE_FAILURE_CLASS"),
        (lambda: RetryPolicy(policy_version="r", max_attempts=2, retry_on=("runner_error",)),
         "UNRETRYABLE_FAILURE_CLASS"),
        (lambda: make_plan(repetitions=2, seeds=(1,)), "SEED_SCHEDULE_MISMATCH"),
        (lambda: make_plan(((SMOKE_IN_ROOM, "clean"), (SMOKE_IN_ROOM, "clean"))),
         "DUPLICATE_INSTANCE"),
    ],
)
def test_record_parts_reject_unexplained_or_inconsistent_values(
    factory: Callable[[], object], code: str
) -> None:
    assert code in codes_of(factory)


def test_resolved_factors_and_reported_costs_are_accepted() -> None:
    assert FactorReference.resolved("structured_output", "state_output").status == "resolved"
    cost = CostMeasurement(amount="0.12", currency="USD", availability="reported", reason=None)
    assert cost.amount == "0.12"


def test_a_shared_seed_is_rejected() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    document = config.model_dump(exclude_unset=True)
    document["common_factors"]["inference"]["settings"]["seed"] = 3
    assert SHARED_SEED in codes_of(lambda: EvidenceRunSettings.model_validate(document))


def test_manifest_entries_are_unique() -> None:
    entry = {"path": "a.json", "sha256": "0" * 64}
    document = {
        "schema_id": EVIDENCE_RUN_MANIFEST_KIND,
        "export_id": "e", "suite_id": "s", "batch_id": "b", "batch_kind": "evidence_check",
        "created_at": "2026-10-22T02:00:00Z", "planned_run_count": 1,
        "config_refs": ["configs/c.json"], "runs": [], "artifact_index": [entry, entry],
        "result_refs": [], "missing_or_unexecuted": [],
    }
    assert "DUPLICATE_MANIFEST_ENTRY" in codes_of(lambda: EvidenceRunManifest.model_validate(document))


def test_path_safe_ids_reject_colons() -> None:
    assert path_safe_id("run-1") == "run-1"
    with pytest.raises(ValueError):
        path_safe_id("run:1")


# --- defensive paths -----------------------------------------------------------------


async def test_a_loaded_instance_must_match_the_configuration() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    mismatched = EvidenceRunSettings.model_validate(
        {**config.model_dump(exclude_unset=True),
         "scenario": {**config.scenario.model_dump(), "scenario_instance_id": "other-instance"}}
    )

    adapter = FakeInferenceAdapter([])
    log = EvidenceAttemptLog()
    with pytest.raises(ExperimentIdentityError) as caught:
        await run_checked_evidence_attempt(mismatched, environment(adapter), log)
    assert {issue.code for issue in caught.value.violations} == {SCENARIO_FACTOR_MISMATCH}
    assert log.attempts == () and adapter.received == []


async def test_cancellation_during_scenario_replay_is_recorded() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    log = EvidenceAttemptLog()
    task = asyncio.create_task(run_checked_evidence_attempt(config, environment(FakeInferenceAdapter([])), log))
    await asyncio.sleep(0)  # the attempt is now inside scenario loading

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [attempt] = log.attempts
    assert attempt.record.failure_details == {"stage": "scenario"}
    assert attempt.artifacts.scenario_run["recorded"] is False
    assert attempt.artifacts.reasoning_input is None


@pytest.mark.parametrize(
    ("clock", "monotonic", "message"),
    [
        (lambda: ORIGIN.replace(tzinfo=None), ticking(1.0, 1.0), "timezone-aware"),
        (lambda: ORIGIN, ticking(1.0, -1.0), "monotonic clock"),
    ],
)
async def test_broken_attempt_clocks_are_programming_errors(
    clock: Callable[[], datetime], monotonic: Callable[[], float], message: str
) -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    env = environment(FakeInferenceAdapter([FakeReply(completion_text="{}")]))
    broken = AttemptEnvironment(**{**env.__dict__, "clock": clock, "monotonic": monotonic})

    with pytest.raises(ValueError, match=message):
        await run_checked_evidence_attempt(config, broken, EvidenceAttemptLog())


def test_internal_guards_reject_impossible_inputs() -> None:
    from incident_platform.experiments.runs import evidence_attempt as runner
    from incident_platform.inference import InferenceResult

    with pytest.raises(ValueError, match="not JSON-exportable"):
        runner._json_object({"value": object()})
    inconsistent = InferenceResult.model_construct(status="timeout", error=None)
    with pytest.raises(ValueError, match="must carry an error"):
        runner._call_error_details(inconsistent)


# --- self-review regressions (#78) ---------------------------------------------------


async def test_an_ingestion_rejection_fails_the_attempt_instead_of_shrinking_b1_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.ingestion.service import EvidenceIngestionService
    from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult

    original = EvidenceIngestionService.submit

    async def reject_heat(
        self: EvidenceIngestionService, submission: EvidenceSubmission
    ) -> SubmissionResult:
        if submission.evidence_input.evidence_id == "ev-hd-201-high":
            return SubmissionResult(SUBMISSION_REJECTED, {"code": "SIMULATED_REJECTION"})
        return await original(self, submission)

    monkeypatch.setattr(EvidenceIngestionService, "submit", reject_heat)
    attempt, adapter, _ = await one_attempt(FakeReply(completion_text="{}"))

    assert (attempt.record.execution_status, attempt.record.failure_class) == (RUN_FAILED, "scenario_failed")
    assert attempt.record.failure_details == {
        "code": INGESTION_REJECTED_EVENTS,
        "events": [{"event_id": "deliver_high_heat_reading", "sequence": 2, "detail": {"code": "SIMULATED_REJECTION"}}],
    }
    assert adapter.received == []


class ExplodingValidator:
    def validate(
        self,
        completion_text: str,
        *,
        run_id: str,
        incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck:
        raise KeyError("validator bug")


ODD_NAME = "Odd name " + "x" * 200


class OddlyNamedValidator(ExplodingValidator):
    def validate(
        self,
        completion_text: str,
        *,
        run_id: str,
        incident_id: str,
        delivered_evidence_ids: frozenset[str],
    ) -> OutputCheck:
        # Class names may contain spaces and be of any length (CPython refuses only
        # names that are not UTF-8 encodable).
        raise type(ODD_NAME, (Exception,), {})()


@pytest.mark.parametrize(("validator", "error_type", "error_name", "saved_name"), [
    pytest.param(ExplodingValidator(), KeyError, "KeyError", "KeyError", id="normal-name"),
    pytest.param(OddlyNamedValidator(), Exception, ODD_NAME, ("Odd-name-" + "x" * 200)[:128],
                 id="name-with-spaces-and-over-limit"),
])
async def test_validation_error_is_saved_before_it_reaches_caller(
    validator, error_type, error_name, saved_name,
) -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    env = environment(FakeInferenceAdapter([FakeReply(completion_text="{}")]))
    broken = AttemptEnvironment(**{**env.__dict__, "validator": validator})
    log = EvidenceAttemptLog()

    with pytest.raises(error_type) as raised:
        await run_checked_evidence_attempt(config, broken, log)

    [attempt] = log.attempts
    assert (attempt.record.execution_status, attempt.record.failure_class) == (RUN_FAILED, "runner_error")
    assert attempt.record.failure_details == {"stage": "validation", "error_type": saved_name}
    assert type(raised.value).__name__ == error_name
    assert attempt.artifacts.raw_output == "{}"


async def test_a_port_setup_error_stops_before_reserving_a_run() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    env = environment(FakeInferenceAdapter([]))

    def failing_factory(recorder: CallRecorder) -> InferencePort:
        raise RuntimeError("cannot build port")

    broken = AttemptEnvironment(**{**env.__dict__, "port_factory": failing_factory})
    log = EvidenceAttemptLog()

    with pytest.raises(RuntimeError):
        await run_checked_evidence_attempt(config, broken, log)

    assert log.attempts == ()


async def test_a_failing_log_is_noted_on_the_propagating_error() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])

    with pytest.raises(RuntimeError, match="log unavailable") as caught:
        await run_checked_evidence_attempt(config, environment(adapter), FailingLog())

    assert any("could not record attempt" in note for note in getattr(caught.value, "__notes__", []))


async def test_an_applied_seed_is_recorded_as_effective() -> None:
    plan = make_plan(seeds=(7,), declared_seed_support=SEED_SUPPORTED)
    config = planned_settings(plan, CATALOG)[0]
    adapter = FakeInferenceAdapter(
        [FakeReply(completion_text="{}")],
        supported_settings=frozenset({"temperature", "top_p", "max_output_tokens", "seed"}),
    )

    attempt = await run_checked_evidence_attempt(config, environment(adapter), EvidenceAttemptLog())

    assert (attempt.record.seed, attempt.record.seed_support) == (7, SEED_SUPPORTED)
    assert config.randomness.declared_seed_support == SEED_SUPPORTED


def test_a_batch_without_seed_support_cannot_request_seeds() -> None:
    plan = make_plan(seeds=(7,), declared_seed_support=SEED_UNSUPPORTED)
    with pytest.raises(ExperimentRecordError) as caught:
        planned_settings(plan, CATALOG)
    assert "SEED_NOT_SUPPORTED" in {issue.code for issue in caught.value.violations}


async def test_a_valid_output_without_a_final_outcome_is_invalid() -> None:
    verdicts = iter([OutputCheck(True, (), None)])
    attempt, _, _ = await one_attempt(FakeReply(completion_text="{}"), validator=StubValidator(verdicts))

    assert attempt.record.failure_details == {"violation_codes": [MISSING_REPLY_OUTCOME]}


async def completed_attempts(count: int) -> CheckedEvidenceBatch:
    plan = make_plan(repetitions=count)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(count)])
    return await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())


async def test_a_failed_export_leaves_nothing_and_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = await completed_attempts(2)
    target = tmp_path / "export"
    original_sync = os.fsync
    saved_files = itertools.count()

    def disk_full_on_third_sync(file_number: int) -> None:
        if next(saved_files) == 2:
            raise OSError(28, "No space left on device")
        original_sync(file_number)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", disk_full_on_third_sync)
        with pytest.raises(OSError, match="No space left on device"):
            save_batch_results(target, export_id="e1", created_at="2026-10-22T02:00:00Z",
                               plan=result.plan, catalog=CATALOG, attempts=result.attempts)

    assert list(tmp_path.iterdir()) == []
    manifest = save_batch_results(target, export_id="e1", created_at="2026-10-22T02:00:00Z",
                                  plan=result.plan, catalog=CATALOG, attempts=result.attempts)
    assert (target / "manifest.json").exists() and len(manifest.runs) == 2


async def test_an_existing_empty_directory_is_a_valid_target_but_a_file_is_not(tmp_path: Path) -> None:
    result = await completed_attempts(1)
    (tmp_path / "empty").mkdir()
    save_batch_results(tmp_path / "empty", export_id="e1", created_at="2026-10-22T02:00:00Z",
                       plan=result.plan, catalog=CATALOG, attempts=result.attempts)
    assert (tmp_path / "empty" / "manifest.json").exists()

    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(ExportExistsError):
        save_batch_results(tmp_path / "file", export_id="e2", created_at="2026-10-22T02:00:00Z",
                           plan=result.plan, catalog=CATALOG, attempts=result.attempts)


def test_one_manifest_covers_one_batch() -> None:
    from incident_platform.experiments.storage.batch_export import _build_manifest as build_manifest

    first = planned_settings(make_plan(), CATALOG)
    other_plan = make_plan(((AIR_HANDLER_FAN_FAULT, "clean"),)).model_copy(
        update={"batch_id": "other-batch"}
    )
    with pytest.raises(ValueError, match="not the planned batch"):
        build_manifest(
            plan=make_plan(), export_id="e", created_at="2026-10-22T02:00:00Z",
            configs=first + planned_settings(other_plan, CATALOG),
            attempts=(), artifact_index=(), missing_reason="x",
        )


@pytest.mark.parametrize(
    ("plan", "message"),
    [
        (make_plan(timeout_ms=LIMITS.max_timeout_ms + 1), "port ceiling"),
        (make_plan().model_copy(
            update={"common_factors": common_factors().model_copy(update={
                "model": ModelIdentity(provider="other", model_id="m", revision=None,
                                       revision_status="unavailable")})}),
         "does not match the adapter"),
    ],
)
async def test_preflight_rejects_a_batch_the_port_would_refuse(
    plan: EvidenceBatchPlan, message: str
) -> None:
    from incident_platform.experiments.runs.evidence_batch import BatchPreflightError

    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    log = EvidenceAttemptLog()

    with pytest.raises(BatchPreflightError, match=message):
        await run_evidence_batch(plan, environment(adapter), log)

    assert log.attempts == () and adapter.received == []


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        # Thien's shape: the same run ID twice ran both provider calls, then the export
        # failed. The incident ID comes from the saved settings.
        (["same-run", "trace-a", "call-a", "same-run", "trace-b"], "run ID 'same-run'"),
        # Run IDs name export directories, so case-only differences collide too.
        (["Run-1", "trace-a", "call-a", "run-1", "trace-b"], "run ID 'run-1'"),
        (["run-1", "trace-a", "call-a", "run-2", "trace-a"], "trace ID 'trace-a'"),
    ],
    ids=["same-run-id", "run-id-by-case", "same-trace-id"],
)
async def test_a_repeated_attempt_id_stops_the_batch_before_its_calls(
    ids: list[str], message: str
) -> None:
    plan = make_plan(repetitions=2)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 2)
    source = iter(ids)
    env = AttemptEnvironment(**{**environment(adapter).__dict__, "new_id": lambda: next(source)})
    log = EvidenceAttemptLog()

    with pytest.raises(DuplicateAttemptIdError, match=message):
        await run_evidence_batch(plan, env, log)

    assert len(log.attempts) == 1 and len(adapter.received) == 1


def test_the_incident_identity_is_stable_per_config_and_reveals_no_condition() -> None:
    plan = make_plan(((SMOKE_IN_ROOM, "conflicting"),), repetitions=2)
    configs = planned_settings(plan, CATALOG)

    identities = [config_incident_id(config) for config in configs]

    assert identities == [config_incident_id(config) for config in configs]
    assert len(set(identities)) == 2
    assert all("conflicting" not in identity and "fire" not in identity for identity in identities)


def test_run_settings_record_the_model_output_limit() -> None:
    tighter = LIMITS.model_copy(update={"max_output_chars": 1_000})
    loose = planned_settings(make_plan(), CATALOG)[0]
    tight = planned_settings(make_plan(limits=tighter), CATALOG)[0]

    assert loose != tight
    assert loose.model_dump()["common_factors"]["inference"]["limits"]["max_output_chars"] == 200_000
    assert tight.model_dump()["common_factors"]["inference"]["limits"]["max_output_chars"] == 1_000


def _other_batch() -> tuple[EvidenceRunSettings, ...]:
    return planned_settings(make_plan().model_copy(update={"batch_id": "smoke-2"}), CATALOG)


OTHER_PROMPT = B1Prompt(
    prompt=PromptReference(prompt_id="evidence_case_test", instruction_set="read_with_different_rules"),
    system_text=PROMPT.system_text,
)


@pytest.mark.parametrize(
    ("configs", "prompt", "message"),
    [
        (lambda: (), PROMPT, "not the planned batch"),
        (lambda: planned_settings(make_plan(), CATALOG) + _other_batch(), PROMPT, "not the planned batch"),
        (lambda: planned_settings(make_plan(), CATALOG) * 2, PROMPT, "more than once"),
        (lambda: planned_settings(make_plan(), CATALOG), OTHER_PROMPT, "prompt does not match"),
    ],
    ids=["empty", "mixed-batches", "duplicate-config-ids", "prompt-mismatch"],
)
async def test_preflight_rejects_a_batch_that_cannot_run_as_one(
    configs: Callable[[], tuple[EvidenceRunSettings, ...]], prompt: B1Prompt, message: str
) -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env = AttemptEnvironment(**{**environment(adapter).__dict__, "prompt": prompt})
    log = EvidenceAttemptLog()

    with pytest.raises(BatchPreflightError, match=message):
        check_batch_setup(make_plan(), configs(), env)

    assert log.attempts == () and adapter.received == []


def _drifted(change: Callable[[EvidenceRunSettings], EvidenceRunSettings]) -> tuple[EvidenceRunSettings, ...]:
    first, second = planned_settings(make_plan(repetitions=2), CATALOG)
    return first, change(second)


def _common(config: EvidenceRunSettings, **update: object) -> EvidenceRunSettings:
    return config.model_copy(
        update={"common_factors": config.common_factors.model_copy(update=update)})


OTHER_MODEL = ModelIdentity(
    provider="fake", model_id="different-model", revision=None, revision_status="unavailable")
OTHER_RETRY = RetryPolicy(policy_version="retry_after_timeout", max_attempts=2, retry_on=("timeout",))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: _common(c, model=OTHER_MODEL), "common_factors.model.model_id differs"),
        (lambda c: _common(c, inference=c.common_factors.inference.model_copy(
            update={"retry": OTHER_RETRY})), "common_factors.inference.retry.policy_version differs"),
        (lambda c: _common(c, sop=FactorReference.resolved("other-sop", "different_procedure")),
         "common_factors.sop.status differs"),
        (lambda c: c.model_copy(update={"randomness": c.randomness.model_copy(
            update={"seed_policy": "other-seeds"})}), "randomness.seed_policy differs"),
        (lambda c: c.model_copy(update={"comparison_inputs_hash":
                                        MissingHash.unavailable("other reason")}),
         "comparison_inputs_hash.status differs"),
    ],
    ids=["model", "retry-policy", "sop-source", "seed-policy", "fingerprint"],
)
async def test_preflight_rejects_drift_in_the_comparison_factors(
    change: Callable[[EvidenceRunSettings], EvidenceRunSettings], message: str
) -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 2)
    log = EvidenceAttemptLog()

    with pytest.raises(BatchPreflightError, match=message):
        check_batch_setup(make_plan(repetitions=2), _drifted(change), environment(adapter))

    assert log.attempts == () and adapter.received == []


TWO_FAMILIES = ((SMOKE_IN_ROOM, "clean"), (AIR_HANDLER_FAN_FAULT, "clean"))


def _seeded_plan() -> EvidenceBatchPlan:
    return make_plan(
        TWO_FAMILIES, repetitions=2, seeds=(11, 12), declared_seed_support=SEED_SUPPORTED)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda configs: configs[:-1], "matrix is incomplete"),
        (lambda configs: (*configs, configs[0].model_copy(update={"config_id": "cfg-copy"})),
         "planned more than once"),
        (lambda configs: configs[1:], "matrix is incomplete"),
        # Thien's shape: repetition 2 removed from every instance looked like a
        # complete one-repetition batch while the matrix came from the configs.
        (lambda configs: tuple(c for c in configs if c.repetition_index == 1),
         "matrix is incomplete"),
        (lambda configs: (*configs, *planned_settings(
            make_plan(((SMOKE_IN_ROOM, "conflicting"),), repetitions=2,
                      seeds=(11, 12), declared_seed_support=SEED_SUPPORTED), CATALOG)),
         "outside the plan"),
    ],
    ids=["missing-last-cell", "duplicate-cell", "missing-first-cell",
         "repetition-removed-everywhere", "unplanned-instance"],
)
async def test_preflight_requires_the_complete_instance_repetition_matrix(
    change: Callable[[tuple[EvidenceRunSettings, ...]], tuple[EvidenceRunSettings, ...]], message: str
) -> None:
    plan = _seeded_plan()
    configs = change(planned_settings(plan, CATALOG))
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 5)
    log = EvidenceAttemptLog()

    with pytest.raises(BatchPreflightError, match=message):
        check_batch_setup(plan, configs, environment(adapter))

    assert log.attempts == () and adapter.received == []


def test_preflight_allows_one_seed_schedule_across_instances() -> None:
    plan = _seeded_plan()
    configs = planned_settings(plan, CATALOG)

    check_batch_setup(plan, configs, environment(FakeInferenceAdapter([])))

    assert sorted((c.repetition_index, c.randomness.requested_seed) for c in configs) == [
        (1, 11), (1, 11), (2, 12), (2, 12)]


async def test_preflight_rejects_another_seed_for_repetition_one_of_another_instance() -> None:
    configs = list(planned_settings(_seeded_plan(), CATALOG))
    first_family = configs[0].scenario.scenario_id
    index = next(
        i for i, c in enumerate(configs)
        if c.repetition_index == 1 and c.scenario.scenario_id != first_family
    )
    configs[index] = configs[index].model_copy(update={
        "randomness": configs[index].randomness.model_copy(update={"requested_seed": 999})})
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 4)
    log = EvidenceAttemptLog()

    with pytest.raises(BatchPreflightError, match="requested_seed differs"):
        check_batch_setup(_seeded_plan(), tuple(configs), environment(adapter))

    assert log.attempts == () and adapter.received == []


def test_preflight_rejects_a_port_with_other_limits() -> None:
    plan = make_plan()
    configs = planned_settings(plan, CATALOG)
    env = environment(FakeInferenceAdapter([]), limits=LIMITS.model_copy(update={"max_tools": 1}))

    with pytest.raises(BatchPreflightError, match="port limits"):
        check_batch_setup(plan, configs, env)


async def test_a_port_with_other_limits_stops_before_reserving_a_run() -> None:
    config = planned_settings(make_plan(), CATALOG)[0]
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    env = environment(adapter, limits=LIMITS.model_copy(update={"max_tools": 1}))
    log = EvidenceAttemptLog()

    with pytest.raises(ValueError, match="port limits"):
        await run_checked_evidence_attempt(config, env, log)

    assert log.attempts == () and adapter.received == []


def test_isolated_releases_of_one_scenario_get_distinct_config_identities() -> None:
    plan = make_plan(repetitions=2)
    later_case_plan = plan.model_copy(update={"instances": (
        PlannedInstance(scenario_id=SMOKE_IN_ROOM, scenario_input_id=REPORTS_WITH_COPIES,
                        evidence_variant=BASE_REPORTS),
    )})

    # Full history is a source; each construction selects one revision of this base.
    earlier_case_settings = planned_settings(plan, CATALOG)
    later_case_settings = planned_settings(later_case_plan, CATALOG)

    assert [config.config_id for config in earlier_case_settings + later_case_settings] == [
        "smoke_in_room.sensor_and_staff_reports.clean.rep1",
        "smoke_in_room.sensor_and_staff_reports.clean.rep2",
        "smoke_in_room.reports_with_copies.clean.rep1",
        "smoke_in_room.reports_with_copies.clean.rep2",
    ]


def _mixed_revision_plan(variants: tuple[str, str] = ("clean", "clean")) -> EvidenceBatchPlan:
    # The repeated base is deliberately nonadjacent, and may use different variants.
    return make_plan().model_copy(update={"instances": (
        PlannedInstance(scenario_id=SMOKE_IN_ROOM, scenario_input_id="sensor_and_staff_reports",
                        evidence_variant=variants[0]),
        PlannedInstance(scenario_id=AIR_HANDLER_FAN_FAULT, scenario_input_id="sensor_and_staff_reports",
                        evidence_variant=BASE_REPORTS),
        PlannedInstance(scenario_id=SMOKE_IN_ROOM, scenario_input_id=REPORTS_WITH_COPIES,
                        evidence_variant=variants[1]),
    )})


def _isolated_configs(plan: EvidenceBatchPlan) -> tuple[EvidenceRunSettings, ...]:
    return tuple(
        config for planned in plan.instances
        for config in planned_settings(plan.model_copy(update={"instances": (planned,)}), CATALOG)
    )


@pytest.mark.parametrize("variants", [("clean", "clean"), ("clean", "duplicate"),
                                      ("missing", "clean")])
async def test_new_batches_reject_mixed_source_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variants: tuple[str, str],
) -> None:
    plan = _mixed_revision_plan(variants)
    configs = _isolated_configs(plan)
    adapter = FakeInferenceAdapter([])
    log = EvidenceAttemptLog()

    def unexpected_work(*args: object, **kwargs: object) -> None:
        pytest.fail("mixed revisions reached configuration, scenario, provider, log or export I/O")

    env = dataclasses.replace(environment(adapter), port_factory=unexpected_work,
                              new_id=unexpected_work)
    monkeypatch.setattr(settings_build, "parse_evidence_run_settings", unexpected_work)
    monkeypatch.setattr(settings_build, "generate_variant", unexpected_work)
    monkeypatch.setattr(log, "reserve", unexpected_work)
    monkeypatch.setattr(log, "add", unexpected_work)
    monkeypatch.setattr(export_module, "_require_empty_target", unexpected_work)

    with pytest.raises(ScenarioInputSelectionError) as caught:
        planned_settings(plan, CATALOG)
    assert caught.value.code == "SCENARIO_SELECTED_TWICE"
    assert caught.value.detail == {
        "scenario_id": SMOKE_IN_ROOM, "scenario_input_ids": [REPORTS_WITH_COPIES, "sensor_and_staff_reports"],
    }
    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_SELECTED_TWICE"):
        check_batch_setup(plan, configs, env)
    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_SELECTED_TWICE"):
        await run_evidence_batch(plan, env, log)
    with pytest.raises(ValueError, match="SCENARIO_SELECTED_TWICE"):
        export_module._build_manifest(
            plan=plan, export_id="mixed", created_at="2026-10-22T02:00:00Z",
            configs=configs, attempts=(), artifact_index=(), missing_reason="not run",
        )
    export = tmp_path / "uncreated-parent" / "export"
    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_SELECTED_TWICE"):
        save_batch_results(export, plan=plan, catalog=CATALOG, export_id="mixed",
                           created_at="2026-10-22T02:00:00Z", attempts=())
    assert not export.parent.exists()
    assert log.attempts == () and adapter.received == []


@pytest.mark.parametrize("versions", [("sensor_and_staff_reports", REPORTS_WITH_COPIES), (REPORTS_WITH_COPIES, "sensor_and_staff_reports")])
async def test_conditions_share_the_selected_revision_for_each_base_case(
    tmp_path: Path, versions: tuple[str, str],
) -> None:
    plan = make_plan().model_copy(update={"instances": tuple(
        PlannedInstance(scenario_id=scenario_id, scenario_input_id=revision,
                        evidence_variant=variant)
        for scenario_id, revision in zip(SCENARIO_IDS, versions, strict=True)
        for variant in (BASE_REPORTS, "duplicate")
    )})
    configs = planned_settings(plan, CATALOG)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 4)
    result = await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())
    export = tmp_path / "export"
    manifest = save_batch_results(
        export, plan=plan, catalog=CATALOG, export_id="selected",
        created_at="2026-10-22T02:00:00Z", attempts=result.attempts,
    )

    assert result.configs == configs
    assert {(c.scenario.scenario_id, c.scenario.scenario_input_id) for c in configs} == set(
        zip(SCENARIO_IDS, versions, strict=True))
    assert manifest.planned_run_count == len(manifest.runs) == len(adapter.received) == 4
    assert check_evidence_run_archive(export) == manifest


def test_ambiguous_config_identities_are_rejected_before_running(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    base = json.loads((REPO_SCENARIOS / "fire/smoke_in_room/sensor_and_staff_reports.json").read_text("utf-8"))
    for scenario_id, version in (("smoke_in_hall", "sensor.reports"), ("smoke_in_hall.sensor", "reports")):
        folder = scenarios / "fire" / scenario_id
        folder.mkdir(parents=True)
        (folder / f"{version}.json").write_text(
            json.dumps({**base, "scenario_id": scenario_id, "scenario_input_id": version}), "utf-8"
        )
    plan = make_plan().model_copy(update={"instances": (
        PlannedInstance(scenario_id="smoke_in_hall", scenario_input_id="sensor.reports", evidence_variant=BASE_REPORTS),
        PlannedInstance(scenario_id="smoke_in_hall.sensor", scenario_input_id="reports", evidence_variant=BASE_REPORTS),
    )})

    with pytest.raises(ValueError, match="share the config identity"):
        planned_settings(plan, load_seed_catalog(scenarios))


def test_the_longest_valid_scenario_id_can_still_be_planned(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    base = json.loads((REPO_SCENARIOS / "fire/smoke_in_room/sensor_and_staff_reports.json").read_text("utf-8"))
    long_id = "fire-" + "x" * 106  # 111 characters, the scenario contract's maximum
    (scenarios / "fire" / long_id).mkdir(parents=True)
    (scenarios / "fire" / long_id / "sensor_and_staff_reports.json").write_text(
        json.dumps({**base, "scenario_id": long_id}), "utf-8"
    )
    plan = make_plan(repetitions=2).model_copy(update={"instances": (
        PlannedInstance(scenario_id=long_id, scenario_input_id="sensor_and_staff_reports",
                        evidence_variant="stale_irrelevant"),
    )})

    first, second = planned_settings(plan, load_seed_catalog(scenarios))

    assert first.config_id.startswith("cfg-") and len(first.config_id) == 44
    assert first.config_id != second.config_id
    assert planned_settings(plan, load_seed_catalog(scenarios))[0].config_id == first.config_id


# --- review of #87 at 565ca23: plan, attempt log, record envelopes ---------------------


def _uniformly(change: Callable[[EvidenceRunSettings], EvidenceRunSettings]) -> tuple[EvidenceRunSettings, ...]:
    return tuple(change(config) for config in planned_settings(_seeded_plan(), CATALOG))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: _common(c, model=OTHER_MODEL), "common_factors.model.model_id differs from"),
        (lambda c: c.model_copy(update={"randomness": c.randomness.model_copy(update={
            "requested_seed": (c.randomness.requested_seed or 0) + 100})}),
         "randomness.requested_seed differs from"),
        (lambda c: c.model_copy(update={"randomness": c.randomness.model_copy(
            update={"declared_seed_support": SEED_UNKNOWN})}),
         "randomness.declared_seed_support differs from"),
    ],
    ids=["model", "seed-schedule", "seed-support"],
)
async def test_preflight_rejects_configs_that_drift_from_the_plan_together(
    change: Callable[[EvidenceRunSettings], EvidenceRunSettings], message: str
) -> None:
    # Every configuration changed the same way: consistent within the batch, so only
    # the saved plan can show what changed.
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 4)
    log = EvidenceAttemptLog()

    with pytest.raises(BatchPreflightError, match=message):
        check_batch_setup(_seeded_plan(), _uniformly(change), environment(adapter))

    assert log.attempts == () and adapter.received == []


def test_a_manifest_rejects_a_truncated_plan_and_counts_the_plan() -> None:
    from incident_platform.experiments.storage.batch_export import _build_manifest as build_manifest

    plan = _seeded_plan()
    configs = planned_settings(plan, CATALOG)
    truncated = tuple(config for config in configs if config.repetition_index == 1)

    with pytest.raises(ValueError, match="matrix is incomplete"):
        build_manifest(plan=plan, export_id="e", created_at="2026-10-22T02:00:00Z",
                       configs=truncated, attempts=(), artifact_index=(), missing_reason="x")
    manifest = build_manifest(plan=plan, export_id="e", created_at="2026-10-22T02:00:00Z",
                              configs=configs, attempts=(), artifact_index=(), missing_reason="x")
    assert manifest.planned_run_count == 4 == len(manifest.missing_or_unexecuted)


async def test_a_batch_needs_an_empty_attempt_log() -> None:
    earlier, _, log = await one_attempt(FakeReply(completion_text="{}"))
    plan = make_plan()
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])

    with pytest.raises(BatchPreflightError, match="start each batch with an empty attempt log"):
        await run_evidence_batch(plan, environment(adapter), log)

    assert log.attempts == (earlier,) and adapter.received == []


async def _exported(tmp_path: Path) -> tuple[Path, EvidenceRunManifest, CheckedEvidenceBatch]:
    plan = make_plan(TWO_FAMILIES)
    adapter = FakeInferenceAdapter(
        [FakeReply(completion_text="{}"), FakeReply(error=ProviderError(provider_code="down"))])
    result = await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())
    manifest = save_batch_results(
        tmp_path / "export", plan=plan, export_id="e1", created_at="2026-10-22T02:00:00Z",
        catalog=CATALOG, attempts=result.attempts)
    return tmp_path / "export", manifest, result


async def test_every_exported_record_carries_its_envelope_and_reads_back(tmp_path: Path) -> None:
    export, manifest, result = await _exported(tmp_path)

    assert load_evidence_run_manifest_json((export / "manifest.json").read_bytes()) == manifest
    assert manifest.schema_id == EVIDENCE_RUN_MANIFEST_KIND
    assert "schema_version" not in manifest.model_dump()
    for path, config in zip(manifest.config_refs, result.configs, strict=True):
        assert load_evidence_run_settings_json((export / path).read_bytes()) == config
    for path, attempt in zip(manifest.runs, result.attempts, strict=True):
        record = load_evidence_run_record_json((export / path).read_bytes())
        assert record == attempt.record
        trace = load_trace_record_json((export / record.artifact_refs.trace).read_bytes())
        assert (trace.run_id, trace.trace_id) == (record.run_id, record.trace_id)
        assert trace.scenario_run == attempt.artifacts.scenario_run
        assert trace.reasoning_input == attempt.artifacts.reasoning_input
        assert trace.calls == attempt.artifacts.trace
    # The trace holds the model input and the case events.
    names = {path.name for path in export.rglob("*") if path.is_file()}
    assert names == {"manifest.json", FINAL_RESULT_NAME, "trace.json", "run-record.json", "raw-output.txt",
                     *(Path(path).name for path in manifest.config_refs)}
    for entry in manifest.artifact_index:
        if entry.path.endswith(".json"):
            document = json.loads((export / entry.path).read_text("utf-8"))
            if document["schema_id"] in READERS:
                assert "schema_version" not in document, entry.path
            else:
                assert document["schema_id"] == "scenario_definition", entry.path


READERS: dict[str, Callable[[str | bytes], object]] = {
    EVIDENCE_RUN_SETTINGS_KIND: load_evidence_run_settings_json,
    EVIDENCE_RUN_RECORD_KIND: load_evidence_run_record_json,
    EVIDENCE_RUN_MANIFEST_KIND: load_evidence_run_manifest_json,
    ACTION_TRACE_KIND: load_trace_record_json,
}


async def _stored_documents(tmp_path: Path) -> dict[str, dict[str, object]]:
    export, manifest, _ = await _exported(tmp_path)
    run = json.loads((export / manifest.runs[0]).read_text("utf-8"))
    return {
        EVIDENCE_RUN_SETTINGS_KIND: json.loads((export / manifest.config_refs[0]).read_text("utf-8")),
        EVIDENCE_RUN_RECORD_KIND: run,
        EVIDENCE_RUN_MANIFEST_KIND: json.loads((export / "manifest.json").read_text("utf-8")),
        ACTION_TRACE_KIND: json.loads(
            (export / run["artifact_refs"]["trace"]).read_text("utf-8")),
    }


@pytest.mark.parametrize("family", sorted(READERS))
@pytest.mark.parametrize(
    ("change", "code"),
    [
        pytest.param(lambda d: {**d, "schema_version": "unexpected_format"}, "extra_forbidden", id="format_number"),
        pytest.param(lambda d: {**d, "schema_version": None}, "extra_forbidden", id="null_format"),
        pytest.param(lambda d: {**d, "schema_id": "scenario_run"}, "literal_error", id="wrong_kind"),
        pytest.param(lambda d: {k: v for k, v in d.items() if k != "schema_id"}, "missing", id="missing_kind"),
    ],
)
async def test_each_record_reader_checks_the_exact_envelope(
    tmp_path: Path, family: str, change: Callable[[dict[str, object]], dict[str, object]],
    code: str,
) -> None:
    document = (await _stored_documents(tmp_path))[family]
    READERS[family](json.dumps(document))

    with pytest.raises(ExperimentRecordError) as caught:
        READERS[family](json.dumps(change(document)))

    assert code in {issue.code for issue in caught.value.violations}


@pytest.mark.parametrize("family", sorted(READERS))
def test_each_record_reader_rejects_a_non_object(family: str) -> None:
    with pytest.raises(ExperimentRecordError) as caught:
        READERS[family]("[]")

    assert caught.value.to_dict() == {
        "schema_id": family,
        "violations": [{"code": NOT_AN_OBJECT, "loc": [], "message": "expected a JSON object"}],
    }


async def test_a_trace_record_holds_only_its_runs_calls(tmp_path: Path) -> None:
    trace = (await _stored_documents(tmp_path))[ACTION_TRACE_KIND]
    calls = cast(list[dict[str, dict[str, object]]], trace["calls"])
    calls[0]["context"]["run_id"] = "another-run"

    with pytest.raises(ExperimentRecordError) as caught:
        load_trace_record_json(json.dumps(trace))

    assert [(v.code, v.loc) for v in caught.value.violations] == [
        ("TRACE_CONTEXT_MISMATCH", ("calls", 0, "context"))]





@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("config_id", lambda c: c.model_copy(update={"config_id": "forged-config"})),
        ("scenario.scenario_instance_id", lambda c: c.model_copy(update={"scenario": c.scenario.model_copy(
            update={"scenario_instance_id": "forged-instance"})})),
        ("scenario.event_sequence_identity.status", lambda c: c.model_copy(update={
            "scenario": c.scenario.model_copy(update={
                "event_sequence_identity": MissingHash.unavailable("forged")})})),
        ("config_hash.status", lambda c: c.model_copy(
            update={"config_hash": MissingHash.unavailable("forged")})),
        ("comparison_inputs_hash.status", lambda c: c.model_copy(
            update={"comparison_inputs_hash": MissingHash.unavailable("forged")})),
    ],
    ids=["config-id", "scenario-instance", "event-sequence", "config-hash", "fingerprint"],
)
def test_run_setup_rejects_ids_that_do_not_match_the_plan(
    field: str, change: Callable[[EvidenceRunSettings], EvidenceRunSettings]
) -> None:
    plan = make_plan()
    adapter = FakeInferenceAdapter([])

    with pytest.raises(BatchPreflightError, match=f"{re.escape(field)} differs"):
        check_batch_setup(plan, (change(planned_settings(plan, CATALOG)[0]),), environment(adapter))

    assert adapter.received == []


def test_a_hash_claim_requires_an_algorithm_and_input_rule() -> None:
    # A claimed hash needs the names of its algorithm and input rule.
    with pytest.raises(ValidationError):
        MissingHash.model_validate({"value": "a" * 64, "status": "computed", "reason": None})
    document = run_record_document(
        config_hash={"value": "a" * 64, "status": "computed", "reason": None})
    with pytest.raises(ExperimentRecordError):
        load_evidence_run_record_json(json.dumps(document))


async def test_a_plan_the_catalog_cannot_serve_is_rejected_before_running() -> None:
    plan = make_plan().model_copy(update={"instances": (
        PlannedInstance(scenario_id="no-such-scenario", scenario_input_id="sensor_and_staff_reports",
                        evidence_variant=BASE_REPORTS),)})
    adapter = FakeInferenceAdapter([])
    log = EvidenceAttemptLog()

    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_INPUT_NOT_FOUND"):
        await run_evidence_batch(plan, environment(adapter), log)

    assert log.attempts == () and adapter.received == []


async def _two_runs() -> CheckedEvidenceBatch:
    plan = make_plan(TWO_FAMILIES)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 2)
    return await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())


def _with_refs(attempt: CheckedEvidenceAttempt, **refs: str | None) -> CheckedEvidenceAttempt:
    record = attempt.record
    moved = record.model_copy(
        update={"artifact_refs": record.artifact_refs.model_copy(update=refs)})
    return dataclasses.replace(attempt, record=moved)


def _export(tmp_path: Path, result: CheckedEvidenceBatch, attempts: tuple[CheckedEvidenceAttempt, ...]) -> None:
    save_batch_results(tmp_path / "export", plan=result.plan, catalog=CATALOG, export_id="e1",
                       created_at="2026-10-22T02:00:00Z", attempts=attempts)


@pytest.mark.parametrize(
    ("target", "field"),
    [
        (lambda r: f"configs/{r.configs[0].config_id}.json", "trace"),
        (lambda r: f"configs/{r.configs[0].config_id}.json", "raw_output"),
        (lambda r: f"runs/{r.attempts[1].record.run_id}/run-record.json", "trace"),
        (lambda r: f"runs/{r.attempts[1].record.run_id}/trace.json", "trace"),
        (lambda r: f"runs/{r.attempts[1].record.run_id}/raw-output.txt", "raw_output"),
        (lambda r: f"runs/{r.attempts[0].record.run_id}/validated-output.json",
         "validated_output"),
        (lambda r: f"runs/{r.attempts[0].record.run_id}/Trace.json", "trace"),
    ],
    ids=["trace-on-config", "raw-on-config", "trace-on-run-record", "trace-on-other-trace",
         "raw-on-other-raw", "validated-without-content", "trace-renamed"],
)
async def test_an_artifact_cannot_take_another_artifacts_path(
    tmp_path: Path, target: Callable[[CheckedEvidenceBatch], str], field: str
) -> None:
    # Thien's shape: a trace path set to a config path silently replaced the config.
    result = await _two_runs()
    first, second = result.attempts

    with pytest.raises(ExportIntegrityError, match="its trace and any raw reply"):
        _export(tmp_path, result, (_with_refs(first, **{field: target(result)}), second))

    assert list(tmp_path.iterdir()) == []


async def test_a_raw_output_reference_needs_its_content(tmp_path: Path) -> None:
    result = await _two_runs()
    first, second = result.attempts
    without_text = dataclasses.replace(
        first, artifacts=dataclasses.replace(first.artifacts, raw_output=None))

    with pytest.raises(ExportIntegrityError, match="its trace and any raw reply"):
        _export(tmp_path, result, (without_text, second))


async def test_two_attempts_cannot_share_a_path(tmp_path: Path) -> None:
    # The duplicate attempt would replace files already saved for that run.
    result = await _two_runs()
    first, second = result.attempts

    with pytest.raises(ExportIntegrityError, match="export paths collide"):
        _export(tmp_path, result, (first, second, first))

    assert list(tmp_path.iterdir()) == []


async def test_a_run_must_carry_its_configurations_identities(tmp_path: Path) -> None:
    result = await _two_runs()
    first, second = result.attempts
    forged = dataclasses.replace(first, record=first.record.model_copy(
        update={"scenario_instance_id": "forged-instance"}))

    with pytest.raises(ExportIntegrityError, match="identities differ"):
        _export(tmp_path, result, (forged, second))


async def test_a_retry_must_follow_the_run_it_retries(tmp_path: Path) -> None:
    result = await _two_runs()
    first, second = result.attempts
    orphan = dataclasses.replace(first, record=first.record.model_copy(
        update={"retry_of_run_id": second.record.run_id}))

    with pytest.raises(ExportIntegrityError, match="retries a run not exported before it"):
        _export(tmp_path, result, (orphan, second))


async def test_a_written_export_verifies(tmp_path: Path) -> None:
    export, manifest, _ = await _exported(tmp_path)

    result = load_final_result(
        export, expected_kind=EVIDENCE_RESULT_KIND, expected_entry="manifest.json",
    )
    assert result is not None
    assert result.files.keys() == {"manifest.json", *(entry.path for entry in manifest.artifact_index)}
    assert check_evidence_run_archive(export) == manifest
    native_manifest = export / "manifest.json"
    native_manifest.write_bytes(native_manifest.read_bytes() + b"\n")
    with pytest.raises(ExportIntegrityError, match="final result file hash differs"):
        check_evidence_run_archive(export)

    (export / FINAL_RESULT_NAME).unlink()
    assert check_evidence_run_archive(export) == manifest


def _rewrite_manifest(export: Path, **update: object) -> None:
    # Exercise the same native reader used for saved archives with no common record.
    (export / FINAL_RESULT_NAME).unlink(missing_ok=True)
    document = json.loads((export / "manifest.json").read_text("utf-8"))
    (export / "manifest.json").write_text(json.dumps({**document, **update}), "utf-8")


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (lambda e, m: (e / "configs" / "extra.json").write_text("{}", "utf-8"),
         "files and index differ"),
        (lambda e, m: (e / m.config_refs[0]).unlink(), "files and index differ"),
        (lambda e, m: (e / m.config_refs[0]).write_bytes((e / m.config_refs[1]).read_bytes()),
         "does not match its indexed digest"),
        (lambda e, m: _rewrite_manifest(e, config_refs=[m.config_refs[0], m.runs[0]]),
         "literal_error.*schema_id"),
        (lambda e, m: _rewrite_manifest(e, runs=list(reversed(m.runs)), config_refs=list(
            m.config_refs), planned_run_count=3), "planned_run_count"),
        (lambda e, m: _rewrite_manifest(e, missing_or_unexecuted=[
            {"config_id": m.config_refs[0].removeprefix("configs/").removesuffix(".json"),
             "reason": "x"}]), "either run or listed as missing"),
        (lambda e, m: _rewrite_manifest(e, runs=[m.runs[0]]),
         "either run or listed as missing"),
    ],
    ids=["unindexed-file", "missing-file", "replaced-content", "run-as-config",
         "planned-count", "run-and-missing", "dropped-run"],
)
async def test_verification_rejects_an_altered_export(
    tmp_path: Path, tamper: Callable[[Path, EvidenceRunManifest], object], message: str
) -> None:
    export, manifest, _ = await _exported(tmp_path)
    (export / FINAL_RESULT_NAME).unlink()
    tamper(export, manifest)

    with pytest.raises((ExportIntegrityError, EnvelopeError, ExperimentRecordError)) as caught:
        check_evidence_run_archive(export)

    details = caught.value
    assert re.search(
        message, f"{details} {getattr(details, 'code', '')} {getattr(details, 'violations', ())}",
    ), details


def _replace_file(export: Path, path: str, content: bytes) -> None:
    """Replace one file and re-index it, so only the relationships are wrong."""
    (export / FINAL_RESULT_NAME).unlink(missing_ok=True)
    (export / path).write_bytes(content)
    document = json.loads((export / "manifest.json").read_text("utf-8"))
    for entry in document["artifact_index"]:
        if entry["path"] == path:
            entry["sha256"] = hashlib.sha256(content).hexdigest()
    (export / "manifest.json").write_text(json.dumps(document), "utf-8")


def _edited(export: Path, path: str, **update: object) -> bytes:
    return json.dumps({**json.loads((export / path).read_text("utf-8")), **update}).encode()


def _trace_path(manifest: EvidenceRunManifest, index: int) -> str:
    return manifest.runs[index].replace("run-record.json", "trace.json")


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (lambda e, m: _replace_file(e, m.config_refs[0], (e / m.config_refs[1]).read_bytes()),
         "holds configuration"),
        (lambda e, m: _replace_file(e, m.config_refs[0],
                                    _edited(e, m.config_refs[0], batch_id="other-batch")),
         "another suite or batch"),
        (lambda e, m: _replace_file(e, m.runs[0], (e / m.runs[1]).read_bytes()), "holds run"),
        (lambda e, m: _replace_file(e, _trace_path(m, 0), (e / _trace_path(m, 1)).read_bytes()),
         "traces another run"),
        (lambda e, m: _replace_file(e, m.runs[0], _edited(e, m.runs[0], config_id="unplanned")),
         "unplanned configurations"),
        (lambda e, m: _rewrite_manifest(e, runs=[m.runs[0], "runs/ghost/run-record.json"]),
         "referenced but not in the export"),
    ],
    ids=["config-of-another-id", "config-of-another-batch", "record-of-another-run",
         "trace-of-another-run", "run-of-no-config", "unindexed-reference"],
)
async def test_verification_checks_every_relationship(
    tmp_path: Path, tamper: Callable[[Path, EvidenceRunManifest], object], message: str
) -> None:
    export, manifest, _ = await _exported(tmp_path)
    tamper(export, manifest)

    with pytest.raises(ExportIntegrityError, match=message):
        check_evidence_run_archive(export)


# These cases check retry limits and whether the output matches the run.


async def _retry_runs() -> CheckedEvidenceBatch:
    plan = make_plan(retry=RetryPolicy(
        policy_version="retry_provider_error", max_attempts=3, retry_on=("provider_error",)))
    adapter = FakeInferenceAdapter([
        FakeReply(error=ProviderError(provider_code="down")),
        FakeReply(error=ProviderError(provider_code="down")),
        FakeReply(completion_text="Đầu ra\r\ncafé🙂"),
    ])
    return await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())


def _replace_exported_attempt(export: Path, attempt: CheckedEvidenceAttempt) -> None:
    record = attempt.record
    _replace_file(export, f"runs/{record.run_id}/run-record.json",
                  record.model_dump_json().encode("utf-8"))
    trace = load_trace_record_json((export / record.artifact_refs.trace).read_bytes())
    trace = trace.model_copy(update={
        "incident_id": record.incident_id,
        "reasoning_input": attempt.artifacts.reasoning_input,
        "calls": attempt.artifacts.trace,
    })
    _replace_file(export, record.artifact_refs.trace, trace.model_dump_json().encode("utf-8"))


def _replace_raw_output(export: Path, attempt: CheckedEvidenceAttempt) -> None:
    path = f"runs/{attempt.record.run_id}/raw-output.txt"
    document = json.loads((export / "manifest.json").read_text("utf-8"))
    index = [entry for entry in document["artifact_index"] if entry["path"] != path]
    raw = attempt.artifacts.raw_output
    if raw is None:
        (export / path).unlink(missing_ok=True)
    else:
        content = raw.encode("utf-8")
        (export / path).write_bytes(content)
        index.append({"path": path, "sha256": hashlib.sha256(content).hexdigest()})
    _rewrite_manifest(export, artifact_index=index)


def _different_incident(attempt: CheckedEvidenceAttempt) -> CheckedEvidenceAttempt:
    request = attempt.artifacts.reasoning_input
    assert request is not None
    context = request.context.model_copy(update={"incident_id": "other-incident"})
    return dataclasses.replace(
        attempt,
        record=attempt.record.model_copy(update={"incident_id": "other-incident"}),
        artifacts=dataclasses.replace(
            attempt.artifacts, reasoning_input=request.model_copy(update={"context": context}),
            trace=tuple(call.model_copy(update={"context": context})
                        for call in attempt.artifacts.trace)),
    )


def _different_input(attempt: CheckedEvidenceAttempt) -> CheckedEvidenceAttempt:
    request = attempt.artifacts.reasoning_input
    assert request is not None
    system, user = request.messages
    changed = request.model_copy(update={"messages": (
        system.model_copy(update={"content": system.content + " different instruction"}), user)})
    return dataclasses.replace(attempt, artifacts=dataclasses.replace(
        attempt.artifacts, reasoning_input=changed))


def _completed_parent(attempt: CheckedEvidenceAttempt, completed: CheckedEvidenceAttempt) -> CheckedEvidenceAttempt:
    """Keep the retry-of-success regression about lineage, with a consistent success."""
    [original_call] = attempt.artifacts.trace
    [completed_call] = completed.artifacts.trace
    call = completed_call.model_copy(update={
        "call_id": original_call.call_id, "context": original_call.context,
        "timing": original_call.timing,
    })
    changed = _with_refs(attempt, raw_output=f"runs/{attempt.record.run_id}/raw-output.txt")
    return dataclasses.replace(changed, record=changed.record.model_copy(update={
        "execution_status": "completed", "failure_class": None, "failure_details": None,
        "final_outcome": completed.record.final_outcome, "usage": completed.record.usage,
        "seed": completed.record.seed, "seed_support": completed.record.seed_support,
    }), artifacts=dataclasses.replace(
        changed.artifacts, trace=(call,), raw_output=completed.artifacts.raw_output))


def _unlisted_failure_parent(attempt: CheckedEvidenceAttempt) -> CheckedEvidenceAttempt:
    [call] = attempt.artifacts.trace
    assert call.error is not None
    changed_call = call.model_copy(update={
        "status": "rejected", "error": call.error.model_copy(update={
            "code": INVALID_ADAPTER_RESPONSE, "provider_code": None,
        }),
    })
    return dataclasses.replace(attempt, record=attempt.record.model_copy(update={
        "failure_class": "inference_rejected", "failure_details": {
            "call_status": "rejected", "error_code": INVALID_ADAPTER_RESPONSE,
            "error_type": None, "provider_code": None, "retryable": None,
        },
    }), artifacts=dataclasses.replace(attempt.artifacts, trace=(changed_call,)))


@pytest.mark.parametrize("archive_action", ["write", "read"])
@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (lambda a: (a[0], _different_incident(a[1]), a[2]), "another configuration or incident"),
        (lambda a: (_completed_parent(a[0], a[-1]), *a[1:]), "retryable failed attempt"),
        (lambda a: (_unlisted_failure_parent(a[0]), *a[1:]), "retryable failed attempt"),
        (lambda a: (*a[:2], dataclasses.replace(a[2], record=a[2].record.model_copy(update={
            "retry_of_run_id": a[0].record.run_id}))), "superseded attempt"),
        (lambda a: (a[0], dataclasses.replace(a[1], record=a[1].record.model_copy(update={
            "retry_of_run_id": None})), a[2]), "already has an original attempt"),
        (lambda a: (a[0], dataclasses.replace(a[1], record=a[1].record.model_copy(update={
            "started_at": a[0].record.started_at})), a[2]), "before its parent finishes"),
        (lambda a: (a[0], _different_input(a[1]), a[2]), "reasoning input differs"),
        (lambda a: (a[0], dataclasses.replace(a[1], artifacts=dataclasses.replace(
            a[1].artifacts, reasoning_input=None)), a[2]), "no reasoning input"),
        (lambda a: (a[0], dataclasses.replace(a[1], artifacts=dataclasses.replace(
            a[1].artifacts, trace=a[1].artifacts.trace * 2)), a[2]), "more than one inference call"),
    ],
    ids=["incident", "completed-parent", "unlisted-failure", "fork", "second-root",
         "overlap", "input-drift", "missing-input", "ambiguous-completion"],
)
async def test_export_reader_and_writer_check_retry_order(
    tmp_path: Path, archive_action: str,
    tamper: Callable[[tuple[CheckedEvidenceAttempt, ...]], tuple[CheckedEvidenceAttempt, ...]], message: str,
) -> None:
    result = await _retry_runs()
    altered = tamper(result.attempts)
    if archive_action == "write":
        with pytest.raises(ExportIntegrityError, match=message):
            _export(tmp_path, result, altered)
        assert not (tmp_path / "export").exists()
    else:
        _export(tmp_path, result, result.attempts)
        for attempt in altered:
            _replace_exported_attempt(tmp_path / "export", attempt)
            _replace_raw_output(tmp_path / "export", attempt)
        with pytest.raises(ExportIntegrityError, match=message):
            check_evidence_run_archive(tmp_path / "export")


@pytest.mark.parametrize("archive_action", ["write", "read"])
async def test_retry_cannot_switch_to_another_configuration_or_incident(tmp_path: Path, archive_action: str) -> None:
    result = await _two_runs()
    first, second = result.attempts
    linked = dataclasses.replace(second, record=second.record.model_copy(update={
        "retry_of_run_id": first.record.run_id}))
    if archive_action == "write":
        with pytest.raises(ExportIntegrityError, match="another configuration or incident"):
            _export(tmp_path, result, (first, linked))
    else:
        _export(tmp_path, result, result.attempts)
        _replace_exported_attempt(tmp_path / "export", linked)
        with pytest.raises(ExportIntegrityError, match="another configuration or incident"):
            check_evidence_run_archive(tmp_path / "export")


@pytest.mark.parametrize("archive_action", ["write", "read"])
async def test_retry_is_rejected_after_the_configured_limit(tmp_path: Path, archive_action: str) -> None:
    result = await _retry_runs()
    inference = result.plan.common_factors.inference
    shorter = inference.model_copy(update={"retry": inference.retry.model_copy(update={
        "max_attempts": 2})})
    plan = result.plan.model_copy(update={"common_factors": result.plan.common_factors.model_copy(
        update={"inference": shorter})})
    config = planned_settings(plan, CATALOG)[0]
    attempts = tuple(
        dataclasses.replace(
            attempt,
            record=attempt.record.model_copy(update={
                "config_hash": config.config_hash,
                "comparison_inputs_hash": config.comparison_inputs_hash,
            }),
        )
        for attempt in result.attempts
    )
    if archive_action == "write":
        with pytest.raises(ExportIntegrityError, match="retry policy limit"):
            _export(tmp_path, dataclasses.replace(result, plan=plan), attempts)
    else:
        _export(tmp_path, result, result.attempts)
        export = tmp_path / "export"
        _replace_file(export, f"configs/{config.config_id}.json",
                      config.model_dump_json(exclude_unset=True).encode("utf-8"))
        for attempt in attempts:
            _replace_exported_attempt(export, attempt)
        with pytest.raises(ExportIntegrityError, match="retry policy limit"):
            check_evidence_run_archive(export)


async def test_a_failed_retry_chain_keeps_every_attempt_and_exact_utf8_output(tmp_path: Path) -> None:
    result = await _retry_runs()
    _export(tmp_path, result, result.attempts)
    manifest = check_evidence_run_archive(tmp_path / "export")

    assert len(manifest.runs) == 3
    assert manifest.planned_run_count == 1
    assert manifest.missing_or_unexecuted == ()
    last = result.attempts[-1]
    assert (tmp_path / "export" / str(last.record.artifact_refs.raw_output)).read_bytes() == (
        "Đầu ra\r\ncafé🙂".encode())


async def test_a_scenario_failure_can_retry_before_a_reasoning_input_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.ingestion.service import EvidenceIngestionService
    from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult

    original = EvidenceIngestionService.submit
    reject_once = True

    async def reject_first(
        self: EvidenceIngestionService, submission: EvidenceSubmission,
    ) -> SubmissionResult:
        nonlocal reject_once
        if reject_once:
            reject_once = False
            return SubmissionResult(SUBMISSION_REJECTED, {"code": "SIMULATED_REJECTION"})
        return await original(self, submission)

    monkeypatch.setattr(EvidenceIngestionService, "submit", reject_first)
    plan = make_plan(retry=RetryPolicy(
        policy_version="retry_after_rejected_report", max_attempts=2, retry_on=("scenario_failed",)))
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    result = await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())
    first, second = result.attempts

    _export(tmp_path, result, result.attempts)

    assert first.artifacts.reasoning_input is None and first.artifacts.trace == ()
    assert second.record.retry_of_run_id == first.record.run_id
    assert second.record.execution_status == RUN_COMPLETED
    assert len(check_evidence_run_archive(tmp_path / "export").runs) == 2


@pytest.mark.parametrize("archive_action", ["write", "read"])
async def test_archive_rejects_raw_output_that_does_not_match_the_trace(
    tmp_path: Path, archive_action: str,
) -> None:
    plan = make_plan(TWO_FAMILIES)
    result = await run_evidence_batch(plan, environment(FakeInferenceAdapter([
        FakeReply(completion_text="first"), FakeReply(completion_text="second")
    ])), EvidenceAttemptLog())
    first, second = result.attempts
    if archive_action == "write":
        swapped = dataclasses.replace(first, artifacts=dataclasses.replace(
            first.artifacts, raw_output=second.artifacts.raw_output))
        with pytest.raises(ExportIntegrityError, match="raw output differs"):
            _export(tmp_path, result, (swapped, second))
    else:
        _export(tmp_path, result, result.attempts)
        _replace_file(tmp_path / "export", str(first.record.artifact_refs.raw_output), b"second")
        with pytest.raises(ExportIntegrityError, match="raw output differs"):
            check_evidence_run_archive(tmp_path / "export")


@pytest.mark.parametrize("completion", [None, "", "text"])
async def test_raw_output_presence_is_exactly_the_trace_completion(
    tmp_path: Path, completion: str | None,
) -> None:
    attempt, _, _ = await one_attempt(FakeReply(completion_text=completion))
    result = CheckedEvidenceBatch(plan=make_plan(), configs=planned_settings(make_plan(), CATALOG),
                         attempts=(attempt,))
    _export(tmp_path, result, result.attempts)
    check_evidence_run_archive(tmp_path / "export")

    opposite = None if completion is not None else ""
    altered = _with_refs(attempt, raw_output=(
        f"runs/{attempt.record.run_id}/raw-output.txt" if opposite is not None else None))
    altered = dataclasses.replace(altered, artifacts=dataclasses.replace(
        altered.artifacts, raw_output=opposite))
    with pytest.raises(ExportIntegrityError, match="raw output differs"):
        _export(tmp_path / "bad", result, (altered,))

    # Re-index and adjust the reference too: the digest/layout checks alone pass.
    export = tmp_path / "export"
    _replace_exported_attempt(export, altered)
    raw_path = f"runs/{attempt.record.run_id}/raw-output.txt"
    document = json.loads((export / "manifest.json").read_text("utf-8"))
    document["artifact_index"] = [entry for entry in document["artifact_index"]
                                  if entry["path"] != raw_path]
    if opposite is None:
        (export / raw_path).unlink()
    else:
        (export / raw_path).write_bytes(b"")
        document["artifact_index"].append({
            "path": raw_path, "sha256": hashlib.sha256(b"").hexdigest()})
    _rewrite_manifest(export, artifact_index=document["artifact_index"])
    with pytest.raises(ExportIntegrityError, match="raw output differs"):
        check_evidence_run_archive(export)


# Check that each request matches the run settings and that saved files can be opened.


def _change_request(
    attempt: CheckedEvidenceAttempt, change: Callable[[InferenceRequest], InferenceRequest],
) -> CheckedEvidenceAttempt:
    request = attempt.artifacts.reasoning_input
    assert request is not None
    changed = change(request)
    # These test data contradict the saved configuration for B1, while keeping the
    # model call links intact. Separate tests change the result independently.
    calls = tuple(call.model_copy(update={
        "call_id": changed.call_id, "context": changed.context, "requested_model": changed.model,
    }) for call in attempt.artifacts.trace)
    return dataclasses.replace(attempt, artifacts=dataclasses.replace(
        attempt.artifacts, reasoning_input=changed, trace=calls))


@pytest.mark.parametrize("archive_action", ["write", "read"])
@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda r: r.model_copy(update={"model": r.model.model_copy(
            update={"model_id": "other-model"})}), "model"),
        (lambda r: r.model_copy(update={"settings": r.settings.model_copy(
            update={"temperature": 0.75})}), "settings"),
        (lambda r: r.model_copy(update={"settings": r.settings.model_copy(
            update={"seed": 11})}), "settings"),
        (lambda r: r.model_copy(update={"prompt": r.prompt.model_copy(
            update={"instruction_set": "different_instructions"})}), "prompt"),
        (lambda r: r.model_copy(update={"timeout_ms": 1_000}), "timeout_ms"),
    ],
    ids=["model", "temperature", "requested-seed", "prompt-ref", "timeout"],
)
async def test_retry_export_rejects_requests_that_differ_from_the_saved_settings(
    tmp_path: Path, archive_action: str, change: Callable[[InferenceRequest], InferenceRequest], field: str,
) -> None:
    result = await _retry_runs()
    # Change every request equally: chain-equivalence alone cannot detect this drift.
    altered = tuple(_change_request(attempt, change) for attempt in result.attempts)
    message = f"request {field} differs from its saved configuration"
    if archive_action == "write":
        with pytest.raises(ExportIntegrityError, match=message):
            _export(tmp_path, result, altered)
        assert not (tmp_path / "export").exists()
    else:
        _export(tmp_path, result, result.attempts)
        for attempt in altered:
            _replace_exported_attempt(tmp_path / "export", attempt)
        with pytest.raises(ExportIntegrityError, match=message):
            check_evidence_run_archive(tmp_path / "export")


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.model_copy(update={"context": r.context.model_copy(update={"role": "planner"})}),
        lambda r: r.model_copy(update={"context": r.context.model_copy(update={"state_version": 1})}),
        lambda r: r.model_copy(update={"allowed_tools": (ToolDeclaration(name="extra"),)}),
        lambda r: r.model_copy(update={"messages": (r.messages[1],)}),
    ],
    ids=["role", "state", "tools", "messages"],
)
async def test_b1_rejects_a_request_that_uses_a_different_input(
    tmp_path: Path, change: Callable[[InferenceRequest], InferenceRequest],
) -> None:
    result = await _two_runs()
    first, second = result.attempts
    with pytest.raises(ExportIntegrityError, match="B1 evidence input"):
        _export(tmp_path, result, (_change_request(first, change), second))


async def test_export_keeps_requested_seed_separate_from_provider_observations(tmp_path: Path) -> None:
    plan = make_plan(seeds=(11,))
    requested = ModelIdentity(provider="fake", model_id="alias", revision=None,
                              revision_status="provider_managed")
    resolved = ModelIdentity(provider="fake", model_id="resolved", revision="test_build",
                             revision_status="pinned")
    plan = plan.model_copy(update={"common_factors": plan.common_factors.model_copy(
        update={"model": requested})})
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}", resolved_model=resolved)])
    result = await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())

    _export(tmp_path, result, result.attempts)

    [attempt] = result.attempts
    request = attempt.artifacts.reasoning_input
    assert request is not None and request.settings.seed == 11 and request.model == requested
    assert attempt.record.seed is None and attempt.record.seed_support == SEED_UNSUPPORTED
    assert attempt.artifacts.trace[0].resolved_model == resolved
    assert check_evidence_run_archive(tmp_path / "export").runs


@pytest.mark.parametrize("relative", [".", "manifest.json", "runs", "saved_trace"])
async def test_linked_export_entries_are_rejected_before_any_content_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str,
) -> None:
    export, manifest, _ = await _exported(tmp_path)
    if relative == "saved_trace":
        relative = _trace_path(manifest, 0)
    linked = export / relative
    original_lstat = Path.lstat

    def linked_stat(path: Path) -> os.stat_result:
        info = original_lstat(path)
        if path == linked:
            return os.stat_result((stat.S_IFLNK | 0o777, *info[1:]))
        return info

    def no_content_read(path: Path) -> bytes:
        raise AssertionError(f"content read before link rejection: {path.name}")

    monkeypatch.setattr(Path, "lstat", linked_stat)
    monkeypatch.setattr(Path, "read_bytes", no_content_read)

    with pytest.raises(ExportIntegrityError, match="linked export entries"):
        check_evidence_run_archive(export)


@pytest.mark.parametrize("location", ["root", "runs"])
async def test_real_directory_links_never_resolve_external_archive_content(
    tmp_path: Path, location: str,
) -> None:
    export, _, _ = await _exported(tmp_path)
    if location == "root":
        target, linked = export, tmp_path / "linked-export"
        directory = linked
    else:
        linked, target = export / "runs", tmp_path / "outside-runs"
        assert linked.resolve().is_relative_to(tmp_path.resolve())
        assert target.parent.resolve() == tmp_path.resolve()
        linked.rename(target)
        directory = export
    linked.symlink_to(target)

    with pytest.raises(ExportIntegrityError, match="linked export entries"):
        check_evidence_run_archive(directory)


async def test_nonregular_export_entries_are_rejected_without_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    export, _, _ = await _exported(tmp_path)
    special = export / "pipe"
    special.touch()
    original = Path.lstat

    def fifo_stat(path: Path) -> os.stat_result:
        info = original(path)
        return os.stat_result((stat.S_IFIFO | 0o600, *info[1:])) if path == special else info

    monkeypatch.setattr(Path, "lstat", fifo_stat)
    monkeypatch.setattr(Path, "read_bytes", lambda p: pytest.fail("read before special-file rejection"))

    with pytest.raises(ExportIntegrityError, match="not a regular file"):
        check_evidence_run_archive(export)


async def test_config_filename_case_collisions_stop_before_any_attempt(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    for family, original_id, scenario_id in (
        ("fire", SMOKE_IN_ROOM, "Fire-A"),
        ("equipment", AIR_HANDLER_FAN_FAULT, "fire-a"),
    ):
        base = json.loads((REPO_SCENARIOS / f"{family}/{original_id}/sensor_and_staff_reports.json").read_text("utf-8"))
        folder = scenarios / family / scenario_id
        folder.mkdir(parents=True)
        (folder / "sensor_and_staff_reports.json").write_text(json.dumps({**base, "scenario_id": scenario_id}), "utf-8")
    catalog = load_seed_catalog(scenarios)
    plan = make_plan((("Fire-A", "clean"), ("fire-a", "clean")))
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")] * 2)
    env = dataclasses.replace(environment(adapter), catalog=catalog)
    log = EvidenceAttemptLog()

    with pytest.raises(ValueError, match="share the config identity"):
        await run_evidence_batch(plan, env, log)

    assert adapter.received == [] and log.attempts == ()


# Check that the trace supports the saved run outcome.


def _contradict_outcome(attempt: CheckedEvidenceAttempt, kind: str) -> CheckedEvidenceAttempt:
    if kind in {"agent_calls", "llm_calls"}:
        measurement = getattr(attempt.record.usage, kind).model_copy(update={"value": 0})
        return dataclasses.replace(attempt, record=attempt.record.model_copy(update={
            "usage": attempt.record.usage.model_copy(update={kind: measurement})}))
    if kind == "scenario_with_call":
        return dataclasses.replace(attempt, record=attempt.record.model_copy(update={
            "execution_status": "failed", "failure_class": "scenario_failed",
            "failure_details": {"code": "SIMULATED_FAILURE"}, "final_outcome": None,
        }))
    changed = _with_refs(attempt, raw_output=None)
    artifacts = dataclasses.replace(changed.artifacts, raw_output=None)
    if kind in {"strip_all", "strip_call", "invalid_without_call"}:
        artifacts = dataclasses.replace(artifacts, trace=(), reasoning_input=(
            artifacts.reasoning_input if kind == "strip_call" else None))
    else:
        [call] = artifacts.trace
        if kind == "none_completion":
            call = call.model_copy(update={"completion_text": None})
        else:
            assert kind == "failed_call"
            call = call.model_copy(update={
                "status": "provider_error", "resolved_model": None,
                "effective_settings": (), "completion_text": None, "finish_reason": None,
                "error": CallError(code="PROVIDER_ERROR", error_type=None,
                                   provider_code="down", retryable=None),
            })
        artifacts = dataclasses.replace(artifacts, trace=(call,))
    if kind == "invalid_without_call":
        changed = dataclasses.replace(changed, record=changed.record.model_copy(update={
            "execution_status": "failed", "failure_class": "invalid_output",
            "failure_details": {"violation_codes": [EMPTY_COMPLETION]}, "final_outcome": None,
        }))
    return dataclasses.replace(changed, artifacts=artifacts)


@pytest.mark.parametrize("archive_action", ["write", "read"])
@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("strip_all", "outcome requires one completed inference result"),
        ("strip_call", "outcome requires one completed inference result"),
        ("none_completion", "completed outcome requires a completion"),
        ("failed_call", "outcome requires one completed inference result"),
        ("agent_calls", "reported agent_calls differs"),
        ("llm_calls", "reported llm_calls differs"),
        ("scenario_with_call", "scenario failure precedes inference"),
        ("invalid_without_call", "outcome requires one completed inference result"),
    ],
)
async def test_export_rejects_outcomes_and_reported_counts_unsupported_by_the_trace(
    tmp_path: Path, archive_action: str, kind: str, message: str,
) -> None:
    result = await _two_runs()
    first, second = result.attempts
    altered = _contradict_outcome(first, kind)
    if archive_action == "write":
        with pytest.raises(ExportIntegrityError, match=message):
            _export(tmp_path, result, (altered, second))
        assert not (tmp_path / "export").exists()
    else:
        _export(tmp_path, result, result.attempts)
        _replace_exported_attempt(tmp_path / "export", altered)
        _replace_raw_output(tmp_path / "export", altered)
        with pytest.raises(ExportIntegrityError, match=message):
            check_evidence_run_archive(tmp_path / "export")


async def test_unavailable_counts_stay_unknown_at_export(tmp_path: Path) -> None:
    result = await _two_runs()
    first, second = result.attempts
    unknown = Measurement.unavailable("not-reported")
    first = dataclasses.replace(first, record=first.record.model_copy(update={
        "usage": first.record.usage.model_copy(update={"agent_calls": unknown, "llm_calls": unknown})}))

    _export(tmp_path, result, (first, second))

    manifest = check_evidence_run_archive(tmp_path / "export")
    stored = load_evidence_run_record_json((tmp_path / "export" / manifest.runs[0]).read_bytes())
    assert stored.usage.agent_calls == stored.usage.llm_calls == unknown


async def test_a_pre_call_rejection_keeps_its_uninvoked_inference_trace(tmp_path: Path) -> None:
    limits = LIMITS.model_copy(update={"max_input_chars": 1})
    plan = make_plan(limits=limits)
    adapter = FakeInferenceAdapter([])
    result = await run_evidence_batch(plan, environment(adapter, limits=limits), EvidenceAttemptLog())

    _export(tmp_path, result, result.attempts)

    [attempt] = result.attempts
    assert attempt.record.failure_class == "inference_rejected"
    assert attempt.record.usage.agent_calls.value == 1 and attempt.record.usage.llm_calls.value == 0
    assert not attempt.artifacts.trace[0].adapter_invoked and adapter.received == []
    assert check_evidence_run_archive(tmp_path / "export").runs


async def test_a_validator_error_keeps_its_completed_inference_trace(tmp_path: Path) -> None:
    plan = make_plan()
    env = dataclasses.replace(environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
                              validator=ExplodingValidator())
    log = EvidenceAttemptLog()
    with pytest.raises(KeyError, match="validator bug"):
        await run_evidence_batch(plan, env, log)
    result = CheckedEvidenceBatch(plan=plan, configs=planned_settings(plan, CATALOG), attempts=log.attempts)

    _export(tmp_path, result, result.attempts)

    [attempt] = result.attempts
    assert attempt.record.failure_class == "runner_error"
    assert attempt.artifacts.trace[0].status == CALL_COMPLETED and attempt.artifacts.raw_output == "{}"
    assert check_evidence_run_archive(tmp_path / "export").runs


@pytest.mark.parametrize("archive_action", ["write", "read"])
@pytest.mark.parametrize("field", ["call_id", "context", "requested_model"])
async def test_inference_result_is_linked_to_its_exact_request(
    tmp_path: Path, archive_action: str, field: str,
) -> None:
    result = await _two_runs()
    first, second = result.attempts
    [call] = first.artifacts.trace
    changed = {
        "call_id": "other-call",
        "context": call.context.model_copy(update={"state_version": 7}),
        "requested_model": call.requested_model.model_copy(update={"model_id": "different-model"}),
    }[field]
    altered = dataclasses.replace(first, artifacts=dataclasses.replace(
        first.artifacts, trace=(call.model_copy(update={field: changed}),)))
    message = f"inference result {field} differs from its request"
    if archive_action == "write":
        with pytest.raises(ExportIntegrityError, match=message):
            _export(tmp_path, result, (altered, second))
        assert not (tmp_path / "export").exists()
    else:
        _export(tmp_path, result, result.attempts)
        _replace_exported_attempt(tmp_path / "export", altered)
        with pytest.raises(ExportIntegrityError, match=message):
            check_evidence_run_archive(tmp_path / "export")


async def _reported_observations() -> CheckedEvidenceBatch:
    plan = make_plan(seeds=(11,), declared_seed_support=SEED_SUPPORTED)
    usage = Usage(input_tokens=Measurement.reported(17), output_tokens=Measurement.reported(9),
                  provider_latency_ms=Measurement.reported(31))
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}", usage=usage)],
                                   supported_settings=frozenset({
                                       "temperature", "top_p", "max_output_tokens", "seed"}))
    return await run_evidence_batch(plan, environment(adapter), EvidenceAttemptLog())


@pytest.mark.parametrize("archive_action", ["write", "read"])
@pytest.mark.parametrize(
    ("field", "reported_source"),
    [
        ("seed", False), ("seed_support", False), ("seed", True),
        ("input_tokens", False), ("output_tokens", False), ("provider_latency_ms", False),
        ("input_tokens", True), ("output_tokens", True), ("provider_latency_ms", True),
        ("tool_calls", False), ("retrieval_calls", False),
    ],
)
async def test_export_observations_cannot_be_invented_or_changed(
    tmp_path: Path, archive_action: str, field: str, reported_source: bool,
) -> None:
    result = await _reported_observations() if reported_source else await _two_runs()
    first, *rest = result.attempts
    if field in {"seed", "seed_support"}:
        update: dict[str, object] = {
            "seed": (12 if reported_source else 11) if field == "seed" else None,
            "seed_support": SEED_SUPPORTED if field == "seed" else SEED_UNSUPPORTED,
        }
        message = "recorded seed differs from its trace observation"
    else:
        observed = getattr(first.record.usage, field)
        invented = Measurement.reported(observed.value + 1 if observed.value is not None else 17)
        update = {"usage": first.record.usage.model_copy(update={field: invented})}
        message = f"reported {field} differs from its trace"
    altered = dataclasses.replace(first, record=first.record.model_copy(update=update))
    if archive_action == "write":
        with pytest.raises(ExportIntegrityError, match=message):
            _export(tmp_path, result, (altered, *rest))
        assert not (tmp_path / "export").exists()
    else:
        _export(tmp_path, result, result.attempts)
        _replace_exported_attempt(tmp_path / "export", altered)
        with pytest.raises(ExportIntegrityError, match=message):
            check_evidence_run_archive(tmp_path / "export")


@pytest.mark.parametrize("unknown", [False, True])
async def test_reported_observations_and_explicit_unknowns_remain_valid(
    tmp_path: Path, unknown: bool,
) -> None:
    result = await _reported_observations()
    [attempt] = result.attempts
    if unknown:
        unavailable = Measurement.unavailable("not-reported")
        attempt = dataclasses.replace(attempt, record=attempt.record.model_copy(update={
            "seed": None, "seed_support": SEED_UNKNOWN, "usage": attempt.record.usage.model_copy(
                update={name: unavailable for name in (
                    "input_tokens", "output_tokens", "provider_latency_ms",
                    "tool_calls", "retrieval_calls",
                )}),
        }))

    _export(tmp_path, result, (attempt,))

    manifest = check_evidence_run_archive(tmp_path / "export")
    stored = load_evidence_run_record_json((tmp_path / "export" / manifest.runs[0]).read_bytes())
    assert stored == attempt.record
    assert stored.seed == (None if unknown else 11)
    assert stored.usage.input_tokens.value == (None if unknown else 17)
