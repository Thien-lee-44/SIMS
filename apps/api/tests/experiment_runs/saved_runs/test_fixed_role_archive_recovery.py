"""Check how B3 reads inputs, calls all five roles and reads saved results after starting again."""

import argparse
import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from test_raw_evidence_runs import CATALOG

from incident_platform.agents.role_ids import ROLE_SITUATION_ASSESSMENT
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.experiments.runs.role_execution import execute_role_batch
from incident_platform.experiments.runs.role_runner import (
    InMemoryRoleAttemptLog,
    RoleAttemptEnvironment,
    run_role_attempt,
)
from incident_platform.experiments.runs.simulate_roles import (
    SimulatedRoleAdapter,
    simulated_environment,
    simulated_plan,
)
from incident_platform.experiments.storage.role_archive import save_role_archive, verify_role_export
from incident_platform.experiments.storage.role_checkpoints import RoleCheckpointStore
from incident_platform.experiments.storage.role_records import RoleExecutionPlan
from incident_platform.experiments.storage.run_records import (
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_TIMED_OUT,
)
from incident_platform.inference import AdapterResponse, InferenceRequest
from incident_platform.inference.model import CALL_CANCELLED, CALL_TIMED_OUT, ROLE_INPUT_FIELD
from incident_platform.inference.port import InferencePort
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES, SMOKE_IN_ROOM
from incident_platform.scenario.model import BASE_REPORTS


def profile() -> tuple[RoleExecutionPlan, RoleAttemptEnvironment, SimulatedRoleAdapter]:
    args = argparse.Namespace(scenario_id=SMOKE_IN_ROOM, scenario_input_id=REPORTS_WITH_COPIES, variant=BASE_REPORTS,
        batch_id="test-b3", repetitions=1, origin="2026-10-24T00:00:00.000000Z")
    plan = simulated_plan(args, CATALOG)
    adapter = SimulatedRoleAdapter()
    return plan, simulated_environment(plan, CATALOG, adapter), adapter


@pytest.mark.asyncio
async def test_actual_roles_archive_replays_without_provider_or_state_promotion(tmp_path: Path) -> None:
    plan, environment, adapter = profile()
    result = await run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog())
    execution = result.execution
    assert result.record.execution_status == RUN_COMPLETED
    assert result.record.final_outcome == HUMAN_HANDOFF
    assert adapter.dispatches == 5
    assert execution.initial_state.state_version == 0
    assert execution.role_initial_state.state_version == len(execution.stored_evidence) == 4
    assert len(execution.ingestion_deltas) == 4 and not execution.role_deltas
    assert execution.acceptance is not None and execution.acceptance.result is not None
    assert execution.acceptance.result.output is None
    assert execution.acceptance.result.verification is not None
    assert all(j.status == CLAIM_UNCERTAIN for j in execution.acceptance.result.verification.claim_checks)
    assert result.ingestion_trace.trace_id != result.action_trace.trace_id
    assert len(execution.calls) == 5 and len(execution.stages) == 5
    assert result.record.usage.provider_latency_ms.value is None
    verified = await save_role_archive(tmp_path / "bundle", plan=plan, attempts=(result,), environment=environment,
        export_id="test", created_at=result.record.finished_at)
    assert verified.recorded_calls_checked == 5
    reloaded = await verify_role_export(tmp_path / "bundle", environment=environment, expected_plan=plan)
    assert reloaded.attempts[0].execution == execution
    assert adapter.dispatches == 5


@pytest.mark.asyncio
async def test_restart_reads_saved_write_records_without_calling_the_model(tmp_path: Path) -> None:
    plan, environment, adapter = profile()
    store = RoleCheckpointStore(tmp_path / "authority", environment)
    head = await execute_role_batch(plan, environment, checkpoint_store=store, bundle_directory=tmp_path / "bundles")
    assert head.sequence == 2 and adapter.dispatches == 5
    resumed = await execute_role_batch(plan, environment,
        checkpoint_store=RoleCheckpointStore(tmp_path / "authority", environment), bundle_directory=tmp_path / "bundles")
    assert resumed.manifest_sha256 == head.manifest_sha256
    assert adapter.dispatches == 5


class FailingAdapter(SimulatedRoleAdapter):
    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.dispatches += 1
        raise RuntimeError("synthetic provider unavailable")


@pytest.mark.asyncio
async def test_failed_provider_prefix_is_saved_without_accepted_content(tmp_path: Path) -> None:
    plan, environment, _ = profile()
    adapter = FailingAdapter()
    environment = replace(environment, port_factory=lambda recorder: InferencePort(adapter,
        recorder=recorder, limits=plan.configs[0].common_factors.inference.limits))
    result = await run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog())
    assert result.record.failure_class == "provider_error"
    assert result.execution.acceptance is None
    assert [s.status for s in result.execution.stages] == ["error", *("not_started",) * 4]
    assert adapter.dispatches == 1
    verified = await save_role_archive(tmp_path / "failed", plan=plan, attempts=(result,), environment=environment,
        export_id="failed", created_at=result.record.finished_at)
    assert verified.recorded_calls_checked == 0
    assert verified.attempts[0].record.execution_status == RUN_FAILED


class WaitingAdapter(SimulatedRoleAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.dispatches += 1
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


@pytest.mark.asyncio
async def test_cancelled_call_saves_completed_steps_and_checkpoint(tmp_path: Path) -> None:
    plan, environment, _ = profile()
    adapter = WaitingAdapter()
    environment = replace(environment, port_factory=lambda recorder: InferencePort(adapter,
        recorder=recorder, limits=plan.configs[0].common_factors.inference.limits))
    store = RoleCheckpointStore(tmp_path / "authority", environment)
    task = asyncio.create_task(execute_role_batch(plan, environment,
        checkpoint_store=store, bundle_directory=tmp_path / "bundles"))
    await asyncio.wait_for(adapter.entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    head = await store.latest(plan)
    assert head is not None and head.sequence == 2
    result = head.verified.attempts[0]
    assert result.record.execution_status == RUN_CANCELLED
    assert result.execution.calls[0].status == CALL_CANCELLED
    assert result.execution.acceptance is None and adapter.dispatches == 1


@pytest.mark.asyncio
async def test_recovery_checks_procedure_bytes_and_evaluation_separately(tmp_path: Path) -> None:
    from sop_evaluation_test_setup import definition, json_bytes, prior_ref, setup
    from test_fixed_role_settings import rehash

    from incident_platform.evidence.loader import dump_evidence
    from incident_platform.experiments.runs.role_runner import RoleRuntimeResources
    from incident_platform.experiments.runs.simulate_roles import simulated_resources
    from incident_platform.inference.model import RunContext
    from incident_platform.output.full_validator import FullOutputContext
    from incident_platform.output.policy import ExecutionCounts
    from incident_platform.sop import dump_sop_evaluation, evaluate_sop
    from incident_platform.state.evidence_session import EvidenceStateHistory
    from incident_platform.state.model import IncidentState

    plan, environment, adapter = profile()
    doc = plan.configs[0].model_dump(mode="json", exclude_unset=True)
    doc["configuration_specific"]["resources"]["source_material_policy"]["max_evaluations"] = 1
    doc["common_factors"]["sop"] = {"status": "unresolved", "identity": None, "version": None,
        "reason": "Check that saved runs use the original source reader."}
    config = rehash(doc)
    plan = RoleExecutionPlan(configs=(config,), execution_scope="scripted_model")
    history_readers = []

    def resources(context: RunContext, history: EvidenceStateHistory) -> RoleRuntimeResources:
        runtime = simulated_resources(context, history)
        records = [dump_evidence(r) for r in history.stored_evidence_records]
        sources, state, inp = setup(records, sop=definition(mandatory=False),
                                    state=history.current_state.model_dump(mode="json"))
        sources.records = {(context.run_id, r["evidence_id"]): json_bytes(r) for r in records}
        evaluation = evaluate_sop("synthetic-b3-current", inp, saved_state=state, source_reader=sources)
        raw = json_bytes(dump_sop_evaluation(evaluation))

        class CurrentEvaluationReader:
            def load(self, reference: object) -> bytes | None:
                return raw if getattr(reference, "evaluation_id", None) == evaluation.evaluation_id else None

        evaluation_reader = CurrentEvaluationReader()
        history_readers.append(sources)

        def output(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
            selected = runtime.output_context(state, counts).model_dump(mode="json")
            selected["sop_evaluations"] = [prior_ref(evaluation)]
            return FullOutputContext.model_validate(selected)

        return replace(runtime, source_reader=sources, evaluation_reader=evaluation_reader, output_context=output)

    environment = replace(environment, resources=resources)
    result = await run_role_attempt(config, environment, InMemoryRoleAttemptLog())
    assert result.record.execution_status == RUN_COMPLETED
    assert any(r.operation == "sop" and r.documents for r in result.execution.source_reads)
    assert any(r.operation == "current_evaluation" and r.documents for r in result.execution.source_reads)
    assert all(not source.history.evaluations for source in history_readers)
    verified = await save_role_archive(tmp_path / "sources", plan=plan, attempts=(result,), environment=environment,
        export_id="sources", created_at=result.record.finished_at)
    assert verified.recorded_calls_checked == 5
    assert adapter.dispatches == 5
    assert all(not source.history.evaluations for source in history_readers)


@pytest.mark.asyncio
async def test_provider_timeout_is_recorded_with_the_configured_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, environment, _ = profile()
    adapter = WaitingAdapter()
    environment = replace(environment, port_factory=lambda recorder: InferencePort(adapter,
        recorder=recorder, limits=plan.configs[0].common_factors.inference.limits))
    real_timeout = asyncio.timeout
    timeouts = []

    def observed_timeout(delay: float | None) -> asyncio.Timeout:
        timeout = real_timeout(delay)
        timeouts.append((delay, timeout))
        return timeout

    monkeypatch.setattr(asyncio, "timeout", observed_timeout)
    task = asyncio.create_task(run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog()))
    await asyncio.wait_for(adapter.entered.wait(), 2)
    delay, active = timeouts[-1]
    assert delay == plan.configs[0].common_factors.inference.timeout_ms / 1000
    active.reschedule(asyncio.get_running_loop().time())
    result = await asyncio.wait_for(task, 1)
    assert result.record.execution_status == RUN_TIMED_OUT
    assert result.execution.calls[0].status == CALL_TIMED_OUT
    assert result.execution.acceptance is None
    await save_role_archive(tmp_path / "timeout", plan=plan, attempts=(result,), environment=environment,
        export_id="timeout", created_at=result.record.finished_at)
    assert adapter.dispatches == 1


@pytest.mark.asyncio
async def test_actual_ingestion_dependency_failure_never_dispatches_roles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.scenario.scheduler import EvidenceSubmission
    from incident_platform.state.evidence_session import EvidenceStateSession

    plan, environment, adapter = profile()

    async def failed_submit(self: EvidenceStateSession, submission: EvidenceSubmission) -> object:
        raise RuntimeError("synthetic ingestion dependency unavailable")

    monkeypatch.setattr(EvidenceStateSession, "submit", failed_submit)
    result = await run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog())
    assert result.record.failure_class == "scenario_failed"
    assert not result.execution.stages and not result.execution.calls
    assert adapter.dispatches == 0
    await save_role_archive(tmp_path / "ingestion", plan=plan, attempts=(result,), environment=environment,
        export_id="ingestion", created_at=result.record.finished_at)


@pytest.mark.asyncio
async def test_uncertain_reservation_blocks_restart_before_any_role(tmp_path: Path) -> None:
    from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
    from incident_platform.experiments.runs.paired_execution import (
        UncertainExecutionError,
        _unknown_usage,
    )

    plan, environment, adapter = profile()
    store = RoleCheckpointStore(tmp_path / "authority", environment)
    initial = tmp_path / "initial"
    await save_role_archive(initial, plan=plan, attempts=(), environment=environment, export_id="initial",
                            created_at=environment.clock().isoformat(), checkpoint=True)
    head = await store.commit(initial, plan=plan, parent=None)
    reservation = ReservedAttempt(run_id="uncertain-run", trace_id="uncertain-trace",
        config_id=plan.configs[0].config_id, retry_of_run_id=None, usage=_unknown_usage())
    unfinished_archive = tmp_path / "unfinished-run"
    await save_role_archive(unfinished_archive, plan=plan, attempts=(), environment=environment, export_id="unfinished-run",
        created_at=environment.clock().isoformat(), checkpoint_sequence=1,
        parent_manifest_sha256=head.manifest_sha256, in_flight=reservation, checkpoint=True)
    await store.commit(unfinished_archive, plan=plan, parent=head)
    with pytest.raises(UncertainExecutionError):
        await execute_role_batch(plan, environment, checkpoint_store=store, bundle_directory=tmp_path / "bundles")
    assert adapter.dispatches == 0


@pytest.mark.asyncio
async def test_actual_role_proposal_has_separate_state_history_and_exact_replay(tmp_path: Path) -> None:
    import json

    from incident_state_test_data import delta_doc
    from test_fixed_role_settings import rehash

    plan, environment, _ = profile()
    document = plan.configs[0].model_dump(mode="json", exclude_unset=True)
    document["configuration_specific"]["orchestration"]["max_proposals_per_response"] = 1
    config = rehash(document)
    plan = RoleExecutionPlan(configs=(config,), execution_scope="scripted_model")

    class ProposingAdapter(SimulatedRoleAdapter):
        async def generate(self, request: InferenceRequest) -> AdapterResponse:
            result = await super().generate(request)
            if request.context.role != ROLE_SITUATION_ASSESSMENT:
                return result
            content = json.loads(request.messages[-1].content)
            assert result.completion_text is not None
            reply = json.loads(result.completion_text)
            basis = content[ROLE_INPUT_FIELD]["basis"]
            reply["proposals"] = [{"gate": {"kind": "domain"}, "delta": delta_doc(
                basis["state_version"], [{"op": "add_hypothesis", "hypothesis": {
                    "hypothesis_id": "synthetic-uncertainty", "statement": "Unresolved synthetic interpretation.",
                    "assessment": "unknown", "evidence_refs": [],
                }}], run_id=basis["run_id"], incident_id=basis["incident_id"], actor=content["installed_actor"])}]
            return result.model_copy(update={"completion_text": json.dumps(reply)})

    adapter = ProposingAdapter()
    environment = replace(environment, port_factory=lambda recorder: InferencePort(adapter,
        recorder=recorder, limits=config.common_factors.inference.limits))
    result = await run_role_attempt(config, environment, InMemoryRoleAttemptLog())
    assert result.record.execution_status == RUN_COMPLETED
    assert len(result.execution.ingestion_deltas) == 4
    assert len(result.execution.role_deltas) == 1
    assert result.execution.final_state.state_version == 5
    assert result.execution.stages[0].accepted_delta_ids == (result.execution.role_deltas[0].delta_id,)
    verified = await save_role_archive(tmp_path / "proposal", plan=plan, attempts=(result,), environment=environment,
        export_id="proposal", created_at=result.record.finished_at)
    assert verified.recorded_calls_checked == 5 and adapter.dispatches == 5


@pytest.mark.asyncio
async def test_verification_reuses_exact_detached_assessment_context(tmp_path: Path) -> None:
    import json

    from incident_platform.experiments.runs.role_runner import RoleRuntimeResources
    from incident_platform.experiments.runs.simulate_roles import simulated_resources
    from incident_platform.inference.model import RunContext
    from incident_platform.output.full_validator import FullOutputContext
    from incident_platform.output.policy import ExecutionCounts
    from incident_platform.state.evidence_session import EvidenceStateHistory
    from incident_platform.state.model import IncidentState

    plan, environment, adapter = profile()
    observed_selections: list[list[FullOutputContext]] = []

    def resources(scope: RunContext, history: EvidenceStateHistory) -> RoleRuntimeResources:
        runtime = simulated_resources(scope, history)
        selected: list[FullOutputContext] = []
        observed_selections.append(selected)

        def context(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
            original = runtime.output_context(state, counts)
            if counts.agent_call_count == 4:
                if selected:
                    # A second selector invocation would silently substitute another scope.
                    return original.model_copy(update={"evidence_sources": ()})
                selected.append(original)
            return original

        return replace(runtime, output_context=context)

    environment = replace(environment, resources=resources)
    result = await run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog())
    assert result.record.execution_status == RUN_COMPLETED
    assert result.execution.acceptance is not None
    assert result.execution.acceptance.context == observed_selections[0][0]
    request = result.execution.stages[-1].requests[0]
    material = json.loads(request.messages[-1].content)["material_claims"]
    actual_refs = {r.evidence_id for r in observed_selections[0][0].evidence_sources}
    assert material and all({r["evidence_id"] for r in c["original"]["evidence_refs"]} <= actual_refs for c in material)
    assert len([c for c in result.execution.output_contexts if c.counts.agent_call_count == 4]) == 1
    verified = await save_role_archive(tmp_path / "context", plan=plan, attempts=(result,), environment=environment,
        export_id="context", created_at=result.record.finished_at)
    assert verified.recorded_calls_checked == 5 and adapter.dispatches == 5
    assert all(len(c) == 1 for c in observed_selections)


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["missing", "delayed", "duplicate", "conflicting", "stale_irrelevant"])
async def test_all_supported_delivery_variants_use_actual_ingestion(tmp_path: Path, variant: str) -> None:
    args = argparse.Namespace(scenario_id=SMOKE_IN_ROOM, scenario_input_id=REPORTS_WITH_COPIES, variant=variant,
        batch_id="test-variants", repetitions=1, origin="2026-10-24T00:00:00.000000Z")
    plan = simulated_plan(args, CATALOG)
    adapter = SimulatedRoleAdapter()
    environment = simulated_environment(plan, CATALOG, adapter)
    result = await run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog())
    assert result.record.execution_status == RUN_COMPLETED
    assert result.execution.role_initial_state.state_version == len(result.execution.stored_evidence)
    await save_role_archive(tmp_path / variant, plan=plan, attempts=(result,), environment=environment,
        export_id=variant, created_at=result.record.finished_at)
    assert adapter.dispatches == 5


@pytest.mark.asyncio
async def test_retry_keeps_failed_steps_and_uses_new_run_ids(tmp_path: Path) -> None:
    from test_fixed_role_settings import rehash

    plan, environment, _ = profile()
    document = plan.configs[0].model_dump(mode="json", exclude_unset=True)
    document["common_factors"]["inference"]["retry"].update(max_attempts=2, retry_on=["provider_error"])
    config = rehash(document)
    plan = RoleExecutionPlan(configs=(config,), execution_scope="scripted_model")

    class RetryAdapter(SimulatedRoleAdapter):
        async def generate(self, request: InferenceRequest) -> AdapterResponse:
            if self.dispatches == 0:
                self.dispatches += 1
                raise RuntimeError("synthetic transient provider failure")
            return await super().generate(request)

    adapter = RetryAdapter()
    environment = replace(environment, port_factory=lambda recorder: InferencePort(adapter,
        recorder=recorder, limits=config.common_factors.inference.limits))
    head = await execute_role_batch(plan, environment, checkpoint_store=RoleCheckpointStore(tmp_path / "authority", environment),
        bundle_directory=tmp_path / "bundles")
    first, second = head.verified.attempts
    assert first.record.failure_class == "provider_error"
    assert second.record.execution_status == RUN_COMPLETED
    assert second.record.retry_of_run_id == first.record.run_id
    assert second.record.run_id != first.record.run_id and adapter.dispatches == 6
    assert first.execution.initial_state.evidence_refs == second.execution.initial_state.evidence_refs == ()
    assert head.sequence == 4


@pytest.mark.asyncio
async def test_resume_and_inspection_leave_saved_verification_unchanged(tmp_path: Path) -> None:
    from test_raw_evidence_runs import REPO_SCENARIOS

    from incident_platform.experiments.commands.role_runs import parser, run

    arguments = ["simulate", "--scenarios", str(REPO_SCENARIOS), "--bundles", str(tmp_path / "bundles"),
        "--checkpoint-store", str(tmp_path / "authority")]
    first = await run(parser().parse_args(arguments))
    second = await run(parser().parse_args(arguments))
    directory = tmp_path / "bundles" / "result"
    assert directory == Path(str(first["directory"])) == Path(str(second["directory"]))
    from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
    assert (directory / FINAL_RESULT_NAME).is_file()
    assert not any((path / FINAL_RESULT_NAME).exists() for path in directory.parent.glob("checkpoint-*"))
    third = await run(parser().parse_args(["inspect", str(first["directory"]), "--scenarios", str(REPO_SCENARIOS)]))
    assert first["runtime_provider_dispatches_this_process"] == 5
    assert second["runtime_provider_dispatches_this_process"] == third["runtime_provider_dispatches_this_process"] == 0
    assert third["new_claim_review_count"] == 0
    assert third["recorded_calls_checked"] == 5
    assert third["notice"] == "This run uses a scripted test model."


@pytest.mark.asyncio
async def test_incomplete_call_measurements_are_unknown_not_zero() -> None:
    from incident_platform.experiments.storage.role_records import role_usage

    plan, environment, _ = profile()
    result = await run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog())
    incomplete = result.execution.model_copy(update={"calls": ()})
    usage = role_usage(incomplete)
    assert usage.agent_calls.value == 5
    assert usage.llm_calls.value is None and usage.input_tokens.value is None
    assert usage.output_tokens.value is None and usage.provider_latency_ms.value is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["dependency", "invalid_context", "invalid_response"])
async def test_runtime_failures_remain_attempts_not_success(tmp_path: Path, failure: str) -> None:
    from incident_platform.experiments.runs.role_runner import RoleRuntimeResources
    from incident_platform.inference.model import RunContext
    from incident_platform.state.evidence_session import EvidenceStateHistory

    plan, environment, adapter = profile()
    installed = environment.resources

    def failed_resources(context: RunContext, history: EvidenceStateHistory) -> RoleRuntimeResources:
        if failure == "dependency":
            raise RuntimeError("synthetic resource dependency unavailable")
        result = installed(context, history)
        return replace(result, output_context=lambda state, counts: result.output_context(state, counts).model_copy(
            update={"run_id": "foreign-run"}))

    if failure == "invalid_response":
        from incident_platform.inference import FakeInferenceAdapter, FakeReply
        broken = FakeInferenceAdapter([FakeReply(completion_text="not-json")])
        environment = replace(environment, port_factory=lambda recorder: InferencePort(broken,
            recorder=recorder, limits=plan.configs[0].common_factors.inference.limits))
    else:
        environment = replace(environment, resources=failed_resources)
    log = InMemoryRoleAttemptLog()
    if failure == "invalid_response":
        result = await run_role_attempt(plan.configs[0], environment, log)
    else:
        with pytest.raises((ValueError, RuntimeError)):
            await run_role_attempt(plan.configs[0], environment, log)
        result = log.attempts[0]
        assert adapter.dispatches == 0
    assert result.record.execution_status == RUN_FAILED and result.execution.acceptance is None
    await save_role_archive(tmp_path / failure, plan=plan, attempts=(result,), environment=environment,
        export_id=failure, created_at=result.record.finished_at)


@pytest.mark.asyncio
async def test_partial_ingestion_failure_keeps_confirmed_prefix_without_roles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult
    from incident_platform.state.evidence_session import EvidenceStateSession

    plan, environment, adapter = profile()
    original = EvidenceStateSession.submit
    deliveries = 0

    async def fail_second(self: EvidenceStateSession, submission: EvidenceSubmission) -> SubmissionResult:
        nonlocal deliveries
        deliveries += 1
        if deliveries == 2:
            raise RuntimeError("synthetic failure before second registration")
        return await original(self, submission)

    monkeypatch.setattr(EvidenceStateSession, "submit", fail_second)
    result = await run_role_attempt(plan.configs[0], environment, InMemoryRoleAttemptLog())
    assert result.record.failure_class == "scenario_failed"
    assert result.execution.role_initial_state.state_version == 1
    assert len(result.execution.stored_evidence) == len(result.execution.ingestion_deltas) == 1
    assert not result.execution.stages and adapter.dispatches == 0
    await save_role_archive(tmp_path / "partial", plan=plan, attempts=(result,), environment=environment,
        export_id="partial", created_at=result.record.finished_at)
