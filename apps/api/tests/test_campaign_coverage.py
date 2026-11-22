"""Campaign coverage source tests: original archives, no new quality oracle.

Fixtures are explicitly scripted engineering observations, not campaign results.
"""

import json

import pytest
from neutral_matrix_fixtures import matrix
from neutral_role_benchmark_probe import installed as role_installation
from test_b4_workflow_installation import scenario_installation
from test_benchmark_failures import retry_config
from test_neutral_benchmark import raw_environment

from incident_platform.agents.router import StateV1RoutingDeriver
from incident_platform.evaluation import campaign_coverage
from incident_platform.evaluation.campaign_coverage import (
    inspect_native_b4_campaign_archive,
    inspect_native_campaign_archive,
    native_metric_coverage,
)
from incident_platform.experiments.b4_native_archive import write_b4_native_archive
from incident_platform.experiments.b4_native_records import freeze_b4_native_config
from incident_platform.experiments.b4_native_scenario import run_b4_native_scenario
from incident_platform.experiments.b4_workflow_installation import b4_bridge_factory
from incident_platform.experiments.benchmark_archive import write_benchmark
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import (
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
)
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.port import ProviderError


def test_all_eight_dimensions_keep_explicit_unavailable_metrics():
    coverage = native_metric_coverage()
    assert {item.dimension for item in coverage} == {
        "task_outcome", "policy_and_authority", "grounding_and_state", "tool_use",
        "multi_agent_contribution", "reliability", "efficiency", "coverage_and_reproducibility",
    }
    assert len(coverage) == 8
    for dimension in coverage:
        assert dimension.original_observations and dimension.unavailable
        assert all(item.value is None and item.reason for item in dimension.unavailable)
    metrics = {item.metric: item for dimension in coverage for item in dimension.unavailable}
    assert "output1" in metrics["task_correctness"].reason
    assert "DEV30" in metrics["paired_dev_interval"].reason
    assert "requires" in metrics["repeated_run_reliability"].reason


async def test_common_pending_and_missing_cells_keep_original_denominator(tmp_path):
    plan, source = matrix()
    reservation = ReservedAttempt(
        run_id="pending-b3", trace_id="pending-b3-trace", config_id=plan.configs[-1].config_id,
        retry_of_run_id=None, usage=_unknown_usage(),
    )
    pending = PendingBenchmarkAttempt(
        reservation=reservation, execution=None, action_trace=None, ingestion_trace=None,
        recovery=None, inputs={}, terminal_actions=(),
    )
    await write_benchmark(
        tmp_path, plan=plan, source=lambda _: source, attempts=(),
        export_id="coverage-empty", created_at="2026-01-01T00:00:00.000000Z", in_flight=pending,
    )
    view = await inspect_native_campaign_archive(tmp_path, expected_plan=plan, source=lambda _: source)
    assert [cell.accounting.status for cell in view.cells] == [
        "missing_or_unexecuted", "missing_or_unexecuted", "pending",
    ]
    assert view.pending == pending
    assert all(not cell.attempts for cell in view.cells)
    assert view.manifest_total_attempt_usage.llm_calls.value is None
    assert view.manifest_total_attempt_usage.llm_calls.reason
    assert {ref.path for ref in view.references} >= {"manifest.json"}
    changed = FrozenBenchmarkPlan(policy_version=plan.policy_version, configs=tuple(reversed(plan.configs)))
    with pytest.raises(ValueError, match="plan differs"):
        await inspect_native_campaign_archive(tmp_path, expected_plan=changed, source=lambda _: source)


async def test_retry_records_usage_and_failures_are_not_quality_filtered(tmp_path):
    config = retry_config()
    adapter = FakeInferenceAdapter([
        FakeReply(error=ProviderError(provider_code="synthetic-unavailable")),
        FakeReply(completion_text="invalid semantic payload"),
    ])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(
        plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="coverage-fixture-owner",
    )
    completed = await owner.execute()
    source = completed.verified.attempts[0].planned_scenario
    view = await inspect_native_campaign_archive(completed.directory, expected_plan=plan, source=lambda _: source)
    cell, = view.cells
    assert cell.accounting.status == "failed"
    assert cell.accounting.attempts == tuple(attempt.record for attempt in completed.verified.attempts)
    assert tuple(attempt.original for attempt in cell.attempts) == completed.verified.attempts
    assert cell.accounting.attempts[1].retry_of_run_id == cell.accounting.attempts[0].run_id
    assert all(attempt.b3_stages is None and attempt.stage_unavailable_reason for attempt in cell.attempts)
    assert view.manifest_sha256 == completed.manifest_sha256
    assert len(adapter.received) == 2


async def test_b3_reuses_original_stage_inspector_without_extra_calls(tmp_path, monkeypatch):
    plan, environment, adapter, *_ = role_installation(monkeypatch)
    owner = OwnedBenchmarkProducer(
        plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="coverage-role-fixture",
    )
    completed = await owner.execute()
    calls = len(adapter.received)
    source = completed.verified.attempts[0].planned_scenario
    view = await inspect_native_campaign_archive(completed.directory, expected_plan=plan, source=lambda _: source)
    attempt, = view.cells[0].attempts
    assert attempt.b3_stages is not None and len(attempt.b3_stages.stages) == 5
    assert attempt.stage_unavailable_reason is None
    assert attempt.original.record.usage == completed.verified.attempts[0].record.usage
    assert len(adapter.received) == calls


def test_b4_missing_attempts_and_independent_expectations(tmp_path, monkeypatch):
    config, _environment, adapter, *_ = scenario_installation(monkeypatch)
    _plan, source = matrix()
    write_b4_native_archive(tmp_path / "b4", config, planned_run_ids=("missing-b4",), attempts=())
    view = inspect_native_b4_campaign_archive(
        tmp_path / "b4", expected_config=config, expected_source=source, planned_run_ids=("missing-b4",),
    )
    assert view.missing_or_unexecuted == ("missing-b4",) and view.attempts == ()
    assert adapter.received == []
    with pytest.raises(ValueError, match="planned attempt"):
        inspect_native_b4_campaign_archive(tmp_path / "b4", expected_config=config,
            expected_source=source, planned_run_ids=("other-b4",))
    changed = freeze_b4_native_config(config_id="different-b4", reference_b3=config.reference_b3,
        workflow_profile=config.workflow_profile)
    with pytest.raises(ValueError, match="frozen configuration"):
        inspect_native_b4_campaign_archive(tmp_path / "b4", expected_config=changed,
            expected_source=source, planned_run_ids=("missing-b4",))
    with pytest.raises(ValueError, match="independent scenario"):
        inspect_native_b4_campaign_archive(tmp_path / "b4", expected_config=config,
            expected_source=source.model_copy(update={"scenario_instance_id": "wrong-case"}),
            planned_run_ids=("missing-b4",))


async def test_b4_policy_stop_retains_null_content_without_scoring_success(tmp_path, monkeypatch):
    config, environment, adapter, _store, storage = scenario_installation(monkeypatch)
    _plan, source = matrix()
    factory = b4_bridge_factory(config, environment, deriver=StateV1RoutingDeriver())

    async def build(context, session, trace):
        state = session.current_state
        storage.rows["incident_heads"] = [{"run_id": state.run_id,
            "incident_id": state.incident_id, "state_version": state.state_version}]
        return await factory(context, session, trace)

    attempt = await run_b4_native_scenario(
        config, environment.common, build, run_id="coverage-b4-run", incident_id="coverage-b4-incident",
        trace_id="coverage-b4-parent", ingestion_trace_id="coverage-b4-ingestion", workflow_id="coverage-b4-workflow",
    )
    directory = tmp_path / "b4"
    write_b4_native_archive(directory, config, planned_run_ids=(attempt.record.run_id,), attempts=(attempt,))
    view = inspect_native_b4_campaign_archive(directory, expected_config=config,
        expected_source=source, planned_run_ids=(attempt.record.run_id,))
    observed, = view.attempts
    assert observed.original == attempt.record
    assert observed.original.workflow_disposition == "policy_terminal"
    assert observed.stages is None and observed.stage_unavailable_reason
    assert observed.candidate is None and observed.accepted_output is None
    assert observed.acceptance_basis is None and observed.output_unavailable_reason
    assert any(ref.path.endswith("policy-outcome.json") for ref in observed.references)
    assert attempt.observed.result.policy.state.observation.accepted_content is None
    assert adapter.received == []


def test_b4_verifier_inventory_is_bound_to_original_manifest_bytes(tmp_path, monkeypatch):
    config, _environment, _adapter, *_ = scenario_installation(monkeypatch)
    _plan, source = matrix()
    directory = tmp_path / "b4"
    write_b4_native_archive(directory, config, planned_run_ids=("original",), attempts=())
    path = directory / "manifest.json"
    original = path.read_bytes()
    changed = json.loads(original)
    changed.update(planned_run_ids=["replacement"], missing_or_unexecuted=["replacement"])
    verify = campaign_coverage.verify_b4_native_archive

    def substituted(location):
        path.write_text(json.dumps(changed))
        try:
            return verify(location)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(campaign_coverage, "verify_b4_native_archive", substituted)
    with pytest.raises(ValueError, match="original manifest snapshot"):
        inspect_native_b4_campaign_archive(directory, expected_config=config,
            expected_source=source, planned_run_ids=("replacement",))
    assert path.read_bytes() == original


async def test_b4_original_verification_entry_and_acceptance_are_extracted_without_new_calls(tmp_path, monkeypatch):
    import test_owned_adaptive_admission
    from test_b4_native_archive_execution import reference_config
    from test_owned_adaptive_workflow import sourceful

    from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowBridge
    from incident_platform.experiments.b4_native_runner import run_b4_native_attempt

    original_profile = test_owned_adaptive_admission.neutral_profile()
    profile = original_profile.model_copy(update={
        "tool_limits": original_profile.tool_limits.model_copy(update={"max_attempts": 2}),
    })
    monkeypatch.setattr(test_owned_adaptive_admission, "neutral_profile", lambda: profile)
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    episode = workflow.profile.adaptive.episode
    config = freeze_b4_native_config(config_id="coverage-assessed-b4",
        reference_b3=reference_config(episode), workflow_profile=workflow.profile)
    attempt = await run_b4_native_attempt(
        config, B4OwnedWorkflowBridge(workflow, episode), workflow_id="workflow",
        run_id=created.execution.initial_basis.run_id,
        incident_id=created.execution.initial_basis.incident_id,
        trace_id=created.execution.trace_id, source_receipt_ids=(),
        expected_initial_basis=created.execution.initial_basis,
    )
    directory = tmp_path / "assessed-b4"
    write_b4_native_archive(directory, config, planned_run_ids=(attempt.record.run_id,), attempts=(attempt,))
    calls = len(adapter.received)
    _plan, source = matrix()
    view = inspect_native_b4_campaign_archive(directory, expected_config=config,
        expected_source=source, planned_run_ids=(attempt.record.run_id,))
    observed, = view.attempts
    assert attempt.snapshot is not None
    history = attempt.snapshot.history
    assert history.verification is not None and history.completion is not None
    assert observed.candidate == history.verification.entry.candidate
    assert observed.acceptance_basis == history.verification.entry.context.basis
    assert observed.accepted_output == history.completion.original_acceptance.result.output
    assert observed.acceptance_outcome == history.completion.original_acceptance.result.outcome
    assert len(adapter.received) == calls
