"""Actual common lifecycle + role journal + terminal archive, transactional unit doubles only."""

import pytest
from neutral_role_benchmark_probe import installed

from incident_platform.agents.roles import ROLE_SET
from incident_platform.evaluation.b3_failure_analysis import (
    FailureEvidence,
    inspect_b3_attempt,
    propose_candidate_signal,
)
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer


def test_neutral_matrix_freezes_capacity_for_each_fixed_role_span():
    from neutral_matrix_fixtures import matrix
    from test_neutral_benchmark import selected_config

    base, _ = selected_config("B1")
    plan, _ = matrix()
    role_config = plan.configs[-1]
    role_count = len(role_config.configuration_specific.profile.roles)
    before = base.common_factors.resources.trace_limits
    expected = before.model_copy(
        update={
            "max_actions": before.max_actions + role_count,
            "max_events": before.max_events + 2 * role_count,
            "max_total_bytes": (
                before.max_total_bytes + 2 * role_count * before.max_event_bytes
            ),
        }
    )
    assert all(
        config.common_factors.resources.trace_limits == expected for config in plan.configs
    )
    assert role_config.configuration_specific.profile.trace_limits == expected


async def test_actual_sourceful_b3_lifecycle_archives_original_journal_and_terminal(monkeypatch, tmp_path):
    plan, environment, adapter, _store, _observations, storage, assessor = installed(monkeypatch)
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    completed = await owner.execute()
    attempt, = completed.verified.attempts
    assert attempt.record.execution_status == "completed", attempt.record.failure_details
    assert len(adapter.received) == 6 and attempt.record.usage.llm_calls.value == 6
    assert attempt.execution.acceptance.context.counts.agent_call_count == 5
    assert attempt.execution.role_events and len(attempt.execution.tools) == 1
    assert attempt.active_history.target == attempt.record.acceptance_basis.state
    terminal, = attempt.terminal_actions
    assert terminal.status == "completed" and terminal.outcome.disposition == "committed"
    assert terminal.outcome.state.active_basis == attempt.record.acceptance_basis.state
    assert len(storage.rows["terminal_outbox"]) == 1 and assessor.calls == 0
    inspected = inspect_b3_attempt(attempt)
    assert tuple(stage.role_id for stage in inspected.stages) == tuple(
        role.role_id for role in ROLE_SET
    )
    assert all(stage.status == "completed" for stage in inspected.stages)
    assert sum(stage.agent_calls.value or 0 for stage in inspected.stages) == 6
    assert sum(stage.retrieval_calls.value or 0 for stage in inspected.stages) == 1
    assert inspected.terminal_outcome is not None
    assert inspected.terminal_outcome == attempt.record.terminal_outcome
    assert all(
        projection.state.run_id == attempt.record.run_id
        for stage in inspected.stages
        for projection in stage.projections
    )
    assert (await owner.execute()).manifest_sha256 == completed.manifest_sha256
    assert len(adapter.received) == 6

    from dataclasses import replace

    import pytest

    from incident_platform.experiments.benchmark_artifacts import check_attempt_join
    from incident_platform.experiments.benchmark_observations import (
        check_benchmark_observations,
    )
    from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2
    from incident_platform.experiments.export import ExportIntegrityError
    from incident_platform.tracing.model import RoleOperation, StartedEvent
    config = plan.configs[0]
    check_benchmark_observations(config, attempt)
    role_start = next(
        event
        for event in attempt.action_trace.events
        if isinstance(event, StartedEvent)
        and isinstance(event.details.operation, RoleOperation)
    )
    incomplete_role_trace = attempt.action_trace.model_copy(
        update={
            "events": tuple(
                event
                for event in attempt.action_trace.events
                if event.action_id != role_start.action_id
            )
        }
    )
    with pytest.raises(ExportIntegrityError, match="fixed-role action coverage"):
        check_benchmark_observations(
            config,
            replace(attempt, action_trace=incomplete_role_trace),
        )
    repeated_role_trace = attempt.action_trace.model_copy(
        update={
            "events": attempt.action_trace.events
            + tuple(
                event
                for event in attempt.action_trace.events
                if event.action_id == role_start.action_id
            )
        }
    )
    with pytest.raises(ExportIntegrityError, match="fixed-role action coverage"):
        check_benchmark_observations(
            config,
            replace(attempt, action_trace=repeated_role_trace),
        )
    # Original active history and terminal n+1 remain distinct at every join.
    for changed in (
        replace(attempt, active_history=None),
        replace(attempt, terminal_actions=()),
        replace(attempt, action_trace=attempt.action_trace.model_copy(update={"trace_id": "different"})),
        replace(attempt, recovery=attempt.recovery.model_copy(update={"initial_snapshot_id": "different"})),
        replace(attempt, active_history=attempt.active_history.model_copy(update={"target":
            attempt.active_history.target.model_copy(update={"state_version": attempt.active_history.target.state_version + 1})})),
        replace(attempt, terminal_actions=(terminal.model_copy(update={"run_id": "different"}),)),
        replace(attempt, terminal_actions=(terminal.model_copy(update={"acceptance_basis":
            terminal.acceptance_basis.model_copy(update={"state_version": terminal.acceptance_basis.state_version + 1})}),)),
        replace(attempt, execution=attempt.execution.model_copy(update={"acceptance": None})),
    ):
        with pytest.raises(ValueError):
            check_attempt_join(changed, config)
    original = attempt.execution
    for changes in (
        {"role_execution": None},
        {"call_prefix": original.call_prefix[:-1], "verifier_call_id": None, "acceptance": None},
        {"tools": ()},
        {"tools": (original.tools[0].model_copy(update={"handler_invoked": False}),)},
        {"acceptance": None},
        {"planning_call_id": original.payload_scopes[0].call_id},
    ):
        with pytest.raises(ValueError):
            CommonExecutionRecordV2.model_validate(original.model_copy(update=changes))


async def test_actual_b3_source_commit_unknown_keeps_pending_history_and_no_redispatch(monkeypatch, tmp_path):
    import pytest

    from incident_platform.experiments.paired_execution import UncertainExecutionError
    from incident_platform.persistence.errors import CommitOutcomeUnknown
    from incident_platform.persistence.role_tool_store import RoleToolStore

    plan, environment, adapter, store, _observations, storage, _assessor = installed(monkeypatch)
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    original = RoleToolStore.commit_tool

    async def lost_acknowledgement(self, execution_id, call_id):
        await original(self, execution_id, call_id)
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(RoleToolStore, "commit_tool", lost_acknowledgement)
    with pytest.raises(CommitOutcomeUnknown):
        await owner.execute()
    retained = await owner.inspect()
    assert retained is not None and not retained.verified.attempts
    pending = retained.verified.manifest.in_flight
    assert pending is not None and pending.recovery.pending_state_receipt is not None
    assert pending.recovery.pending_state_receipt not in pending.recovery.state_receipt_ids
    assert len(pending.execution.calls) == len(adapter.received) == 3
    assert len(pending.execution.tools) == 1 and pending.execution.tools[0].handler_invoked
    assert pending.execution.acceptance is None and not pending.terminal_actions
    assert pending.active_history.target.state_version < (await store.current_state(
        pending.execution.run_id, pending.execution.incident_id)).state_version
    assert not storage.rows.get("terminal_outbox")
    with pytest.raises(UncertainExecutionError):
        await owner.execute()
    assert len(adapter.received) == 3


@pytest.mark.parametrize("failure_class", ["provider_error", "timeout"])
async def test_actual_b3_known_provider_failure_is_not_unknown_state(
    monkeypatch, tmp_path, failure_class,
):
    from incident_platform.evaluation.benchmark_accounting import inspect_benchmark_accounting
    from incident_platform.inference import FakeInferenceAdapter, FakeReply
    from incident_platform.inference.port import ProviderError

    plan, environment, adapter, _store, _observations, storage, _assessor = installed(monkeypatch)
    async def failed(request):
        adapter._replies.append(
            FakeReply(hang=True) if failure_class == "timeout"
            else FakeReply(error=ProviderError(provider_code="synthetic-unavailable"))
        )
        return await FakeInferenceAdapter.generate(adapter, request)
    adapter.generate = failed
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    completed = await owner.execute()
    attempt, = completed.verified.attempts
    assert attempt.record.failure_class == failure_class, attempt.record.failure_details
    expected_status = "timeout" if failure_class == "timeout" else "failed"
    assert attempt.record.execution_status == expected_status
    assert attempt.record.state_commit_status == "confirmed_durable"
    assert attempt.record.final_basis.state == attempt.active_history.target
    assert len(attempt.execution.calls) == len(adapter.received) == 1
    assert attempt.execution.acceptance is None and not attempt.terminal_actions
    inspected = inspect_b3_attempt(attempt)
    assert inspected.stages[0].status == "failed"
    assert inspected.stages[0].failure_codes == (
        "TIMEOUT" if failure_class == "timeout" else "PROVIDER_ERROR",
    )
    assert all(stage.status == "not_started" for stage in inspected.stages[1:])
    assert not storage.rows.get("terminal_outbox")
    assert (await owner.execute()).manifest_sha256 == completed.manifest_sha256
    assert len(adapter.received) == 1
    accounting = await inspect_benchmark_accounting(
        completed.directory, expected_plan=plan, source=lambda _: attempt.planned_scenario,
    )
    assert accounting.cells[0].status == expected_status
    assert accounting.cells[0].attempts == (attempt.record,)
    assert accounting.manifest_sha256 == completed.manifest_sha256
    assert len(adapter.received) == 1


def test_candidate_signal_scaffold_never_promotes_dev_failure_evidence():
    empty = propose_candidate_signal("missing_information", ())
    assert empty.status == "candidate" and empty.evidence_status == "insufficient_evidence"

    evidence = FailureEvidence(
        category="conflict_or_missing_information",
        configuration="B3",
        run_id="run-1",
        trace_id="trace-1",
        incident_id="incident-1",
        code="MANDATORY_INFORMATION_UNRESOLVED",
        role_id="planning",
    )
    observed = propose_candidate_signal("missing_information", (evidence,))
    assert observed.status == "candidate"
    assert observed.evidence_status == "observed_dev_failures"
    assert observed.evidence == (evidence,)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("category", "invented", "taxonomy category"),
        ("configuration", "B4", "benchmark configuration"),
        ("role_id", "invented", "known B3 role"),
        ("dataset_split", "TEST", "restricted to DEV"),
    ],
)
def test_candidate_signal_scaffold_rejects_untyped_taxonomy_values(
    field: str,
    value: str,
    message: str,
) -> None:
    values = {
        "category": "planning",
        "configuration": "B3",
        "run_id": "run-1",
        "trace_id": "trace-1",
        "incident_id": "incident-1",
        "code": "FAILED",
        "role_id": "planning",
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        FailureEvidence(**values)  # type: ignore[arg-type]  # deliberate invalid contract input

    with pytest.raises(ValueError, match="known candidate signal"):
        propose_candidate_signal("invented", ())  # type: ignore[arg-type]  # rejected signal


@pytest.mark.parametrize("observed", [False, True])
async def test_unacknowledged_verifier_publication_retains_reservation_without_clearing(
    monkeypatch, tmp_path, observed,
):
    from incident_platform.experiments.benchmark_roles import BenchmarkRoleProducer
    from incident_platform.experiments.paired_execution import UncertainExecutionError
    from incident_platform.persistence.errors import PersistenceError

    plan, environment, adapter, _store, _observations, _storage, _assessor = installed(monkeypatch)
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="scripted-common-owner")
    original_publish = BenchmarkRoleProducer._publish_owned_history
    original_checkpoint = owner._publish
    clearing = []

    async def lose_acknowledgement(self, history):
        await original_publish(self, history)
        if (history.reservation.request.context.role == "verification"
            and (history.result is not None) == observed):
            raise PersistenceError("COMMIT_OUTCOME_UNKNOWN", "original publication unresolved")

    async def checkpoint(pending):
        if pending is None:
            clearing.append(pending)
        await original_checkpoint(pending)

    monkeypatch.setattr(BenchmarkRoleProducer, "_publish_owned_history", lose_acknowledgement)
    monkeypatch.setattr(owner, "_publish", checkpoint)
    with pytest.raises(PersistenceError, match="unknown publication") as caught:
        await owner.execute()
    assert not getattr(caught.value, "__notes__", [])
    assert clearing == [None]  # Initialization only, never clear the failed reservation.
    retained = await owner.inspect()
    assert retained is not None and not retained.verified.attempts
    pending = retained.verified.manifest.in_flight
    assert pending is not None and pending.execution is not None
    assert (pending.execution.call_prefix[-1].result is not None) == observed
    assert pending.execution.acceptance is None
    assert len(adapter.received) == (6 if observed else 5)
    with pytest.raises(UncertainExecutionError):
        await owner.execute()
    assert len(adapter.received) == (6 if observed else 5)
