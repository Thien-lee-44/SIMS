"""Actual owned single-agent acceptance→terminal CAS with explicit transaction doubles."""

import pytest
import pytest_asyncio
from neutral_terminal_probe import installed

from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.common_terminal import CommonTerminalStore
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.persistence.errors import PersistenceError
from incident_platform.state.terminal import TerminalState


async def test_actual_b2_terminal_commit_recovery_has_no_second_verifier(monkeypatch, tmp_path):
    config, environment, adapter, _store, sources, storage, assessor = installed(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    completed = await producer.execute()
    attempt, = completed.verified.attempts
    assert attempt.record.execution_status == "completed", attempt.record.failure_details
    action, = attempt.terminal_actions
    assert action.status == "completed" and action.outcome.disposition == "committed"
    assert isinstance(action.outcome.state, TerminalState)
    assert action.outcome.state.active_basis == attempt.execution.acceptance.context.basis.state
    assert action.outcome.state.state_version == action.acceptance_basis.state_version + 1
    assert attempt.record.acceptance_basis.state == action.acceptance_basis
    assert attempt.record.usage.llm_calls.value == 3 and len(adapter.received) == 3
    assert attempt.execution.acceptance.context.counts.agent_call_count == 2
    assert assessor.calls == 0 and len(storage.rows["terminal_outbox"]) == 1
    from dataclasses import replace

    from incident_platform.experiments.benchmark_archive import write_benchmark
    from incident_platform.experiments.benchmark_artifacts import check_attempt_join
    from incident_platform.experiments.benchmark_observations import check_benchmark_observations
    changed_run = attempt.record.model_copy(update={"terminal_outcome": "final_recommendation"})
    with pytest.raises(ValueError, match="completed run outcome"):
        check_attempt_join(replace(attempt, record=changed_run), config)
    with pytest.raises(ValueError, match="completed run outcome"):
        check_benchmark_observations(config, replace(attempt, record=changed_run))
    original_acceptance = attempt.execution.acceptance
    assert original_acceptance.result.output is None
    promoted = attempt.execution.model_copy(update={"acceptance": original_acceptance.model_copy(update={
        "result": original_acceptance.result.model_copy(update={"output": attempt.execution.candidate})})})
    changed_run = attempt.record.model_copy(update={"artifact_refs": attempt.record.artifact_refs.model_copy(update={
        "validated_output": f"runs/{attempt.record.run_id}/output.json"})})
    with pytest.raises(ValueError):
        await write_benchmark(tmp_path / "state-content-promotion", plan=plan,
            attempts=(replace(attempt, record=changed_run, execution=promoted),), source=lambda _: attempt.planned_scenario,
            export_id="rejected-state-content", created_at="2026-01-01T00:00:00.000000Z")
    from incident_platform.experiments.terminal_action import (
        TerminalActionRecord,
        observe_terminal_stage,
    )
    changed_basis = action.acceptance_basis.model_copy(update={"state_version": action.acceptance_basis.state_version + 1})
    for edits in ({"acceptance_basis": changed_basis}, {"request": None},
                  {"outcome": action.outcome.model_copy(update={"command_id": "another-command"})}):
        with pytest.raises(ValueError):
            TerminalActionRecord.model_validate(action.model_copy(update=edits))

    async def forbidden(*args):
        raise AssertionError("completed terminal action must not dispatch or publish again")

    with pytest.raises(ValueError, match="one fresh terminal stage"):
        await observe_terminal_stage(action, invoke=forbidden, retain=forbidden,
            clock=forbidden, monotonic=forbidden)
    bridge = CommonTerminalStore(producer._checkpoints, plan, sources, owner_id="synthetic-common-owner",
        clock=lambda: "2026-01-01T00:00:00.000000Z")
    recovered = await bridge.outcome(action.selector)
    assert recovered.outcome == action.outcome
    assert (await bridge.submit(action.selector)).outcome == action.outcome
    assert len(adapter.received) == 3 and len(storage.rows["terminal_outbox"]) == 1
    assert (await producer.execute()).manifest_sha256 == completed.manifest_sha256

    # Selector values are lookup keys, not an authority substitute.
    for changed in ({"owner_id": "other-owner"}, {"run_id": "other-run"},
                    {"checkpoint_hash": action.selector.checkpoint_hash.model_copy(update={"value": "f" * 64})}):
        with pytest.raises(PersistenceError):
            await bridge.submit(action.selector.model_copy(update=changed))
    second = CommonTerminalStore(producer._checkpoints, plan, sources, owner_id="synthetic-common-owner",
        clock=lambda: "2026-01-01T00:00:00.000000Z")
    async with bridge._selected(action.selector):
        with pytest.raises(CheckpointConflictError):
            await second.submit(action.selector)
    assert len(adapter.received) == 3 and len(storage.rows["terminal_outbox"]) == 1
    from types import SimpleNamespace

    from incident_platform.experiments.common_terminal import _LockedCompletion
    bound = _LockedCompletion(recovered.request, {}, sources, lambda: None)
    for connection in (SimpleNamespace(engine=object(), in_transaction=lambda: True),
                       SimpleNamespace(engine=sources.engine.sync_engine, in_transaction=lambda: False)):
        with pytest.raises(PersistenceError, match="transaction"):
            bound.verify_on(connection, recovered.request)
    with pytest.raises(PersistenceError, match="ownership changed"):
        bound.verify_on(SimpleNamespace(engine=sources.engine.sync_engine, in_transaction=lambda: True),
                        recovered.request.model_copy(update={"command_id": "other-command"}))
    original_engine = sources.engine
    try:
        sources.engine = SimpleNamespace(sync_engine=object())
        with pytest.raises(PersistenceError, match="resources changed"):
            await bridge.outcome(action.selector)
    finally:
        sources.engine = original_engine


async def test_lost_terminal_commit_acknowledgement_recovers_original_receipt_without_verifier(monkeypatch, tmp_path):
    from incident_platform.experiments.paired_execution import UncertainExecutionError
    from incident_platform.persistence import CommitOutcomeUnknown, terminal_commands

    config, environment, adapter, _store, sources, storage, _assessor = installed(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    original = terminal_commands.TerminalCommandStore._finish

    async def lose_ack(commands, request):
        storage.lost = True
        return await original(commands, request)

    monkeypatch.setattr(terminal_commands.TerminalCommandStore, "_finish", lose_ack)
    with pytest.raises((CommitOutcomeUnknown, UncertainExecutionError)):
        await producer.execute()
    head = await producer.inspect()
    assert head is not None and head.verified.manifest.in_flight is not None
    action = head.verified.manifest.in_flight.terminal_actions[-1]
    assert action.outcome is None and action.status != "completed"
    assert len(storage.rows["terminal_outbox"]) == 1 and len(adapter.received) == 3
    bridge = CommonTerminalStore(producer._checkpoints, plan, sources, owner_id="synthetic-common-owner",
        clock=lambda: "2026-01-01T00:00:00.000000Z")
    recovered = await bridge.outcome(action.selector)
    assert recovered is not None and recovered.outcome.disposition == "committed"
    assert recovered.outcome.state.active_basis == action.acceptance_basis
    with pytest.raises(UncertainExecutionError):
        await producer.execute()
    assert len(storage.rows["terminal_outbox"]) == 1 and len(adapter.received) == 3


async def test_current_sop_owner_change_after_original_verifier_prevents_terminal_commit(monkeypatch, tmp_path):
    import json

    from incident_platform.contracts.errors import ArtifactRejectedError

    config, environment, adapter, _store, _sources, storage, _assessor = installed(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    original = CommonTerminalStore._request

    async def change_current_source(bridge, connection, pending):
        request = await original(bridge, connection, pending)
        selected = await storage.app.source_factory(await _store.state_at(request.before), ())
        key = next(iter(selected.reader.sops))
        document = json.loads(selected.reader.sops[key])
        document["title"] = "Changed independently owned source after original verification"
        selected.reader.sops[key] = json.dumps(document).encode()
        return request

    monkeypatch.setattr(CommonTerminalStore, "_request", change_current_source)
    with pytest.raises(ArtifactRejectedError):
        await producer.execute()
    assert len(adapter.received) == 3
    assert not storage.rows.get("terminal_outbox") and not storage.terminal
    # No fresh verifier or fallback may compensate for the changed owner.
    retained = await producer.inspect()
    assert retained is not None
    terminal = (retained.verified.attempts[-1].terminal_actions if retained.verified.attempts else retained.verified.manifest.in_flight.terminal_actions)
    assert terminal[-1].status != "completed" and terminal[-1].outcome is None


@pytest.mark.parametrize("fault", ["unknown", "cancel", "cleanup"])
async def test_b2_source_command_uncertainty_keeps_observed_tool_and_historical_state(monkeypatch, tmp_path, fault):
    import asyncio

    from incident_platform.experiments.paired_execution import UncertainExecutionError
    from incident_platform.persistence import CommitOutcomeUnknown

    config, environment, adapter, store, _sources, storage, _assessor = installed(monkeypatch)
    if fault in {"unknown", "cancel"}:
        store.loss = fault
    else:
        original = store.commit_owned_source_tool_delta
        async def lost_cleanup(*args, **kwargs):
            await original(*args, **kwargs)
            raise PersistenceError("STORAGE_CLEANUP_FAILED", "command cleanup outcome requires reconciliation")
        store.commit_owned_source_tool_delta = lost_cleanup
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    with pytest.raises(asyncio.CancelledError if fault == "cancel" else PersistenceError):
        await producer.execute()
    retained = await producer.inspect()
    assert retained is not None and not retained.verified.attempts
    pending = retained.verified.manifest.in_flight
    assert pending is not None and pending.recovery.pending_state_receipt is not None
    assert len(pending.execution.calls) == 1 and len(pending.execution.tools) == 1
    assert pending.execution.tools[0].handler_invoked
    assert pending.execution.acceptance is None and not pending.terminal_actions
    assert pending.active_history is not None
    assert pending.active_history.target.state_version < (await store.current_state(pending.execution.run_id, pending.execution.incident_id)).state_version
    assert pending.recovery.pending_state_receipt not in pending.recovery.state_receipt_ids
    assert not storage.rows.get("terminal_outbox")
    with pytest.raises(CommitOutcomeUnknown):
        _ = storage.app._session.current_state
    with pytest.raises(UncertainExecutionError):
        await producer.execute()
    assert len(adapter.received) == 1


async def test_owned_checkpoint_preserves_terminal_history_and_observed_semantic_prefix(monkeypatch, tmp_path):
    from incident_platform.experiments.benchmark_checkpoint import pending_progress
    from incident_platform.experiments.benchmark_plan import PendingBenchmarkAttempt
    from incident_platform.experiments.paired_execution import _unknown_usage
    from incident_platform.experiments.paired_plan import ReservedAttempt
    from incident_platform.inference.model import Measurement

    config, environment, _adapter, _store, _sources, _storage, _assessor = installed(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    completed = await owner.execute()
    attempt, = completed.verified.attempts
    pending = PendingBenchmarkAttempt(
        reservation=ReservedAttempt(run_id=attempt.record.run_id, trace_id=attempt.record.trace_id,
            config_id=config.config_id, retry_of_run_id=None, usage=_unknown_usage()),
        execution=attempt.execution, action_trace=attempt.action_trace, ingestion_trace=attempt.ingestion_trace,
        recovery=attempt.recovery, inputs={key: value.decode() for key, value in attempt.inputs.items()},
        terminal_actions=attempt.terminal_actions, active_history=attempt.active_history)
    pending_progress(pending, pending)
    # Exact pending companion readers reject foreign scopes before ownership can
    # ever be considered, independently of append-only checkpoint progression.
    for changed in (
        pending.model_copy(update={"reservation": pending.reservation.model_copy(update={"run_id": "foreign"})}),
        pending.model_copy(update={"execution": None, "reservation": pending.reservation.model_copy(update={"trace_id": "foreign"})}),
        pending.model_copy(update={"execution": None, "action_trace": None, "ingestion_trace": pending.action_trace}),
        pending.model_copy(update={"execution": None, "action_trace": None, "ingestion_trace": None,
            "reservation": pending.reservation.model_copy(update={"run_id": "foreign"})}),
        pending.model_copy(update={"recovery": None}),
        pending.model_copy(update={"recovery": pending.recovery.model_copy(update={"initial_snapshot_id": "foreign"})}),
    ):
        with pytest.raises(ValueError):
            PendingBenchmarkAttempt.model_validate(changed)
    changes = [
        {"action_trace": None},
        {"ingestion_trace": pending.ingestion_trace.model_copy(update={"trace_id": "different"})},
        {"action_trace": pending.action_trace.model_copy(update={"events": pending.action_trace.events[1:]})},
        {"active_history": None},
        {"active_history": pending.active_history.model_copy(update={"snapshot_json": "{}"})},
        {"active_history": pending.active_history.model_copy(update={"deltas": pending.active_history.deltas[:-1]})},
        {"terminal_actions": ()},
        {"terminal_actions": (*pending.terminal_actions, *pending.terminal_actions, *pending.terminal_actions)},
        {"terminal_actions": (pending.terminal_actions[0].model_copy(update={"duration_ms": Measurement.reported(999)}),)},
    ]
    for field in ("payload_scopes", "tools", "tool_updates"):
        assert getattr(pending.execution, field)
        changes.append({"execution": pending.execution.model_copy(update={field: ()})})
    for field in ("planning_call_id", "payload_adaptation", "candidate", "verifier_call_id", "acceptance"):
        assert getattr(pending.execution, field) is not None
        changes.append({"execution": pending.execution.model_copy(update={field: None})})
    for change in changes:
        with pytest.raises(CheckpointConflictError):
            pending_progress(pending, pending.model_copy(update=change))
    action = pending.terminal_actions[0]
    started = action.model_copy(update={"status": "running", "outcome": None,
        "finished_at": None, "duration_ms": Measurement.unavailable("terminal-in-progress"), "timing_unavailable_reason": "terminal-in-progress"})
    before = pending.model_copy(update={"terminal_actions": (started,)})
    pending_progress(before, pending)
    for changed in (
        (started.model_copy(update={"action_id": "different"}),),
        (started.model_copy(update={"request": None}),),
        (started, started),
    ):
        with pytest.raises(CheckpointConflictError):
            pending_progress(before, pending.model_copy(update={"terminal_actions": changed}))
    with pytest.raises(CheckpointConflictError, match="committed original start"):
        pending_progress(pending.model_copy(update={"terminal_actions": ()}), pending)


@pytest.mark.parametrize("fault", ["cancel-unknown", "cleanup", "known"])
async def test_terminal_late_error_preserves_actual_outcome_uncertainty(monkeypatch, tmp_path, fault):
    import asyncio

    from incident_platform.experiments.paired_execution import UncertainExecutionError

    config, environment, adapter, _store, sources, storage, _assessor = installed(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-common-owner")
    original = CommonTerminalStore.submit
    error = asyncio.CancelledError() if fault == "cancel-unknown" else PersistenceError(
        "STORAGE_CLEANUP_FAILED" if fault == "cleanup" else "TERMINAL_REJECTED", "safe test failure")
    if fault == "cancel-unknown":
        error.add_note("COMMIT_OUTCOME_UNKNOWN")

    async def interrupted(bridge, selector):
        if fault != "known":
            await original(bridge, selector)
        raise error

    monkeypatch.setattr(CommonTerminalStore, "submit", interrupted)
    with pytest.raises(type(error)) as raised:
        await owner.execute()
    assert raised.value is error
    head = await owner.inspect()
    assert head is not None and len(adapter.received) == 3
    if fault == "known":
        assert len(head.verified.attempts) == 1 and head.verified.manifest.in_flight is None
        captured = head.verified.attempts[0]
    else:
        assert not head.verified.attempts and head.verified.manifest.in_flight is not None
        captured = head.verified.manifest.in_flight
    action, = captured.terminal_actions
    assert action.status == ("failed" if fault == "known" else "unresolved")
    assert action.outcome is None and captured.execution.acceptance is not None
    attempt, = owner._log.attempts
    assert attempt.record.state_commit_status == ("confirmed_durable" if fault == "known" else "unresolved")
    assert (attempt.record.final_basis is None) == (fault != "known")
    assert attempt.record.terminal_outcome is None
    if fault != "known":
        assert len(storage.rows["terminal_outbox"]) == 1
        bridge = CommonTerminalStore(owner._checkpoints, plan, sources, owner_id="synthetic-common-owner",
            clock=lambda: "2026-01-01T00:00:00.000000Z")
        actual = await bridge.outcome(action.selector)
        assert actual.outcome.disposition == "committed"
        assert actual.outcome.state.active_basis == action.acceptance_basis
    else:
        assert not storage.rows.get("terminal_outbox")
    if fault == "known":
        assert (await owner.execute()).manifest_sha256 == head.manifest_sha256
    else:
        with pytest.raises(UncertainExecutionError):
            await owner.execute()
    assert len(adapter.received) == 3


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def committed_b2_archive(tmp_path_factory):
    directory = tmp_path_factory.mktemp("committed-b2-archive")
    # Produce once through the actual scripted composition. The mutation tests
    # consume retained bytes only; none installs the archive as current authority.
    with pytest.MonkeyPatch.context() as monkeypatch:
        config, environment, adapter, _store, _sources, _storage, _assessor = installed(monkeypatch)
        plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
        producer = OwnedBenchmarkProducer(plan, environment, authority_directory=directory / "authority",
            bundle_directory=directory / "bundles", owner_id="synthetic-common-owner")
        completed = await producer.execute()
        assert len(adapter.received) == 3
    return plan, completed.verified


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "unresolved"])
async def test_offline_b2_terminal_selector_rejects_rehashed_other_run(committed_b2_archive, tmp_path, status):
    import json
    from hashlib import sha256

    from incident_platform.experiments.benchmark_archive import inspect_benchmark
    from incident_platform.experiments.terminal_action import TerminalActionRecord
    from incident_platform.persistence.five_role_terminal import NeutralRoleTerminalRequest

    plan, retained = committed_b2_archive
    attempt, = retained.attempts
    action, = attempt.terminal_actions
    assert attempt.record.execution_status == action.status == "completed"
    assert action.outcome.disposition == "committed"
    assert action.selector.run_id == action.run_id == attempt.record.run_id
    matching = TerminalActionRecord.model_validate(action.model_copy(update={"status": status}))
    assert matching.status == status and matching.outcome == action.outcome

    # Structural role selectors bind an execution identity, not the B2 run key.
    role_selector = NeutralRoleTerminalRequest(schema_id="role_terminal_request", schema_version="3.0.0",
        capability="owned-neutral-five-role-terminal-commit-r1", owner_id="synthetic-role-owner",
        execution_id="distinct-role-execution", completion_sequence=1,
        completion_hash=action.selector.checkpoint_hash)
    role_action = TerminalActionRecord.model_validate(action.model_copy(update={"selector": role_selector, "status": status}))
    assert role_action.selector.execution_id != role_action.run_id

    # Inspect an exact portable copy without installing checkpoint/source owners.
    directory = tmp_path / "inspection"
    for name, raw in retained.content.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    original = await inspect_benchmark(directory, source=lambda _: attempt.planned_scenario,
        expected_plan=plan)
    assert original.content == retained.content
    assert original.attempts[0].terminal_actions == attempt.terminal_actions

    path = attempt.record.terminal_actions[0]
    document = json.loads((directory / path).read_bytes())
    document["selector"]["run_id"] = "another-original-run"
    document["status"] = status
    raw = json.dumps(document).encode()
    (directory / path).write_bytes(raw)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    entry = next(item for item in manifest["artifact_index"] if item["path"] == path)
    entry["sha256"] = sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="terminal selector belongs to another run"):
        await inspect_benchmark(directory, source=lambda _: attempt.planned_scenario, expected_plan=plan)
