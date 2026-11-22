"""Full B2 runner composition using explicit memory probes, not DB acceptance."""

import pytest
from common_state_probe import installed_state_probe

from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
from incident_platform.experiments.common_execution import execute_common_batch
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.persistence import CommitOutcomeUnknown


@pytest.mark.parametrize("canonical_store_reads", [False, True])
async def test_state_tool_owned_receipts_archive_and_restart_are_read_only(tmp_path, canonical_store_reads):
    config, env, adapter, store, observations, _assessor = installed_state_probe()
    if canonical_store_reads:
        # Match actual PostgreSQL reads without claiming this memory probe is a DB.
        from incident_platform.state.canonical import canonical_incident_state_bytes
        from incident_platform.state.loader import load_incident_state_json

        original_at, original_current = store.state_at, store.current_state

        async def state_at(binding):
            state = await original_at(binding)
            return load_incident_state_json(canonical_incident_state_bytes(state))

        async def current_state(run_id, incident_id):
            state = await original_current(run_id, incident_id)
            return None if state is None else load_incident_state_json(canonical_incident_state_bytes(state))

        store.state_at, store.current_state = state_at, current_state
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))
    checkpoint = CommonCheckpointStore(tmp_path / "authority", env)
    result = await execute_common_batch(plan, env, checkpoint_store=checkpoint, bundle_directory=tmp_path / "bundles")
    attempt = result.verified.attempts[0]
    assert attempt.record.execution_status == "completed"
    assert len(attempt.observation_receipt_ids) == len(observations.records) == 2
    original, refresh = tuple(observations.records.values())
    assert refresh.basis.state_version == original.basis.state_version + 1
    assert original.reference != refresh.reference
    assert (await store.state_at(refresh.basis)).routing_metadata.retrieval_count == 1
    assert len(attempt.execution.tool_updates) == 1
    assert attempt.execution.tool_updates[0].before == original.basis
    assert attempt.execution.tool_updates[0].after == refresh.basis
    assert all(phase.status == "succeeded" for phase in attempt.execution.tool_updates[0].phases)
    assert len(store.audit) == 1
    commands = store.commands
    restarted = await execute_common_batch(plan, env,
        checkpoint_store=CommonCheckpointStore(tmp_path / "authority", env), bundle_directory=tmp_path / "bundles")
    assert restarted.manifest_sha256 == result.manifest_sha256
    assert store.commands == commands and len(adapter.received) == 2


async def test_refresh_failure_preserves_original_count_commit_without_acceptance():
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, _assessor = installed_state_probe()
    factory = env.state_application

    async def fail_refresh(context, session, trace):
        app = await factory(context, session, trace)
        sources = app._sources

        async def selected(state, contexts):
            if state.routing_metadata.retrieval_count:
                raise ValueError("synthetic current refresh unavailable")
            return await sources(state, contexts)

        app._sources = selected
        return app

    from dataclasses import replace
    log = InMemoryCommonAttemptLog()
    with pytest.raises(ValueError, match="synthetic current refresh unavailable"):
        await run_common_attempt(config, replace(env, state_application=fail_refresh), log)
    attempt, = log.attempts
    assert attempt.record.execution_status == "failed"
    assert attempt.execution.acceptance is None and len(adapter.received) == 1
    assert len(store.audit) == len(observations.records) == 1
    update, = attempt.execution.tool_updates
    assert update.status == "failed" and update.after is not None and update.refresh is None
    assert [p.status for p in update.phases] == ["succeeded", "error"]
    assert (await store.state_at(update.after)).routing_metadata.retrieval_count == 1
    assert (await store.resolve_owned_tool_commit(update.command_receipt_id)).production.receipt_id == update.original_receipt_id


async def test_refresh_commit_ack_loss_retains_two_real_productions_and_unresolved_selector():
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, _assessor = installed_state_probe()
    original = observations.observe_sop

    async def uncertain(identity, evaluation_id, selection):
        result = await original(identity, evaluation_id, selection)
        if len(observations.records) == 2:
            from incident_platform.persistence import CommitOutcomeUnknown
            raise CommitOutcomeUnknown()
        return result

    observations.observe_sop = uncertain
    log = InMemoryCommonAttemptLog()
    with pytest.raises(CommitOutcomeUnknown):
        await run_common_attempt(config, env, log)
    attempt, = log.attempts
    assert attempt.record.execution_status == "failed"
    assert attempt.record.state_commit_status == "unresolved"
    assert attempt.execution.acceptance is None and len(adapter.received) == 1
    assert len(store.audit) == 1 and len(observations.records) == 2
    update, = attempt.execution.tool_updates
    assert update.after is not None and update.refresh is None
    assert update.refresh_receipt_id == attempt.pending_observation_receipt
    assert update.refresh_receipt_id in observations.records
    assert observations.records[update.refresh_receipt_id].basis == update.after
    assert (await store.state_at(update.after)).routing_metadata.retrieval_count == 1


async def test_unknown_command_outcome_never_uses_cached_basis_or_redispatches():
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )
    from incident_platform.experiments.tool_state import DurableToolStateSession
    from incident_platform.state.binding import bind_incident_state

    config, env, adapter, store, observations, _assessor = installed_state_probe()
    store.loss = "unknown"
    log = InMemoryCommonAttemptLog()
    with pytest.raises(CommitOutcomeUnknown):
        await run_common_attempt(config, env, log)
    attempt, = log.attempts
    assert attempt.record.execution_status == "failed" and attempt.record.state_commit_status == "unresolved"
    assert attempt.pending_state_receipt is not None and attempt.record.final_basis is None
    assert attempt.execution.acceptance is None and len(adapter.received) == 1
    assert len(store.audit) == len(observations.records) == 1
    update, = attempt.execution.tool_updates
    assert update.after is None and update.status == "failed"
    assert update.phases[0].status == "error"
    actual = await store.current_state(attempt.record.run_id, attempt.record.incident_id)
    assert actual.routing_metadata.retrieval_count == 1
    recovery = await DurableToolStateSession.recover(store, snapshot_id=attempt.initial_snapshot_id,
        target=bind_incident_state(actual), receipt_ids=tuple(store.receipts))
    assert recovery.current_state == actual
    assert len(adapter.received) == 1 and len(store.audit) == 1


async def test_invoked_source_error_terminates_without_counter_or_final_assessment():
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, assessor = installed_state_probe()

    async def unavailable(*args):
        raise ValueError("synthetic source failure before production")

    observations.observe_sop = unavailable
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    assert attempt.record.execution_status == "failed"
    assert attempt.record.state_commit_status == "unresolved"
    assert len(adapter.received) == 1 and assessor.calls == 0
    assert not observations.records and not store.audit
    assert attempt.record.usage.retrieval_calls.value == 1
    assert attempt.execution.tools[0].handler_invoked
    assert attempt.execution.tools[0].status == "error"
    assert not attempt.execution.tool_updates
    state = await store.current_state(attempt.record.run_id, attempt.record.incident_id)
    assert state.routing_metadata.retrieval_count == 0


async def test_unknown_command_checkpoint_keeps_original_reservation_and_failure_bytes(tmp_path):
    from incident_platform.experiments.paired_execution import UncertainExecutionError

    config, env, adapter, store, observations, _ = installed_state_probe()
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))
    authority = CommonCheckpointStore(tmp_path / "authority", env)
    store.loss = "unknown"
    with pytest.raises(CommitOutcomeUnknown):
        await execute_common_batch(plan, env, checkpoint_store=authority, bundle_directory=tmp_path / "bundles")
    pending = await authority.latest(plan)
    assert pending.sequence == 1 and pending.verified.manifest.in_flight is not None
    assert len(store.audit) == len(observations.records) == len(adapter.received) == 1
    quarantined = tuple((tmp_path / "bundles").glob("*.unaccepted*"))
    assert len(quarantined) == 1
    assert tuple(quarantined[0].rglob("execution.json"))
    with pytest.raises(UncertainExecutionError):
        await execute_common_batch(plan, env, checkpoint_store=authority, bundle_directory=tmp_path / "bundles")
    assert len(store.audit) == len(observations.records) == len(adapter.received) == 1


async def test_noninvoked_source_rejection_never_counts_as_retrieval():
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )
    from incident_platform.inference.model import ToolRequest

    config, env, adapter, store, observations, assessor = installed_state_probe()
    original = adapter.generate

    async def unavailable_resource(request):
        response = await original(request)
        if len(adapter.received) == 1:
            return response.model_copy(update={"tool_requests": (ToolRequest(name="source.sop.evaluate",
                version="1.0.0", arguments_json='{"resource_id":"not-installed"}'),)})
        return response

    adapter.generate = unavailable_resource
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    assert attempt.record.execution_status == "completed"
    assert attempt.record.terminal_outcome == "human_handoff"
    assert len(adapter.received) == 2 and assessor.calls == 1
    assert not observations.records and not store.audit
    assert attempt.record.usage.retrieval_calls.value == 0
    assert not attempt.execution.tools[0].handler_invoked
    assert attempt.execution.tools[0].status == "rejected"
    assert not attempt.execution.tool_updates
    assert (await store.state_at(attempt.record.final_basis.state)).routing_metadata.retrieval_count == 0


async def test_state_source_target_drift_fails_before_dispatch_under_same_nominal_resource():
    from dataclasses import replace

    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )
    from incident_platform.sop.evaluation_sources import EvaluationInput

    config, env, adapter, _store, _observations, _ = installed_state_probe()
    original_factory = env.state_application

    async def drifted(context, session, trace):
        app = await original_factory(context, session, trace)
        select = app._sources

        async def sources(state, contexts):
            installed = await select(state, contexts)
            document = installed.evaluations["sop-main"].model_dump(mode="json")
            document["targets"][0]["step_ref"]["step_id"] = "different-target"
            return replace(installed, evaluations={"sop-main": EvaluationInput.model_validate(document)})

        app._sources = sources
        return app

    log = InMemoryCommonAttemptLog()
    with pytest.raises(ValueError, match="selector values"):
        await run_common_attempt(config, replace(env, state_application=drifted), log)
    assert not adapter.received
    assert log.attempts[0].record.execution_status == "failed"
    assert not log.attempts[0].execution.tools


async def test_terminal_trace_callback_drift_cannot_publish_completed_outcome():
    from dataclasses import replace

    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )
    from incident_platform.tracing.model import TerminalResult

    config, env, adapter, store, observations, _ = installed_state_probe()
    original_factory = env.state_application

    async def installed(context, session, trace):
        app = await original_factory(context, session, trace)
        finish = trace.finish
        select = app._sources
        terminal_seen = False

        async def sources(state, contexts):
            if terminal_seen:
                raise ValueError("source revoked during terminal trace callback")
            return await select(state, contexts)

        def captured(handle, **kwargs):
            nonlocal terminal_seen
            result = finish(handle, **kwargs)
            if isinstance(kwargs["result"], TerminalResult):
                terminal_seen = True
            return result

        trace.finish = captured
        app._sources = sources
        return app

    log = InMemoryCommonAttemptLog()
    with pytest.raises(ValueError, match="source revoked during terminal trace callback"):
        await run_common_attempt(config, replace(env, state_application=installed), log)
    attempt, = log.attempts
    assert attempt.record.execution_status == "failed" and attempt.record.terminal_outcome is None
    assert len(adapter.received) == 2 and len(store.audit) == 1 and len(observations.records) == 2


@pytest.mark.parametrize("fault", ["old_refresh_basis", "changed_refresh_target", "initial_selector_basis"])
async def test_source_selector_freshness_is_checked_before_dispatch_or_after_commit(fault):
    from dataclasses import replace

    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, assessor = installed_state_probe()
    original_factory = env.state_application
    async def altered(*args):
        app = await original_factory(*args)
        source = app._sources
        async def altered_selection(state, contexts):
            selected = await source(state, contexts)
            committed = bool(state.routing_metadata.retrieval_count)
            if (fault == "initial_selector_basis" and not committed) or (fault != "initial_selector_basis" and committed):
                values = {}
                for key, value in selected.evaluations.items():
                    if fault == "changed_refresh_target":
                        target = value.targets[0].model_copy(update={"step_ref": value.targets[0].step_ref.model_copy(update={"step_id": "different-step"})})
                        values[key] = value.model_copy(update={"targets": (target,)})
                    else:
                        values[key] = value.model_copy(update={"state": value.state.model_copy(update={"state_version": 999})})
                return replace(selected, evaluations=values)
            return selected
        app._sources = altered_selection
        return app
    log = InMemoryCommonAttemptLog()
    with pytest.raises(ValueError, match="selector"):
        await run_common_attempt(config, replace(env, state_application=altered), log)
    attempt, = log.attempts
    assert attempt.record.execution_status == "failed" and attempt.execution.acceptance is None
    initial = fault == "initial_selector_basis"
    assert len(adapter.received) == len(store.audit) == len(observations.records) == (0 if initial else 1)
    assert assessor.calls == 0
    if not initial:
        update, = attempt.execution.tool_updates
        assert update.after is not None and update.refresh is None
        assert [phase.status for phase in update.phases] == ["succeeded", "error"]
        assert (await store.state_at(update.after)).routing_metadata.retrieval_count == 1


async def test_compound_timing_failure_cannot_replace_original_uncertain_commit():
    from dataclasses import replace

    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, _ = installed_state_probe()
    original_factory = env.state_application
    def fail_clock():
        raise RuntimeError("phase timing unavailable")
    async def altered(*args):
        app = await original_factory(*args)
        ticks = iter((0.0,))
        def monotonic():
            return next(ticks) if not store.audit else fail_clock()
        app._monotonic = monotonic
        return app
    store.loss = "unknown"
    log = InMemoryCommonAttemptLog()
    with pytest.raises(CommitOutcomeUnknown) as caught:
        await run_common_attempt(config, replace(env, state_application=altered), log)
    assert any("phase timing" in note for note in caught.value.__notes__)
    assert any("failure observation" in note for note in caught.value.__notes__)
    attempt, = log.attempts
    assert attempt.pending_state_receipt is not None and attempt.record.state_commit_status == "unresolved"
    assert len(store.audit) == len(observations.records) == len(adapter.received) == 1
    assert attempt.execution.acceptance is None


async def test_refresh_head_drift_retains_real_new_production_without_false_freshness():
    from dataclasses import replace

    from state_fixtures import delta

    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )
    from incident_platform.persistence import PersistenceError
    from incident_platform.state.binding import bind_incident_state

    config, env, adapter, store, observations, _ = installed_state_probe()
    original_factory = env.state_application
    async def altered(*args):
        app = await original_factory(*args)
        select = app._owner.select
        async def drifting(ids, basis):
            result = await select(ids, basis)
            if len(observations.records) == 2:
                current = await store.current_state(basis.run_id, basis.incident_id)
                command = delta(current.state_version, [{"op": "increment_routing_counter", "counter": "retrieval"}])
                command = command.model_copy(update={"run_id": current.run_id, "incident_id": current.incident_id})
                await store.commit_delta(bind_incident_state(current), command, receipt_id="external-head-change")
            return result
        app._owner.select = drifting
        return app
    log = InMemoryCommonAttemptLog()
    with pytest.raises(PersistenceError) as caught:
        await run_common_attempt(config, replace(env, state_application=altered), log)
    assert caught.value.code == "TOOL_STATE_STALE"
    attempt, = log.attempts
    update, = attempt.execution.tool_updates
    assert update.status == "failed" and update.refresh is not None
    assert update.refresh_receipt_id in observations.records
    assert update.refresh.artifact.input.state == update.after
    current = await store.current_state(attempt.record.run_id, attempt.record.incident_id)
    assert current.state_version == update.after.state_version + 1
    assert len(store.audit) == 1 and len(observations.records) == 2 and len(adapter.received) == 1
    assert attempt.execution.acceptance is None


async def test_missing_information_tool_uses_real_owned_delta_then_current_refresh():
    from incident_platform.experiments.common_replay import verify_common_attempt
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, _ = installed_state_probe()
    generate = adapter.generate
    async def missing(request):
        response = await generate(request)
        if len(adapter.received) == 1:
            return response.model_copy(update={"tool_requests": tuple(
                tool.model_copy(update={"name": "source.sop.missing"}) for tool in response.tool_requests)})
        return response
    adapter.generate = missing
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    assert attempt.record.execution_status == "completed"
    update, = attempt.execution.tool_updates
    assert update.refresh.operation == "sop_missing"
    assert (await store.resolve_owned_tool_commit(update.command_receipt_id)).operation == "sop_missing"
    state = await store.state_at(update.after)
    assert state.mandatory_missing_information and state.routing_metadata.retrieval_count == 1
    assert len(store.audit) == 1 and len(observations.records) == 2 and len(adapter.received) == 2
    assert await verify_common_attempt(config, attempt, env) == 1
    assert len(adapter.received) == 2


async def test_successful_commit_with_failed_phase_clock_retains_audit_but_never_accepts():
    from dataclasses import replace

    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, assessor = installed_state_probe()
    factory = env.state_application
    async def changed(*args):
        app = await factory(*args)
        def monotonic():
            if store.audit:
                raise RuntimeError("post-commit phase timing unavailable")
            return 0.0
        app._monotonic = monotonic
        return app
    log = InMemoryCommonAttemptLog()
    with pytest.raises(RuntimeError, match="post-commit phase timing unavailable") as caught:
        await run_common_attempt(config, replace(env, state_application=changed), log)
    attempt, = log.attempts
    assert attempt.record.execution_status == "failed" and attempt.execution.acceptance is None
    assert len(store.audit) == len(observations.records) == len(adapter.received) == 1
    assert assessor.calls == 0
    assert any("failure observation" in note for note in caught.value.__notes__)
    state = await store.current_state(attempt.record.run_id, attempt.record.incident_id)
    assert state.routing_metadata.retrieval_count == 1


async def test_durable_preflight_and_uncertain_retry_reject_before_another_dispatch():
    from dataclasses import replace

    from incident_platform.experiments.batch import BatchPreflightError
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, env, adapter, store, observations, _ = installed_state_probe()
    log = InMemoryCommonAttemptLog()
    with pytest.raises(BatchPreflightError, match="installed durable store"):
        await run_common_attempt(config, replace(env, store=None), log)
    assert not adapter.received and not log.attempts
    store.loss = "unknown"
    with pytest.raises(CommitOutcomeUnknown):
        await run_common_attempt(config, env, log)
    first, = log.attempts
    with pytest.raises(BatchPreflightError, match="independent reconciliation"):
        await run_common_attempt(config, env, log, retry_of_run_id=first.record.run_id)
    assert len(adapter.received) == len(store.audit) == len(observations.records) == 1
    assert log.attempts == (first,)
