"""Actual scripted workflow composition with transaction-shaped storage, not real PG/model evidence."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from adaptive_workflow_test_setup import build_adaptive_workflow
from test_adaptive_router import facts
from test_adaptive_run_admission import installed
from test_policy_handoff import profile as policy_profile
from test_role_archive_import import neutral_reply

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.router import ROUTE_FACT_FALSE, ROUTE_FACT_TRUE, ROUTE_FACT_UNKNOWN
from incident_platform.persistence.adaptive import adaptive_run_store as adaptive_store
from incident_platform.persistence.adaptive import adaptive_workflow_store
from incident_platform.persistence.adaptive.adaptive_result_reader import read_adaptive_result
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    B4_RESULT_CANCELLED,
    B4_RESULT_FAILED,
    AdaptiveRunSettings,
)
from incident_platform.persistence.adaptive.adaptive_workflow_store import workflow_source_binding
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.roles import role_tool_store
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind


def profile(adaptive):
    from test_fixed_role_execution import full_profile as make_fixed_role_settings

    from incident_platform.persistence.associations import SopResolverIdentity
    value, _ = make_fixed_role_settings()
    # Enrich the existing SQL-shape source double with its actual test data resolver identity.
    adaptive.sources._resolver = SopResolverIdentity(value.sources.resolver_id, value.sources.source_rules)
    adaptive.sources._dt = None
    return AdaptiveRunSettings(schema_id=RoleRecordKind.WORKFLOW_SETTINGS, adaptive=adaptive.profile,
        sources=workflow_source_binding(adaptive), policy_handoff=policy_profile())


def transactions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adaptive_workflow_store, "write_transaction", adaptive_store.write_transaction)
    monkeypatch.setattr(adaptive_workflow_store, "read_transaction", adaptive_store.read_transaction)
    monkeypatch.setattr(adaptive_workflow_store, "_current", role_tool_store._current)


async def sourceful(monkeypatch, *, reply_factory=neutral_reply):
    from incident_platform.persistence.adaptive import (
        adaptive_run_acceptance as adaptive_acceptance,
    )
    from incident_platform.persistence.adaptive import adaptive_run_finish as adaptive_finish
    from incident_platform.persistence.decisions import (
        final_decision_commands,
        final_decision_sources,
    )
    from incident_platform.persistence.roles import role_episode_store
    phase = {"planned": False, "verified": False}
    def facts_from_state(state):
        return facts(state, retrieval_needed=ROUTE_FACT_TRUE if state.routing_metadata.retrieval_count == 0 else ROUTE_FACT_FALSE,
            plan_current=ROUTE_FACT_TRUE if phase["planned"] else ROUTE_FACT_FALSE,
            waiting_for_verification=ROUTE_FACT_TRUE if phase["planned"] and not phase["verified"] else ROUTE_FACT_FALSE)
    adaptive, storage, _value, adapter, _children = await installed(monkeypatch, facts_from_state=facts_from_state)
    for name in ("read_state_row", "state_from_row", "read_observation"):
        monkeypatch.setattr(final_decision_sources, name, getattr(role_tool_store, name))
    monkeypatch.setattr(final_decision_sources, "state_source_reader", role_episode_store.state_source_reader)
    original_transaction = adaptive_store.write_transaction
    @asynccontextmanager
    async def transaction_with_saved_run(engine):
        async with original_transaction(engine) as connection:
            connection.engine = engine
            connection.in_transaction = lambda: True
            yield connection
    for module in (adaptive_store, adaptive_acceptance, adaptive_finish, final_decision_commands):
        monkeypatch.setattr(module, "write_transaction", transaction_with_saved_run)
        if hasattr(module, "read_transaction"):
            monkeypatch.setattr(module, "read_transaction", transaction_with_saved_run)
    monkeypatch.setattr(final_decision_commands, "_current", role_tool_store._current)
    generate = adapter.generate
    async def scripted(request):
        adapter._replies.append(reply_factory(request))
        result = await generate(request)
        if request.context.role == ROLE_PLANNING:
            phase["planned"] = True
        if request.context.role == ROLE_VERIFICATION:
            phase["verified"] = True
        return result
    adapter.generate = scripted
    transactions(monkeypatch)
    workflow = build_adaptive_workflow(adaptive, profile(adaptive))
    run_status = await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "parent-trace")
    return workflow, run_status, storage, adapter


async def test_run_with_sources_saves_and_recovers_the_checked_result(monkeypatch):
    workflow, created, storage, adapter = await sourceful(monkeypatch)
    assert not adapter.received and not created.history.events
    result = await workflow.run("workflow")
    assert result.disposition == "finished_after_review"
    assert result.assessed.disposition == DECISION_COMMITTED and result.policy is None
    assert result.assessed.state.active_basis == result.run_status.history.basis
    assert result.assessed.state.state_version == result.run_status.history.basis.state_version + 1
    assert result.run_status.history.provider_calls == len(adapter.received) == 4
    assert result.run_status.history.handler_calls == 1
    assert len(storage.rows["decision_outbox"]) == 1
    reopened = build_adaptive_workflow(workflow.roles, workflow.runs.profile)
    from incident_platform.buildings.analysis.building_analysis import _adaptive_attempt

    async with adaptive_store.read_transaction(workflow.roles.sources.engine) as connection:
        saved = await read_adaptive_result(connection, result.run_status.execution, result.run_status.history)
    assert saved == result
    summary = _adaptive_attempt(saved)
    assert summary.status == "completed"
    assert summary.last_saved_state == result.assessed.state.state_version
    outcome = storage.rows["decision_outcomes"].pop()
    try:
        async with adaptive_store.read_transaction(workflow.roles.sources.engine) as connection:
            missing = await read_adaptive_result(connection, result.run_status.execution, result.run_status.history)
        assert _adaptive_attempt(missing).status == "workflow_stopped"
        assert _adaptive_attempt(missing).answer is None
    finally:
        storage.rows["decision_outcomes"].append(outcome)
    assert await reopened.recover("workflow") == result
    assert await reopened.run("workflow") == result
    assert len(adapter.received) == 4


async def test_default_unknown_explicit_policy_lane_has_no_candidate_or_model_call(monkeypatch):
    from test_policy_handoff import setup
    _command, _selector, run_service, adapter, db, storage, transaction = await setup(monkeypatch)
    transactions(monkeypatch)
    workflow = build_adaptive_workflow(run_service.adaptive, profile(run_service.adaptive))
    await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "parent-trace")
    result = await workflow.run("workflow")
    assert result.disposition == "policy_handoff" and result.assessed is None
    assert result.policy.state.observation.trigger == "unknown"
    assert result.policy.state.observation.accepted_content is None
    assert result.policy.state.active_basis == result.run_status.history.basis
    assert result.policy.state.state_version == result.run_status.history.basis.state_version + 1
    assert not adapter.received and len(db.rows["decision_outbox"]) == 1
    async with transaction(workflow.roles.sources.engine) as connection:
        assert await read_adaptive_result(connection, result.run_status.execution, result.run_status.history) == result
    assert await workflow.recover("workflow") == result
    assert await workflow.run("workflow") == result


async def test_existing_admission_only_allows_recovery(monkeypatch):
    workflow, run_status, _storage, adapter = await sourceful(monkeypatch)
    admitted = await workflow.roles.route(run_status.execution.adaptive_execution_id)
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.run("workflow")
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.recover("workflow")
    assert (await workflow.inspect("workflow")).history == admitted
    assert not adapter.received


async def test_two_initial_callers_cannot_adopt_each_others_admission(monkeypatch):
    workflow, _run_status, _storage, adapter = await sourceful(monkeypatch)
    original = workflow.roles.route
    second_entered, first_admitted = asyncio.Event(), asyncio.Event()
    count = 0
    async def race(*args, **kwargs):
        nonlocal count
        count += 1
        ordinal = count
        if ordinal == 1:
            await second_entered.wait()
        elif ordinal == 2:
            second_entered.set()
            await first_admitted.wait()
        result = await original(*args, **kwargs)
        if ordinal == 1:
            first_admitted.set()
        return result
    monkeypatch.setattr(workflow.roles, "route", race)
    first = asyncio.create_task(workflow.run("workflow"))
    second = asyncio.create_task(workflow.run("workflow"))
    with pytest.raises(PersistenceError, match="workflow progression changed"):
        await second
    result = await first
    assert result.disposition == "finished_after_review"
    assert len(adapter.received) == 4


@pytest.mark.parametrize("failure", ["error", "cancel"])
async def test_initial_binding_and_adaptive_header_are_one_atomic_creation(monkeypatch, failure):
    from sqlalchemy.sql.dml import Insert

    from incident_platform.persistence.adaptive.adaptive_workflow_records import adaptive_identity
    workflow, _created, storage, adapter = await sourceful(monkeypatch)
    original = adaptive_workflow_store.write_transaction
    @asynccontextmanager
    async def transaction(engine):
        async with original(engine) as connection:
            execute = connection.execute
            async def changed(statement):
                result = await execute(statement)
                if isinstance(statement, Insert) and statement.compile().params.get("execution_id") == "second":
                    if failure == "cancel":
                        raise asyncio.CancelledError()
                    raise ValueError("synthetic workflow publication failure")
                return result
            connection.execute = changed
            yield connection
    monkeypatch.setattr(adaptive_workflow_store, "write_transaction", transaction)
    with pytest.raises(asyncio.CancelledError if failure == "cancel" else ValueError):
        await workflow.create("second", storage.state.run_id, storage.state.incident_id, "parent-trace")
    ids = {row["execution_id"] for row in storage.rows["role_episode_executions"]}
    assert "second" not in ids and adaptive_identity(workflow.roles.service_id, "second") not in ids
    assert not adapter.received and not storage.receipts


async def test_lost_creation_ack_and_binding_conflicts_do_not_duplicate_or_attach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.persistence.adaptive.adaptive_workflow_records import adaptive_identity
    workflow, original, storage, adapter = await sourceful(monkeypatch)
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.create("second", storage.state.run_id, storage.state.incident_id, "parent-trace")
    saved = await workflow.create("second", storage.state.run_id, storage.state.incident_id, "parent-trace")
    assert saved.execution.execution_id == "second"
    assert len([row for row in storage.rows["role_episode_executions"] if row["execution_id"] == "second"]) == 1
    with pytest.raises(PersistenceError, match="scope differs"):
        await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "other-trace")
    old_id = adaptive_identity(workflow.roles.service_id, "third")
    await workflow.roles.start(old_id, storage.state.run_id, storage.state.incident_id, "parent-trace")
    with pytest.raises(PersistenceError, match="adopt an old"):
        await workflow.create("third", storage.state.run_id, storage.state.incident_id, "parent-trace")
    changed_profile = workflow.runs.profile.model_copy(update={"policy_handoff": workflow.runs.profile.policy_handoff.model_copy(update={"policy_version": "other"})})
    changed = build_adaptive_workflow(workflow.roles, changed_profile)
    with pytest.raises(PersistenceError, match="workflow/profile differs"):
        await changed.run("workflow")
    assert await workflow.inspect("workflow") == original and not adapter.received


@pytest.mark.parametrize("failure", ["provider", "cancel"])
async def test_failure_or_cancel_is_never_automatic_policy_handoff(monkeypatch, failure):
    from incident_platform.inference.fake import FakeReply
    workflow, _created, storage, adapter = await sourceful(monkeypatch)
    async def failed(request):
        adapter._replies.append(FakeReply(hang=True) if failure == "cancel" else FakeReply(error=RuntimeError("synthetic provider failure")))
        return await type(adapter).generate(adapter, request)
    adapter.generate = failed
    if failure == "cancel":
        task = asyncio.create_task(workflow.run("workflow"))
        await asyncio.wait_for(adapter.call_started(0).wait(), timeout=30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        result = await workflow.recover("workflow")
    else:
        result = await workflow.run("workflow")
    assert result.disposition == (B4_RESULT_CANCELLED if failure == "cancel" else B4_RESULT_FAILED)
    assert result.assessed is result.policy is None
    assert "decision_commands" not in storage.rows and len(adapter.received) == 1
    from incident_platform.buildings.analysis.building_analysis import _adaptive_attempt

    async with adaptive_store.read_transaction(workflow.roles.sources.engine) as connection:
        saved = await read_adaptive_result(connection, result.run_status.execution, result.run_status.history)
    assert _adaptive_attempt(saved) == _adaptive_attempt(result)
    assert _adaptive_attempt(saved).status == result.disposition
    assert (await workflow.run("workflow")).disposition == result.disposition
    assert len(adapter.received) == 1


@pytest.mark.parametrize("stage", ["preparation", "finishing"])
async def test_original_decision_commit_uncertainty_never_repeats_workflow_calls(monkeypatch, stage):
    workflow, _created, storage, adapter = await sourceful(monkeypatch)
    commands = workflow.assessed.commands
    original = commands._reserve_on if stage == "preparation" else commands._finish
    async def lose(*args, **kwargs):
        if stage == "finishing":
            storage.lost = True
            return await original(*args, **kwargs)
        result = await original(*args, **kwargs)
        storage.lost = True
        return result
    method = "_reserve_on" if stage == "preparation" else "_finish"
    monkeypatch.setattr(commands, method, lose)
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.run("workflow")
    monkeypatch.setattr(commands, method, original)
    assert len(adapter.received) == 4
    if stage == "preparation":
        with pytest.raises(CommitOutcomeUnknown):
            await workflow.recover("workflow")
    result = await workflow.run("workflow")
    assert result.disposition == "finished_after_review"
    assert await workflow.recover("workflow") == result
    assert len(adapter.received) == 4 and len(storage.rows["decision_outbox"]) == 1


@pytest.mark.parametrize("stop", ["unknown", "budget", "retrieval_limit", "replan_limit"])
async def test_sourceful_predecessor_then_explicit_policy_stop_keeps_actual_counts(monkeypatch, stop):
    from test_policy_handoff import setup

    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.decisions import policy_handoff_commands
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.json_bytes import incident_state_json_bytes

    _command, _selector, run_service, adapter, db, storage, transaction = await setup(monkeypatch)
    def facts_from_state(state):
        retrievals = state.routing_metadata.retrieval_count
        replans = state.routing_metadata.replan_count
        if stop == "retrieval_limit":
            # Exhaust retrieval, permit the independent replan, then request
            # another lookup so the saved count reaches the limit.
            return facts(state, retrieval_needed=ROUTE_FACT_FALSE if retrievals == 3 and replans == 0 else ROUTE_FACT_TRUE,
                replan_needed=ROUTE_FACT_TRUE if retrievals == 3 and replans == 0 else ROUTE_FACT_FALSE)
        if stop == "replan_limit":
            # After source production, exhaust replans, then permit a second
            # retrieval before requesting the exhausted replan counter again.
            return facts(state, retrieval_needed=ROUTE_FACT_TRUE if retrievals == 0 or (replans == 3 and retrievals == 1) else ROUTE_FACT_FALSE,
                replan_needed=ROUTE_FACT_TRUE if retrievals and (replans < 3 or retrievals == 2) else ROUTE_FACT_FALSE)
        initial = state.routing_metadata.retrieval_count == 0
        return facts(state, retrieval_needed=ROUTE_FACT_TRUE if initial else ROUTE_FACT_FALSE,
            handoff_required=ROUTE_FACT_UNKNOWN if not initial and stop == "unknown" else ROUTE_FACT_FALSE,
            plan_current=ROUTE_FACT_TRUE if initial else ROUTE_FACT_FALSE)
    run_service.adaptive.routing_rules.facts_from_state = facts_from_state
    generate = adapter.generate
    async def scripted(request):
        adapter._replies.append(neutral_reply(request))
        return await generate(request)
    adapter.generate = scripted
    @asynccontextmanager
    async def transaction_with_current_state(engine):
        # The two reusable SQL-shape test data represent different tables. Mirror
        # the actual saved transition result, never invent State/source work.
        if not db.rows.get("decision_commands"):
            state = storage.state
            raw = incident_state_json_bytes(state)
            db.rows["incident_heads"][0]["state_version"] = state.state_version
            if not any(row["state_version"] == state.state_version for row in db.rows["state_versions"]):
                db.rows["state_versions"].append({"run_id": state.run_id, "incident_id": state.incident_id,
                    "state_version": state.state_version, "producing_delta_id": None, "document": raw,
                    "storage_sha256": hash_bytes(raw), "state_hash": bind_incident_state(state).state_hash.value})
        async with transaction(engine) as connection:
            yield connection
    monkeypatch.setattr(policy_handoff_commands, "write_transaction", transaction_with_current_state)
    monkeypatch.setattr(policy_handoff_commands, "read_transaction", transaction_with_current_state)
    transactions(monkeypatch)
    workflow = build_adaptive_workflow(run_service.adaptive, profile(run_service.adaptive))
    await workflow.create("sourceful-policy", storage.state.run_id, storage.state.incident_id, "parent-trace")
    result = await workflow.run("sourceful-policy")
    expected_calls = {"unknown": 2, "budget": run_service.adaptive.profile.policy.max_agent_calls,
        "retrieval_limit": 7, "replan_limit": 7}[stop]
    assert result.disposition == "policy_handoff"
    assert result.policy.state.observation.provider_calls == len(adapter.received) == expected_calls
    assert result.policy.state.observation.handler_calls == {"retrieval_limit": 3, "replan_limit": 2}.get(stop, 1)
    assert result.policy.state.observation.trigger == ("agent_call_limit" if stop == "budget" else stop)
    assert result.policy.state.observation.accepted_content is None
    assert all(request.context.role != ROLE_VERIFICATION for request in adapter.received)
    assert result.policy.state.active_basis == result.run_status.history.basis
    if stop in {"retrieval_limit", "replan_limit"}:
        from incident_platform.persistence.adaptive.adaptive_run_records import RouteAdmitted
        routes = [event.observation for event in result.run_status.history.events
                  if isinstance(event.observation, RouteAdmitted)]
        expected = (["retrieval_needed"] * 3 + ["replan_needed", "retrieval_limit"]
                    if stop == "retrieval_limit" else
                    ["retrieval_needed"] + ["replan_needed"] * 3 + ["retrieval_needed", "replan_limit"])
        assert [route.reason for route in routes] == expected
        assert all(route.counter_receipt_id is not None for route in routes[:-1])
        assert routes[-1].counter_receipt_id is None
        assert (storage.state.routing_metadata.retrieval_count, storage.state.routing_metadata.replan_count) == (
            (3, 1) if stop == "retrieval_limit" else (2, 3))
        assert result.policy.state.state_version == result.run_status.history.basis.state_version + 1
        assert len(db.rows["decision_outbox"]) == 1
    assert await workflow.recover("sourceful-policy") == result
    assert len(adapter.received) == expected_calls


@pytest.mark.parametrize("resource", ["clock", "finishing", "policy", "source"])
async def test_changed_run_settings_block_admission(monkeypatch, resource):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    if resource == "clock":
        workflow.roles.clock = lambda: "2026-01-01T00:00:00.000000Z"
    elif resource == "finishing":
        workflow.assessed.commands._completion_check = object()
    elif resource == "policy":
        workflow.policy._policy_check.profile = workflow.policy._policy_check.profile.model_copy(update={"policy_version": "changed"})
    else:
        from incident_platform.persistence.associations import SopResolverIdentity
        workflow.roles.sources._resolver = SopResolverIdentity("changed", "changed")
    with pytest.raises(PersistenceError):
        await workflow.run("workflow")
    assert not adapter.received and not created.history.events


async def test_unfinished_decision_blocks_other_calls(monkeypatch):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    execution = created.execution.adaptive_execution_id
    admitted = await workflow.roles.route(execution)
    for method in (workflow.roles.resolve, workflow.roles.run_reserved_step):
        with pytest.raises(PersistenceError) as error:
            await method(execution, decision_id="wrong-admission")
        assert error.value.code == "ADAPTIVE_ROUTE_CHANGED"
    assert (await workflow.inspect("workflow")).history == admitted
    assert not adapter.received


@pytest.mark.parametrize("failure", ["ack", "cancel_ack", "unconfirmed_commit"])
async def test_unconfirmed_policy_result_is_read_without_rerunning_rules(monkeypatch, failure):
    from test_policy_handoff import setup
    _command, _selector, run_service, adapter, db, storage, _transaction = await setup(monkeypatch)
    transactions(monkeypatch)
    workflow = build_adaptive_workflow(run_service.adaptive, profile(run_service.adaptive))
    await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "parent-trace")
    if failure == "unconfirmed_commit":
        async def uncertain(*args):
            raise CommitOutcomeUnknown()
        monkeypatch.setattr(workflow.policy, "_finish", uncertain)
    else:
        db.fail = failure
    with pytest.raises((CommitOutcomeUnknown, asyncio.CancelledError)):
        await workflow.run("workflow")
    run_service.adaptive.routing_rules.facts_from_state = lambda _: pytest.fail("recovery ran the routing rules again")
    reopened = build_adaptive_workflow(run_service.adaptive, workflow.runs.profile)
    if failure == "unconfirmed_commit":
        with pytest.raises(CommitOutcomeUnknown):
            await reopened.recover("workflow")
        with pytest.raises(CommitOutcomeUnknown):
            await reopened.run("workflow")
        assert not db.rows.get("decision_outbox")
    else:
        assert (await reopened.recover("workflow")).disposition == "policy_handoff"
        assert len(db.rows["decision_outbox"]) == 1
    assert not adapter.received


@pytest.mark.parametrize("change", ["missing", "index", "scope", "trace", "version", "digest", "duplicates"])
async def test_workflow_header_and_original_execution_bindings_fail_closed(monkeypatch, change):
    import json

    import rfc8785
    from pydantic import ValidationError

    from incident_platform.common.content_hash import hash_bytes

    workflow, created, storage, adapter = await sourceful(monkeypatch)
    rows = storage.rows["role_episode_executions"]
    row = next(row for row in rows if row["execution_id"] == "workflow")
    if change == "missing":
        rows.remove(row)
    elif change == "index":
        row["state_version"] += 1
    else:
        header = json.loads(row["document"])
        if change == "scope":
            header["source_receipt_ids"] = ["not-the-original-selection"]
        elif change == "trace":
            header["trace_id"] = "other-trace"
        elif change == "version":
            header["schema_version"] = "unexpected_format"
        elif change == "digest":
            header["profile_hash"]["value"] = "0" * 64
        else:
            header["source_receipt_ids"] = ["duplicate", "duplicate"]
        # Matching bytes and checksum still require the original link.
        raw = rfc8785.dumps(header)
        row.update(document=raw, storage_sha256=hash_bytes(raw))
    with pytest.raises((PersistenceError, ValidationError)):
        await workflow.run("workflow")
    assert not adapter.received and not created.history.events


async def test_new_workflow_family_cannot_enter_old_fixed_or_adaptive_readers(monkeypatch):
    from pydantic import ValidationError

    from incident_platform.persistence.adaptive.adaptive_run_records import replay_adaptive
    from incident_platform.persistence.roles.role_tool_history import (
        replay_five_roles,
        replay_neutral_roles,
        replay_tool_episodes,
    )
    _workflow, created, _storage, adapter = await sourceful(monkeypatch)
    for reader in (replay_adaptive, replay_tool_episodes, replay_five_roles, replay_neutral_roles):
        with pytest.raises(ValidationError):
            reader(created.execution.model_dump(), ())
    assert not adapter.received


async def test_no_candidate_finish_is_unfinished_and_recover_before_route_is_ready(monkeypatch):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    assert (await workflow.recover("workflow")).disposition == "ready"
    workflow.roles.routing_rules.facts_from_state = lambda state: facts(state, retrieval_needed=ROUTE_FACT_FALSE, plan_current=ROUTE_FACT_TRUE, waiting_for_verification=ROUTE_FACT_FALSE)
    result = await workflow.run("workflow")
    assert result.disposition == "unfinished"
    assert result.run_status.history.events[-1].observation.disposition == "acceptance_required"
    assert result.assessed is result.policy is None and not adapter.received
    assert await workflow.recover("workflow") == result
    assert created.execution == result.run_status.execution


async def test_callback_drift_after_admission_blocks_before_child_dispatch(monkeypatch):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    route = workflow.roles.route
    async def drift(*args, **kwargs):
        admitted = await route(*args, **kwargs)
        workflow.assessed.commands._clock = lambda: "changed"
        return admitted
    monkeypatch.setattr(workflow.roles, "route", drift)
    with pytest.raises(PersistenceError, match="workflow installation"):
        await workflow.run("workflow")
    assert not adapter.received
    saved = await workflow.roles.inspect(created.execution.adaptive_execution_id)
    assert saved.step_to_finish is not None and saved.provider_calls == 0
