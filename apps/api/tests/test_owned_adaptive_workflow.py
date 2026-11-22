"""Actual scripted workflow composition with transaction-shaped storage, not real PG/model evidence."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from test_adaptive_router import facts
from test_neutral_role_adoption import neutral_reply
from test_owned_adaptive_admission import installed
from test_policy_handoff import profile as policy_profile

from incident_platform.persistence import adaptive_store, adaptive_workflow, role_tool_store
from incident_platform.persistence.adaptive_workflow import (
    OwnedAdaptiveWorkflow,
    OwnedAdaptiveWorkflowProfile,
    source_binding,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError


def profile(adaptive):
    from test_owned_five_roles import full_profile as fixture_profile

    from incident_platform.persistence.associations import SopResolverIdentity
    value, _ = fixture_profile()
    # Enrich the existing SQL-shape source double with its actual fixture resolver identity.
    adaptive.sources._resolver = SopResolverIdentity(value.sources.resolver_id, value.sources.resolver_rules_version)
    adaptive.sources._dt = None
    return OwnedAdaptiveWorkflowProfile(schema_id="owned_adaptive_workflow_profile", schema_version="1.0.0",
        capability="owned-adaptive-assessed-and-policy-terminal-r1", adaptive=adaptive.profile,
        sources=source_binding(adaptive), assessed_terminal="original-output3-state2-r1", policy_terminal=policy_profile())


def transactions(monkeypatch):
    monkeypatch.setattr(adaptive_workflow, "write_transaction", adaptive_store.write_transaction)
    monkeypatch.setattr(adaptive_workflow, "read_transaction", adaptive_store.read_transaction)
    monkeypatch.setattr(adaptive_workflow, "_current", role_tool_store._current)


async def sourceful(monkeypatch, *, reply_factory=neutral_reply):
    from incident_platform.persistence import (
        adaptive_acceptance,
        adaptive_terminal,
        role_episode_store,
        terminal_commands,
        terminal_sources,
    )
    phase = {"planned": False, "verified": False}
    def derive(state):
        return facts(state, retrieval_needed="true" if state.routing_metadata.retrieval_count == 0 else "false",
            plan_current="true" if phase["planned"] else "false",
            verification_pending="true" if phase["planned"] and not phase["verified"] else "false")
    adaptive, storage, _value, adapter, _children = await installed(monkeypatch, derive=derive)
    for name in ("_version", "_state", "_known"):
        monkeypatch.setattr(terminal_sources, name, getattr(role_tool_store, name))
    monkeypatch.setattr(terminal_sources, "state_source_reader", role_episode_store.state_source_reader)
    original_transaction = adaptive_store.write_transaction
    @asynccontextmanager
    async def owned_transaction(engine):
        async with original_transaction(engine) as connection:
            connection.engine = engine
            connection.in_transaction = lambda: True
            yield connection
    for module in (adaptive_store, adaptive_acceptance, adaptive_terminal, terminal_commands):
        monkeypatch.setattr(module, "write_transaction", owned_transaction)
        if hasattr(module, "read_transaction"):
            monkeypatch.setattr(module, "read_transaction", owned_transaction)
    monkeypatch.setattr(terminal_commands, "_current", role_tool_store._current)
    generate = adapter.generate
    async def scripted(request):
        adapter._replies.append(reply_factory(request))
        result = await generate(request)
        if request.context.role == "planning":
            phase["planned"] = True
        if request.context.role == "verification":
            phase["verified"] = True
        return result
    adapter.generate = scripted
    transactions(monkeypatch)
    workflow = OwnedAdaptiveWorkflow(adaptive, profile(adaptive))
    snapshot = await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "parent-trace")
    return workflow, snapshot, storage, adapter


async def test_sourceful_single_entry_runs_to_original_state2_and_recovers(monkeypatch):
    workflow, created, storage, adapter = await sourceful(monkeypatch)
    assert not adapter.received and not created.history.events
    result = await workflow.run("workflow")
    assert result.disposition == "assessed_terminal"
    assert result.assessed.disposition == "committed" and result.policy is None
    assert result.assessed.state.active_basis == result.snapshot.history.basis
    assert result.assessed.state.state_version == result.snapshot.history.basis.state_version + 1
    assert result.snapshot.history.provider_calls == len(adapter.received) == 4
    assert result.snapshot.history.handler_calls == 1
    assert len(storage.rows["terminal_outbox"]) == 1
    reopened = OwnedAdaptiveWorkflow(workflow.adaptive, workflow.profile)
    assert await reopened.recover("workflow") == result
    assert await reopened.run("workflow") == result
    assert len(adapter.received) == 4


async def test_default_unknown_explicit_policy_lane_has_no_candidate_or_model_call(monkeypatch):
    from test_policy_handoff import setup
    _command, _selector, owner, adapter, db, storage, _transaction = await setup(monkeypatch)
    transactions(monkeypatch)
    workflow = OwnedAdaptiveWorkflow(owner.adaptive, profile(owner.adaptive))
    await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "parent-trace")
    result = await workflow.run("workflow")
    assert result.disposition == "policy_terminal" and result.assessed is None
    assert result.policy.state.observation.trigger == "unknown"
    assert result.policy.state.observation.accepted_content is None
    assert result.policy.state.active_basis == result.snapshot.history.basis
    assert result.policy.state.state_version == result.snapshot.history.basis.state_version + 1
    assert not adapter.received and len(db.rows["terminal_outbox"]) == 1
    assert await workflow.recover("workflow") == result
    assert await workflow.run("workflow") == result


async def test_existing_pending_admission_is_reconciliation_only(monkeypatch):
    workflow, snapshot, _storage, adapter = await sourceful(monkeypatch)
    admitted = await workflow.adaptive.route(snapshot.execution.adaptive_execution_id)
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.run("workflow")
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.recover("workflow")
    assert (await workflow.inspect("workflow")).history == admitted
    assert not adapter.received


async def test_two_initial_callers_cannot_adopt_each_others_admission(monkeypatch):
    workflow, _snapshot, _storage, adapter = await sourceful(monkeypatch)
    original = workflow.adaptive.route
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
    monkeypatch.setattr(workflow.adaptive, "route", race)
    first = asyncio.create_task(workflow.run("workflow"))
    second = asyncio.create_task(workflow.run("workflow"))
    with pytest.raises(PersistenceError, match="workflow progression changed"):
        await second
    result = await first
    assert result.disposition == "assessed_terminal"
    assert len(adapter.received) == 4


@pytest.mark.parametrize("failure", ["error", "cancel"])
async def test_initial_binding_and_adaptive_header_are_one_atomic_creation(monkeypatch, failure):
    from sqlalchemy.sql.dml import Insert

    from incident_platform.persistence.adaptive_workflow import adaptive_identity
    workflow, _created, storage, adapter = await sourceful(monkeypatch)
    original = adaptive_workflow.write_transaction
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
    monkeypatch.setattr(adaptive_workflow, "write_transaction", transaction)
    with pytest.raises(asyncio.CancelledError if failure == "cancel" else ValueError):
        await workflow.create("second", storage.state.run_id, storage.state.incident_id, "parent-trace")
    ids = {row["execution_id"] for row in storage.rows["role_episode_executions"]}
    assert "second" not in ids and adaptive_identity(workflow.adaptive.owner_id, "second") not in ids
    assert not adapter.received and not storage.receipts


async def test_lost_creation_ack_and_binding_conflicts_do_not_duplicate_or_attach(monkeypatch):
    from incident_platform.persistence.adaptive_workflow import adaptive_identity
    workflow, original, storage, adapter = await sourceful(monkeypatch)
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.create("second", storage.state.run_id, storage.state.incident_id, "parent-trace")
    retained = await workflow.create("second", storage.state.run_id, storage.state.incident_id, "parent-trace")
    assert retained.execution.execution_id == "second"
    assert len([row for row in storage.rows["role_episode_executions"] if row["execution_id"] == "second"]) == 1
    with pytest.raises(PersistenceError, match="scope differs"):
        await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "other-trace")
    old_id = adaptive_identity(workflow.adaptive.owner_id, "third")
    await workflow.adaptive.start(old_id, storage.state.run_id, storage.state.incident_id, "parent-trace")
    with pytest.raises(PersistenceError, match="adopt an old"):
        await workflow.create("third", storage.state.run_id, storage.state.incident_id, "parent-trace")
    changed_profile = workflow.profile.model_copy(update={"policy_terminal": workflow.profile.policy_terminal.model_copy(update={"policy_version": "other"})})
    changed = OwnedAdaptiveWorkflow(workflow.adaptive, changed_profile)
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
    assert result.disposition == ("cancelled" if failure == "cancel" else "failed")
    assert result.assessed is result.policy is None
    assert "terminal_commands" not in storage.rows and len(adapter.received) == 1
    assert (await workflow.run("workflow")).disposition == result.disposition
    assert len(adapter.received) == 1


@pytest.mark.parametrize("stage", ["preparation", "terminal"])
async def test_original_terminal_commit_uncertainty_never_repeats_workflow_calls(monkeypatch, stage):
    workflow, _created, storage, adapter = await sourceful(monkeypatch)
    commands = workflow.assessed.commands
    original = commands._reserve_on if stage == "preparation" else commands._finish
    async def lose(*args, **kwargs):
        if stage == "terminal":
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
    assert result.disposition == "assessed_terminal"
    assert await workflow.recover("workflow") == result
    assert len(adapter.received) == 4 and len(storage.rows["terminal_outbox"]) == 1


@pytest.mark.parametrize("stop", ["unknown", "budget", "retrieval_limit", "replan_limit"])
async def test_sourceful_predecessor_then_explicit_policy_stop_preserves_actual_counts(monkeypatch, stop):
    from test_policy_handoff import setup

    from incident_platform.persistence import policy_handoff_commands
    from incident_platform.persistence.records import storage_digest
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.canonical import canonical_incident_state_bytes

    _command, _selector, owner, adapter, db, storage, transaction = await setup(monkeypatch)
    def derive(state):
        retrievals = state.routing_metadata.retrieval_count
        replans = state.routing_metadata.replan_count
        if stop == "retrieval_limit":
            # Exhaust retrieval, permit the independent replan, then request
            # another retrieval so the original owned counter causes the stop.
            return facts(state, retrieval_needed="false" if retrievals == 3 and replans == 0 else "true",
                replan_needed="true" if retrievals == 3 and replans == 0 else "false")
        if stop == "replan_limit":
            # After source production, exhaust replans, then permit a second
            # retrieval before requesting the exhausted replan counter again.
            return facts(state, retrieval_needed="true" if retrievals == 0 or (replans == 3 and retrievals == 1) else "false",
                replan_needed="true" if retrievals and (replans < 3 or retrievals == 2) else "false")
        initial = state.routing_metadata.retrieval_count == 0
        return facts(state, retrieval_needed="true" if initial else "false",
            handoff_required="unknown" if not initial and stop == "unknown" else "false",
            plan_current="true" if initial else "false")
    owner.adaptive.deriver.derive = derive
    generate = adapter.generate
    async def scripted(request):
        adapter._replies.append(neutral_reply(request))
        return await generate(request)
    adapter.generate = scripted
    @asynccontextmanager
    async def current_projection(engine):
        # The two reusable SQL-shape fixtures represent different tables. Mirror
        # the actual canonical transition result, never invent State/source work.
        if not db.rows.get("terminal_commands"):
            state = storage.state
            raw = canonical_incident_state_bytes(state)
            db.rows["incident_heads"][0]["state_version"] = state.state_version
            if not any(row["state_version"] == state.state_version for row in db.rows["state_versions"]):
                db.rows["state_versions"].append({"run_id": state.run_id, "incident_id": state.incident_id,
                    "state_version": state.state_version, "producing_delta_id": None, "document": raw,
                    "storage_sha256": storage_digest(raw), "state_hash": bind_incident_state(state).state_hash.value})
        async with transaction(engine) as connection:
            yield connection
    monkeypatch.setattr(policy_handoff_commands, "write_transaction", current_projection)
    monkeypatch.setattr(policy_handoff_commands, "read_transaction", current_projection)
    transactions(monkeypatch)
    workflow = OwnedAdaptiveWorkflow(owner.adaptive, profile(owner.adaptive))
    await workflow.create("sourceful-policy", storage.state.run_id, storage.state.incident_id, "parent-trace")
    result = await workflow.run("sourceful-policy")
    expected_calls = {"unknown": 2, "budget": owner.adaptive.profile.policy.max_agent_calls,
        "retrieval_limit": 7, "replan_limit": 7}[stop]
    assert result.disposition == "policy_terminal"
    assert result.policy.state.observation.provider_calls == len(adapter.received) == expected_calls
    assert result.policy.state.observation.handler_calls == {"retrieval_limit": 3, "replan_limit": 2}.get(stop, 1)
    assert result.policy.state.observation.trigger == ("agent_call_limit" if stop == "budget" else stop)
    assert result.policy.state.observation.accepted_content is None
    assert all(request.context.role != "verification" for request in adapter.received)
    assert result.policy.state.active_basis == result.snapshot.history.basis
    if stop in {"retrieval_limit", "replan_limit"}:
        from incident_platform.persistence.adaptive_records import RouteAdmitted
        routes = [event.observation for event in result.snapshot.history.events
                  if isinstance(event.observation, RouteAdmitted)]
        expected = (["retrieval_needed"] * 3 + ["replan_needed", "retrieval_limit"]
                    if stop == "retrieval_limit" else
                    ["retrieval_needed"] + ["replan_needed"] * 3 + ["retrieval_needed", "replan_limit"])
        assert [route.reason for route in routes] == expected
        assert all(route.counter_receipt_id is not None for route in routes[:-1])
        assert routes[-1].counter_receipt_id is None
        assert (storage.state.routing_metadata.retrieval_count, storage.state.routing_metadata.replan_count) == (
            (3, 1) if stop == "retrieval_limit" else (2, 3))
        assert result.policy.state.state_version == result.snapshot.history.basis.state_version + 1
        assert len(db.rows["terminal_outbox"]) == 1
    assert await workflow.recover("sourceful-policy") == result
    assert len(adapter.received) == expected_calls


@pytest.mark.parametrize("resource", ["clock", "terminal", "policy", "source"])
async def test_frozen_workflow_installation_rejects_drift_before_admission(monkeypatch, resource):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    if resource == "clock":
        workflow.adaptive.clock = lambda: "2026-01-01T00:00:00.000000Z"
    elif resource == "terminal":
        workflow.assessed.commands._execution_owner = object()
    elif resource == "policy":
        workflow.policy._owner.profile = workflow.policy._owner.profile.model_copy(update={"policy_version": "changed"})
    else:
        from incident_platform.persistence.associations import SopResolverIdentity
        workflow.adaptive.sources._resolver = SopResolverIdentity("changed", "changed")
    with pytest.raises(PersistenceError):
        await workflow.run("workflow")
    assert not adapter.received and not created.history.events


async def test_pending_decision_guards_reject_other_admission_without_dispatch(monkeypatch):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    execution = created.execution.adaptive_execution_id
    admitted = await workflow.adaptive.route(execution)
    for method in (workflow.adaptive.resolve, workflow.adaptive.run_pending):
        with pytest.raises(PersistenceError) as error:
            await method(execution, decision_id="wrong-admission")
        assert error.value.code == "ADAPTIVE_ROUTE_CHANGED"
    assert (await workflow.inspect("workflow")).history == admitted
    assert not adapter.received


@pytest.mark.parametrize("failure", ["ack", "cancel_ack", "pending"])
async def test_policy_uncertainty_is_recovery_only_without_rederivation(monkeypatch, failure):
    from test_policy_handoff import setup
    _command, _selector, owner, adapter, db, storage, _transaction = await setup(monkeypatch)
    transactions(monkeypatch)
    workflow = OwnedAdaptiveWorkflow(owner.adaptive, profile(owner.adaptive))
    await workflow.create("workflow", storage.state.run_id, storage.state.incident_id, "parent-trace")
    if failure == "pending":
        async def uncertain(*args):
            raise CommitOutcomeUnknown()
        monkeypatch.setattr(workflow.policy, "_finish", uncertain)
    else:
        db.fail = failure
    with pytest.raises((CommitOutcomeUnknown, asyncio.CancelledError)):
        await workflow.run("workflow")
    owner.adaptive.deriver.derive = lambda _: pytest.fail("workflow recovery rederived")
    reopened = OwnedAdaptiveWorkflow(owner.adaptive, workflow.profile)
    if failure == "pending":
        with pytest.raises(CommitOutcomeUnknown):
            await reopened.recover("workflow")
        with pytest.raises(CommitOutcomeUnknown):
            await reopened.run("workflow")
        assert not db.rows.get("terminal_outbox")
    else:
        assert (await reopened.recover("workflow")).disposition == "policy_terminal"
        assert len(db.rows["terminal_outbox"]) == 1
    assert not adapter.received


@pytest.mark.parametrize("change", ["missing", "index", "scope", "trace", "version", "digest", "duplicates"])
async def test_workflow_header_and_original_execution_bindings_fail_closed(monkeypatch, change):
    import json

    import rfc8785
    from pydantic import ValidationError

    from incident_platform.persistence.records import storage_digest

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
            header["schema_version"] = "2.0.0"
        elif change == "digest":
            header["profile_hash"]["value"] = "0" * 64
        else:
            header["source_receipt_ids"] = ["duplicate", "duplicate"]
        # Canonical bytes and checksum do not authorize another original binding.
        raw = rfc8785.dumps(header)
        row.update(document=raw, storage_sha256=storage_digest(raw))
    with pytest.raises((PersistenceError, ValidationError)):
        await workflow.run("workflow")
    assert not adapter.received and not created.history.events


async def test_new_workflow_family_cannot_enter_old_fixed_or_adaptive_readers(monkeypatch):
    from pydantic import ValidationError

    from incident_platform.persistence.adaptive_records import replay_adaptive
    from incident_platform.persistence.role_tool_history import (
        replay_five_roles,
        replay_neutral_roles,
        replay_tool_episodes,
    )
    _workflow, created, _storage, adapter = await sourceful(monkeypatch)
    for reader in (replay_adaptive, replay_tool_episodes, replay_five_roles, replay_neutral_roles):
        with pytest.raises(ValidationError):
            reader(created.execution.model_dump(), ())
    assert not adapter.received


async def test_no_candidate_finish_is_nonterminal_and_recover_before_route_is_ready(monkeypatch):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    assert (await workflow.recover("workflow")).disposition == "ready"
    workflow.adaptive.deriver.derive = lambda state: facts(state, retrieval_needed="false", plan_current="true", verification_pending="false")
    result = await workflow.run("workflow")
    assert result.disposition == "nonterminal"
    assert result.snapshot.history.events[-1].observation.disposition == "acceptance_required"
    assert result.assessed is result.policy is None and not adapter.received
    assert await workflow.recover("workflow") == result
    assert created.execution == result.snapshot.execution


async def test_callback_drift_after_admission_blocks_before_child_dispatch(monkeypatch):
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    route = workflow.adaptive.route
    async def drift(*args, **kwargs):
        admitted = await route(*args, **kwargs)
        workflow.assessed.commands._clock = lambda: "changed"
        return admitted
    monkeypatch.setattr(workflow.adaptive, "route", drift)
    with pytest.raises(PersistenceError, match="workflow installation"):
        await workflow.run("workflow")
    assert not adapter.received
    retained = await workflow.adaptive.inspect(created.execution.adaptive_execution_id)
    assert retained.pending is not None and retained.provider_calls == 0
