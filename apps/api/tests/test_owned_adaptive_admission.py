"""Actual scripted sources and port with transaction doubles; not PostgreSQL evidence."""
import asyncio
from contextlib import asynccontextmanager
from itertools import count
from types import SimpleNamespace

import pytest
from test_action_trace_runtime import new_session
from test_adaptive_router import facts, policy
from test_neutral_role_adoption import profile as neutral_profile
from test_owned_five_roles import reply
from test_owned_role_tools import sourceful_tools
from trace_fixtures import trace_doc

from incident_platform.persistence import adaptive_child, adaptive_store, role_tool_store
from incident_platform.persistence.adaptive_child import OwnedSingleRoleProducer
from incident_platform.persistence.adaptive_records import AdaptiveAdmissionProfile, replay_adaptive
from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.neutral_role_producer import OwnedNeutralRoleProducer
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_records import digest, exact_bytes


async def installed(monkeypatch, *, derive=None, max_calls=8, max_handlers=6):
    legacy, storage, value, adapter = await sourceful_tools(monkeypatch, profile=neutral_profile(), producer_type=OwnedNeutralRoleProducer)
    storage.rows.clear()
    template = legacy._store.profile
    bounds = template.bounds.model_copy(update={"max_agent_calls": max_calls, "max_retrievals": 3, "max_replans": 3})
    template = template.model_copy(update={"bounds": bounds, "acceptance": template.acceptance.model_copy(update={"policy": bounds})})
    chosen = policy(max_agent_calls=max_calls, **template.role_execution.model_dump())
    profile = AdaptiveAdmissionProfile(schema_id="adaptive_admission_profile", schema_version="1.0.0",
        capability="owned-adaptive-nonterminal-episodes-r1", policy=chosen, episode=template, max_handler_calls=max_handlers)
    selected = SimpleNamespace(derive=derive or (lambda state: facts(state,
        retrieval_needed="true" if state.routing_metadata.retrieval_count == 0 else "false",
        handoff_required="false" if state.routing_metadata.retrieval_count == 0 else "unknown")))
    original_transaction = role_tool_store.write_transaction
    @asynccontextmanager
    async def transaction(engine):
        async with original_transaction(engine) as connection:
            def filtered(statement, result):
                if not getattr(statement, "is_select", False):
                    return result
                rows = result.rows
                for key, item in statement.compile().params.items():
                    column = key.rsplit("_", 1)[0]
                    if rows and column in rows[0]:
                        rows = [r for r in rows if r[column] == item]
                return type(result)(rows)
            class Filtered:
                engine = connection.engine
                def in_transaction(self):
                    return connection.in_transaction()
                async def execute(self, statement):
                    return filtered(statement, await connection.execute(statement))
                async def run_sync(self, callback, *args):
                    def invoke(sync):
                        class SyncFiltered:
                            engine = sync.engine
                            def in_transaction(self):
                                return sync.in_transaction()
                            def execute(self, statement):
                                return filtered(statement, sync.execute(statement))
                        return callback(SyncFiltered(), *args)
                    return await connection.run_sync(invoke)
            yield Filtered()
    for module in (adaptive_store, role_tool_store):
        monkeypatch.setattr(module, "write_transaction", transaction)
        monkeypatch.setattr(module, "read_transaction", transaction)
    from incident_platform.persistence import role_tool_producer
    monkeypatch.setattr(role_tool_producer, "write_transaction", transaction)
    monkeypatch.setattr(adaptive_store, "_current", role_tool_store._current)
    monkeypatch.setattr(adaptive_store, "_version", role_tool_store._version)
    monkeypatch.setattr(adaptive_store, "_state", lambda value: value)
    monkeypatch.setattr(adaptive_store, "_known", role_tool_store._known)
    monkeypatch.setattr(adaptive_child, "_known", role_tool_store._known)
    children = {}
    sequence = count()
    def factory(child_profile):
        key = digest(exact_bytes(child_profile)).value
        if key not in children:
            doc = trace_doc(sealed=False)
            doc.update(run_id=storage.state.run_id, incident_id=storage.state.incident_id,
                trace_id=identity("adaptive-trace", child_profile.parent_decision_id, 0),
                limits=child_profile.trace_limits.model_dump(mode="json"))
            child = OwnedSingleRoleProducer(legacy._store.sources, owner_id="episode-owner",
                profile=child_profile, adapter=adapter, new_call_id=lambda: "adaptive-call-" + str(next(sequence)),
                clock=legacy._store.clock, source_factory=legacy._source_factory, trace=new_session(doc))
            monkeypatch.setattr(child._store._state, "_commit_on", legacy._store._state._commit_on)
            monkeypatch.setattr(child._store._state, "_receipt", legacy._store._state._receipt)
            children[key] = child
        return children[key]
    verifier_doc = trace_doc(sealed=False)
    verifier_doc.update(run_id=storage.state.run_id, incident_id=storage.state.incident_id, trace_id="parent-trace", limits=profile.episode.trace_limits.model_dump(mode="json"))
    store = AdaptiveAdmissionStore(legacy._store.sources, owner_id="episode-owner", profile=profile,
        deriver=selected, children=factory, verifier_adapter=adapter, verifier_trace=new_session(verifier_doc), clock=legacy._store.clock)
    monkeypatch.setattr(store._state, "_commit_on", legacy._store._state._commit_on)
    monkeypatch.setattr(store._state, "_receipt", legacy._store._state._receipt)
    await store.start("adaptive", storage.state.run_id, storage.state.incident_id, "parent-trace")
    return store, storage, value, adapter, children


async def test_actual_sourceful_child_then_owned_completion_and_next_route(monkeypatch):
    store, storage, _value, adapter, children = await installed(monkeypatch)
    original = adapter.generate
    async def scripted(request):
        adapter._replies.append(reply(request, request_tool=not adapter.received))
        return await original(request)
    adapter.generate = scripted
    history = await store.route("adaptive")
    assert history.pending is not None and storage.state.routing_metadata.retrieval_count == 1
    assert len(storage.receipts) == 1
    with pytest.raises(CommitOutcomeUnknown):
        await store.route("adaptive")
    with pytest.raises(CommitOutcomeUnknown):
        await store.resolve("adaptive")
    completed = await store.run_pending("adaptive")
    assert completed.pending is None and not completed.stopped
    assert completed.provider_calls == len(adapter.received) == 2
    assert completed.handler_calls == 1 and len(storage.sources) == 2
    assert storage.state.routing_metadata.retrieval_count == 1
    assert len(storage.receipts) == 2
    stopped = await store.route("adaptive")
    assert stopped.stopped and stopped.events[-1].observation.reason == "unknown"
    assert stopped.events[-1].observation.disposition == "handoff_proposal"
    assert await store.inspect("adaptive") == stopped
    assert await store.run_pending("adaptive") == stopped
    assert len(adapter.received) == 2
    assert all(child._store.profile.schema_version == "5.0.0" for child in children.values())
    assert "terminal_commands" not in storage.rows
    assert replay_adaptive(stopped.execution, stopped.events) == stopped


@pytest.mark.parametrize("changes", [{"handoff_required": "unknown"}, {"sources_exhausted": "true"}, {}])
async def test_no_candidate_stop_never_creates_terminal_or_provider_call(monkeypatch, changes):
    store, storage, _, adapter, children = await installed(monkeypatch, derive=lambda state: facts(state, **changes))
    history = await store.route("adaptive")
    assert history.stopped and history.pending is None
    assert not children and not adapter.received and not storage.receipts
    assert "terminal_commands" not in storage.rows
    assert await store.route("adaptive") == history


@pytest.mark.parametrize("kind", ["mutation", "stale", "exception", "cancel"])
async def test_derivation_failure_rolls_back_without_admission(monkeypatch, kind):
    def derive(state):
        if kind == "mutation":
            object.__setattr__(state.routing_metadata, "retrieval_count", 1)
        if kind == "exception":
            raise ValueError("synthetic failure")
        if kind == "cancel":
            raise asyncio.CancelledError()
        result = facts(state, retrieval_needed="true")
        if kind == "stale":
            return result.model_copy(update={"basis": result.basis.model_copy(update={"state_version": 999})})
        return result
    store, storage, _, adapter, _ = await installed(monkeypatch, derive=derive)
    with pytest.raises(asyncio.CancelledError if kind == "cancel" else Exception):
        await store.route("adaptive")
    assert not (await store.inspect("adaptive")).events
    assert not adapter.received and not storage.receipts


async def plain_reply(adapter, storage, value, *, tool=False):
    original = adapter.generate
    async def scripted(request):
        adapter._replies.append(reply(request, request_tool=tool))
        return await original(request)
    adapter.generate = scripted


@pytest.mark.parametrize("changes,counter", [({"new_evidence": "true"}, None), ({"unchecked_conflict": "true"}, None), ({"plan_current": "false"}, None), ({"replan_needed": "true"}, "replan")])
async def test_real_selected_role_completion_and_global_call_exhaustion(monkeypatch, changes, counter):
    store, storage, value, adapter, children = await installed(monkeypatch, max_calls=1, derive=lambda state: facts(state, **changes))
    await plain_reply(adapter, storage, value)
    history = await store.route("adaptive")
    assert bool(history.pending.counter_receipt_id) == (counter is not None)
    completed = await store.run_pending("adaptive")
    assert completed.provider_calls == 1 and completed.handler_calls == 0
    stopped = await store.route("adaptive")
    assert stopped.events[-1].observation.reason == "agent_call_limit"
    assert stopped.events[-1].observation.remaining_calls == 0
    assert storage.state.routing_metadata.replan_count == int(counter == "replan")
    assert len(adapter.received) == 1
    child, = children.values()
    with pytest.raises(Exception, match="parent"):
        await child.start("forged", storage.state.run_id, storage.state.incident_id, "trace")
    with pytest.raises(Exception, match="parent"):
        await child.admit_next(history.pending.child_execution_id)


async def test_repeated_children_reserve_only_remaining_global_calls(monkeypatch):
    store, storage, value, adapter, children = await installed(monkeypatch, max_calls=2,
        derive=lambda state: facts(state, new_evidence="true"))
    await plain_reply(adapter, storage, value)
    for remaining in (2, 1):
        routed = await store.route("adaptive")
        assert routed.pending.remaining_calls == remaining
        await store.run_pending("adaptive")
    stopped = await store.route("adaptive")
    assert stopped.stopped and stopped.provider_calls == 2 and stopped.steps == 2
    assert sorted(c._store.profile.bounds.max_agent_calls for c in children.values()) == [1, 2]
    assert len(adapter.received) == 2


@pytest.mark.parametrize("bound", ["calls", "handlers"])
async def test_tool_continuation_exhaustion_does_not_invent_an_extra_call(monkeypatch, bound):
    store, storage, value, adapter, _ = await installed(monkeypatch,
        max_calls=1 if bound == "calls" else 3, max_handlers=0 if bound == "handlers" else 6)
    await plain_reply(adapter, storage, value, tool=True)
    await store.route("adaptive")
    failed = await store.run_pending("adaptive")
    assert failed.stopped and failed.events[-1].observation.outcome == "failed"
    assert failed.provider_calls == 1 and len(adapter.received) == 1
    assert failed.handler_calls == (1 if bound == "calls" else 0)
    assert await store.route("adaptive") == failed
    assert await store.run_pending("adaptive") == failed


async def test_lost_admission_commit_recovers_original_without_double_counter(monkeypatch):
    store, storage, _, adapter, _ = await installed(monkeypatch)
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await store.route("adaptive")
    history = await store.inspect("adaptive")
    assert history.pending is not None and storage.state.routing_metadata.retrieval_count == 1
    with pytest.raises(CommitOutcomeUnknown):
        await store.route("adaptive")
    assert len(storage.receipts) == 1 and not adapter.received


async def test_pending_actual_invocation_is_not_repeated_on_restart(monkeypatch):
    store, storage, _, adapter, _ = await installed(monkeypatch)
    entered = asyncio.Event()
    async def blocked(request):
        adapter.received.append(request)
        entered.set()
        await asyncio.Future()
    adapter.generate = blocked
    await store.route("adaptive")
    task = asyncio.create_task(store.run_pending("adaptive"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    resolved = await store.resolve("adaptive")
    assert resolved.stopped and resolved.events[-1].observation.outcome == "cancelled"
    assert resolved.provider_calls == len(adapter.received) == 1
    assert await store.run_pending("adaptive") == resolved
    assert storage.state.routing_metadata.retrieval_count == 1


@pytest.mark.parametrize("fault", ["owner", "profile", "factory_mutation", "installation"])
async def test_child_installation_cannot_rebind_parent_selection(monkeypatch, fault):
    from incident_platform.persistence.errors import PersistenceError
    store, storage, _, adapter, _ = await installed(monkeypatch)
    original = store.children
    def changed(profile):
        child = original(profile)
        if fault == "owner":
            child._store.owner_id = "foreign"
        elif fault == "profile":
            object.__setattr__(child._store.profile, "parent_decision_id", "foreign")
        elif fault == "factory_mutation":
            object.__setattr__(profile, "parent_decision_id", "foreign")
        else:
            object.__setattr__(store.profile.policy, "max_steps", 99)
        return child
    store.children = changed
    # Install this test callback explicitly, then verify its effects cannot change intent.
    store._installed = (*store._installed[:3], changed, store.verifier_adapter, store.verifier_trace)
    if fault == "factory_mutation":
        history = await store.route("adaptive")
        assert history.pending is not None
        assert history.pending.decision_id != "foreign"
    else:
        with pytest.raises((PersistenceError, ValueError)):
            await store.route("adaptive")
        assert not storage.receipts and not adapter.received


async def test_rehashed_counter_or_child_completion_is_not_owned_authority(monkeypatch):
    from incident_platform.persistence.adaptive_records import AdaptiveEvent
    from incident_platform.persistence.records import storage_digest
    store, storage, value, adapter, _ = await installed(monkeypatch)
    await plain_reply(adapter, storage, value)
    await store.route("adaptive")
    completed = await store.run_pending("adaptive")
    rows = [r for r in storage.rows["role_episode_events"] if r["execution_id"] == "adaptive"]
    last = AdaptiveEvent.model_validate_json(rows[-1]["document"])
    tampered = last.model_copy(update={"observation": last.observation.model_copy(update={"provider_calls": 0})})
    raw = exact_bytes(tampered)
    rows[-1].update(document=raw, storage_sha256=storage_digest(raw))
    with pytest.raises(Exception, match="completion"):
        await store.inspect("adaptive")
    assert completed.provider_calls == len(adapter.received) == 1


async def verification_setup(monkeypatch, *, max_calls=8):
    from test_neutral_role_adoption import neutral_reply

    from incident_platform.persistence import (
        adaptive_acceptance,
        role_episode_store,
        terminal_sources,
    )
    selected = {"action": "retrieve"}
    def derive(state):
        action = selected["action"]
        return facts(state, retrieval_needed="true" if action == "retrieve" else "false",
            plan_current="false" if action == "plan" else "true", verification_pending="true" if action == "verify" else "false")
    store, storage, _value, adapter, _children = await installed(monkeypatch, derive=derive, max_calls=max_calls)
    monkeypatch.setattr(adaptive_acceptance, "write_transaction", adaptive_store.write_transaction)
    for name in ("_version", "_state", "_known"):
        monkeypatch.setattr(terminal_sources, name, getattr(role_tool_store, name))
    monkeypatch.setattr(terminal_sources, "state_source_reader", role_episode_store.state_source_reader)
    original_transaction = adaptive_store.write_transaction
    @asynccontextmanager
    async def owner_transaction(engine):
        async with original_transaction(engine) as connection:
            connection.engine = engine
            connection.in_transaction = lambda: True
            yield connection
    for module in (adaptive_store, adaptive_acceptance):
        monkeypatch.setattr(module, "write_transaction", owner_transaction)
        if hasattr(module, "read_transaction"):
            monkeypatch.setattr(module, "read_transaction", owner_transaction)
    original = adapter.generate
    async def scripted(request):
        adapter._replies.append(neutral_reply(request))
        return await original(request)
    adapter.generate = scripted
    await store.route("adaptive")
    await store.run_pending("adaptive")
    selected["action"] = "plan"
    await store.route("adaptive")
    planning = await store.run_pending("adaptive")
    assert planning.provider_calls == 3
    selected["action"] = "verify"
    return store, storage, adapter, selected


async def test_sourceful_adaptive_planning_and_single_actual_neutral_tail(monkeypatch):
    store, storage, adapter, selected = await verification_setup(monkeypatch)
    admitted = await store.route("adaptive")
    assert admitted.verification is not None and admitted.provider_calls == 3
    original_basis = admitted.basis
    completed = await store.run_pending("adaptive")
    assert completed.completion.completed.acceptance.outcome == "human_handoff"
    assert completed.completion.completed.decision is not None
    assert completed.completion.original_acceptance.result.verification is not None
    assert completed.completion.original_acceptance.result.restored().outcome == "human_handoff"
    assert completed.provider_calls == len(adapter.received) == 4
    assert completed.basis == original_basis
    assert len(adapter.received[-1].messages) == 2
    assert adapter.received[-1].context.role == "verification"
    assert len(completed.verification_result.events) == 2
    selected["action"] = "finish"
    final = await store.route("adaptive")
    assert final.events[-1].observation.disposition == "terminal_candidate"
    assert await store.inspect("adaptive") == final
    assert len(adapter.received) == 4
    assert "terminal_commands" not in storage.rows  # CAS adapter is a separate explicit call.


async def terminal_setup(monkeypatch):
    from incident_platform.persistence import adaptive_terminal, terminal_commands
    from incident_platform.persistence.adaptive_terminal import (
        AdaptiveTerminalRequest,
        AdaptiveTerminalStore,
    )
    store, storage, adapter, selected = await verification_setup(monkeypatch)
    await store.route("adaptive")
    await store.run_pending("adaptive")
    selected["action"] = "finish"
    history = await store.route("adaptive")
    for module in (adaptive_terminal, terminal_commands):
        monkeypatch.setattr(module, "write_transaction", adaptive_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", adaptive_store.read_transaction)
    monkeypatch.setattr(terminal_commands, "_current", role_tool_store._current)
    service = AdaptiveTerminalStore(store, clock=store.clock)
    request = AdaptiveTerminalRequest(schema_id="adaptive_terminal_request", schema_version="1.0.0",
        owner_id=store.owner_id, execution_id="adaptive", completion_sequence=len(history.events)-1,
        completion_hash=history.last_hash)
    return service, request, history, storage, adapter


async def test_actual_adaptive_terminal_cas_and_historical_recovery(monkeypatch):
    from incident_platform.state.terminal import TerminalState
    service, request, history, storage, adapter = await terminal_setup(monkeypatch)
    result = await service.submit(request)
    assert result.disposition == "committed"
    assert isinstance(storage.state, TerminalState)
    assert storage.state.active_basis == history.basis
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["terminal_outbox"]) == 1
    async def no_current_permission(*args, **kwargs):
        raise ValueError("current grant revoked after historical commit")
    monkeypatch.setattr(service.store.sources, "load_verified_view_on", no_current_permission)
    from incident_platform.persistence.adaptive_terminal import AdaptiveTerminalStore
    previous = service.store
    restarted_trace = trace_doc(sealed=False)
    restarted_trace.update(run_id=history.basis.run_id, incident_id=history.basis.incident_id,
        trace_id=history.execution.trace_id, limits=previous.profile.episode.trace_limits.model_dump(mode="json"))
    restarted = AdaptiveAdmissionStore(previous.sources, owner_id=previous.owner_id, profile=previous.profile,
        deriver=previous.deriver, children=previous.children, verifier_adapter=previous.verifier_adapter,
        verifier_trace=new_session(restarted_trace), clock=previous.clock)
    # The transaction double retains actual durable counter receipts across a new owner instance.
    monkeypatch.setattr(restarted._state, "_receipt", previous._state._receipt)
    service = AdaptiveTerminalStore(restarted, clock=previous.clock)
    assert await service.submit(request) == result
    assert await service.outcome(request) == result
    assert len(adapter.received) == 4


@pytest.mark.parametrize("stage", ["preparation", "terminal"])
async def test_adaptive_terminal_unknown_commit_recovers_without_call(monkeypatch, stage):
    service, request, history, storage, adapter = await terminal_setup(monkeypatch)
    finish = service.commands._finish
    async def lose(request):
        storage.lost = True
        return await finish(request)
    if stage == "preparation":
        storage.lost = True
    else:
        monkeypatch.setattr(service.commands, "_finish", lose)
    with pytest.raises(CommitOutcomeUnknown):
        await service.submit(request)
    monkeypatch.setattr(service.commands, "_finish", finish)
    result = await service.submit(request)
    assert result.disposition == "committed"
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["terminal_outbox"]) == 1
    assert len(adapter.received) == 4


@pytest.mark.parametrize("fault", ["provider", "malformed", "cancel"])
async def test_actual_adaptive_verifier_failure_or_cancellation_never_redispatches(monkeypatch, fault):
    from incident_platform.inference.fake import FakeReply
    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    original = adapter.generate
    async def failing(request):
        if request.context.role == "verification":
            adapter._replies.append(FakeReply(hang=True) if fault == "cancel" else
                FakeReply(error=RuntimeError("synthetic-private-error")) if fault == "provider" else FakeReply(completion_text="not-json"))
            # Bypass the successful fixture script, not the actual inference port.
            return await type(adapter).generate(adapter, request)
        return await original(request)
    adapter.generate = failing
    if fault == "cancel":
        task = asyncio.create_task(store.run_pending("adaptive"))
        await asyncio.wait_for(adapter.call_started(3).wait(), timeout=30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
    else:
        result = await store.run_pending("adaptive")
        assert result.completion.completed.acceptance.outcome == "failed"
        assert result.completion.completed.decision is None
        assert result.completion.original_acceptance.result.verification is None
        assert (await store.inspect("adaptive")).completion.original_acceptance == result.completion.original_acceptance
        assert "synthetic-private-error" not in result.completion.model_dump_json()
    history = await store.inspect("adaptive")
    assert history.completion is None or history.completion.completed.decision is None
    try:
        await store.run_pending("adaptive")
    except CommitOutcomeUnknown:
        pass
    assert len(adapter.received) == 4
    assert "terminal_commands" not in storage.rows


@pytest.mark.parametrize("phase", ["after_await", "publication"])
async def test_adaptive_verifier_source_drift_never_publishes_acceptance(monkeypatch, phase):
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.terminal_sources import LoadedTerminalSources
    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    original = LoadedTerminalSources.material
    after = 0
    def changed(loaded, request):
        nonlocal after
        material = original(loaded, request)
        if len(adapter.received) == 4:
            after += 1
            if phase == "after_await" or after == 2:
                return b"actual current material no longer matches"
        return material
    monkeypatch.setattr(LoadedTerminalSources, "material", changed)
    with pytest.raises(PersistenceError, match="source.*changed"):
        await store.run_pending("adaptive")
    history = await store.inspect("adaptive")
    assert history.completion is None and history.verification_result is not None
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_pending("adaptive")
    assert len(adapter.received) == 4 and "terminal_commands" not in storage.rows


@pytest.mark.parametrize("field", ["owner_id", "execution_id", "completion_sequence", "completion_hash"])
async def test_adaptive_terminal_selector_never_grants_authority(monkeypatch, field):
    from incident_platform.persistence.errors import PersistenceError
    service, request, history, storage, adapter = await terminal_setup(monkeypatch)
    changes = {"owner_id": "other", "execution_id": "other", "completion_sequence": 0,
        "completion_hash": history.execution.profile_hash}
    with pytest.raises(PersistenceError):
        await service.submit(request.model_copy(update={field: changes[field]}))
    assert "terminal_commands" not in storage.rows and len(adapter.received) == 4


@pytest.mark.parametrize("fault", ["actor", "request", "judgment", "missing_capture"])
async def test_adaptive_rehashed_verifier_tail_is_not_authority(monkeypatch, fault):
    from incident_platform.contracts.envelope import EnvelopeError
    from incident_platform.persistence.adaptive_records import AdaptiveEvent, VerificationObserved
    from incident_platform.persistence.records import storage_digest
    service, _request, _history, storage, adapter = await terminal_setup(monkeypatch)
    rows = [r for r in storage.rows["role_episode_events"] if r["execution_id"] == "adaptive"]
    previous = None
    for row in rows:
        event = AdaptiveEvent.model_validate_json(row["document"])
        changes = {}
        if isinstance(event.observation, VerificationObserved):
            observed = event.observation
            if fault == "missing_capture":
                changes["observation"] = observed.model_copy(update={"events": ()})
            elif fault == "judgment":
                changes["observation"] = observed.model_copy(update={"result": observed.result.model_copy(update={"completion_text": "{}"})})
            else:
                start, finish = observed.events
                if fault == "actor":
                    start = start.model_copy(update={"actor": start.actor.model_copy(update={"agent_id": "foreign"})})
                    finish = finish.model_copy(update={"actor": start.actor})
                else:
                    operation = start.details.operation
                    operation = operation.model_copy(update={"request": operation.request.model_copy(update={"call_id": "foreign"})})
                    start = start.model_copy(update={"details": start.details.model_copy(update={"operation": operation})})
                changes["observation"] = observed.model_copy(update={"events": (start, finish)})
        if previous is not None:
            changes["previous_hash"] = previous
        event = event.model_copy(update=changes)
        raw = exact_bytes(event)
        row.update(document=raw, storage_sha256=storage_digest(raw))
        previous = digest(raw)
    with pytest.raises((ValueError, PersistenceError, EnvelopeError)):
        await service.store.inspect("adaptive")
    assert len(adapter.received) == 4 and "terminal_commands" not in storage.rows


async def test_exhausted_planning_prefix_never_invokes_over_budget_verifier(monkeypatch):
    store, storage, adapter, _ = await verification_setup(monkeypatch, max_calls=3)
    history = await store.route("adaptive")
    assert history.stopped and history.events[-1].observation.action == "a7"
    assert history.verification is history.completion is None
    assert await store.run_pending("adaptive") == history
    assert len(adapter.received) == 3 and "terminal_commands" not in storage.rows


async def test_original_planning_candidate_is_not_rebound_after_another_source_episode(monkeypatch):
    store, _storage, adapter, selected = await verification_setup(monkeypatch)
    old = await store.inspect("adaptive")
    selected["action"] = "retrieve"
    await store.route("adaptive")
    current = await store.run_pending("adaptive")
    assert current.basis.state_version > old.basis.state_version
    selected["action"] = "verify"
    with pytest.raises(PersistenceError, match="original planning scope"):
        await store.route("adaptive")
    retained = await store.inspect("adaptive")
    assert retained == current and retained.verification is None
    assert all(request.context.role != "verification" for request in adapter.received)


async def test_adaptive_verifier_late_installation_drift_cannot_publish(monkeypatch):
    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    original = adapter.generate
    installed_profile = store.profile
    async def drift(request):
        result = await original(request)
        store.profile = store.profile.model_copy(update={"max_handler_calls": store.profile.max_handler_calls + 1})
        return result
    adapter.generate = drift
    with pytest.raises(PersistenceError, match="installation changed"):
        await store.run_pending("adaptive")
    store.profile = installed_profile
    history = await store.inspect("adaptive")
    assert history.completion is None
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_pending("adaptive")
    assert len(adapter.received) == 4 and "terminal_commands" not in storage.rows


async def test_single_owned_acceptance_attempt_blocks_concurrent_entry_before_assessment(monkeypatch):
    from incident_platform.persistence import adaptive_acceptance
    store, _storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    entered, release = asyncio.Event(), asyncio.Event()
    original = adaptive_acceptance.assess_common_output
    entries = 0
    async def held(*args, **kwargs):
        nonlocal entries
        entries += 1
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)
    monkeypatch.setattr(adaptive_acceptance, "assess_common_output", held)
    first = asyncio.create_task(store.run_pending("adaptive"))
    await asyncio.wait_for(entered.wait(), timeout=30)
    pending = await store.inspect("adaptive")
    assert pending.verification_started and pending.verification_request is None
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_pending("adaptive")
    assert entries == 1 and len(adapter.received) == 3
    release.set()
    completed = await first
    assert completed.completion.completed.decision is not None
    assert completed.completion.original_acceptance.result.outcome == "human_handoff"
    assert entries == 1 and len(adapter.received) == 4


async def test_lost_acceptance_start_ack_is_not_permission_to_redispatch(monkeypatch):
    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    append = store._append
    async def lose_start(connection, history, observation):
        result = await append(connection, history, observation)
        if observation.kind == "verification_started":
            storage.lost = True
        return result
    monkeypatch.setattr(store, "_append", lose_start)
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_pending("adaptive")
    monkeypatch.setattr(store, "_append", append)
    history = await store.inspect("adaptive")
    assert history.verification_started and history.verification_request is None
    assert history.completion is None and history.provider_calls == 3
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_pending("adaptive")
    with pytest.raises(CommitOutcomeUnknown):
        await store.resolve("adaptive")
    assert len(adapter.received) == 3
