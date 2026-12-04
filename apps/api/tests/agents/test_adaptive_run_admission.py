"""Actual scripted sources and port with transaction doubles; not PostgreSQL evidence."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from itertools import count
from types import SimpleNamespace

import pytest
from output_test_data import OutputTestData
from test_action_trace_runtime import new_session
from test_adaptive_router import facts, policy
from test_fixed_role_execution import reply
from test_role_archive_import import profile as neutral_profile
from test_role_tool_commands import sourceful_tools
from trace_test_data import trace_doc

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.agents.route_choices import ROUTE_HANDOFF
from incident_platform.agents.router import (
    ROUTE_FACT_FALSE,
    ROUTE_FACT_TRUE,
    ROUTE_FACT_UNKNOWN,
    RoutingFacts,
)
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.inference.fake import FakeInferenceAdapter
from incident_platform.output.acceptance import ACCEPTANCE_FAILED
from incident_platform.persistence.adaptive import adaptive_role_call as adaptive_child
from incident_platform.persistence.adaptive import adaptive_run_store as adaptive_store
from incident_platform.persistence.adaptive.adaptive_role_call import build_single_role_runner
from incident_platform.persistence.adaptive.adaptive_role_records import SingleRoleProfile
from incident_platform.persistence.adaptive.adaptive_run_records import (
    EPISODE_CANCELLED,
    EPISODE_FAILED,
    AdaptiveAdmissionProfile,
    replay_adaptive,
)
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.roles import role_tool_store
from incident_platform.persistence.roles.fixed_roles_shared_verifier import (
    build_neutral_role_runner,
)
from incident_platform.persistence.roles.role_execution_records import digest, role_record_id
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_producer import RoleEpisodeRunner
from incident_platform.state.model import IncidentState


async def installed(
    monkeypatch: pytest.MonkeyPatch,
    *,
    facts_from_state: Callable[[IncidentState], RoutingFacts] | None = None,
    max_calls: int = 8,
    max_handlers: int = 6,
) -> tuple[
    AdaptiveAdmissionStore,
    SimpleNamespace,
    OutputTestData,
    FakeInferenceAdapter,
    dict[str, RoleEpisodeRunner],
]:
    initial_run, storage, value, adapter = await sourceful_tools(monkeypatch, profile=neutral_profile(), producer_type=build_neutral_role_runner)
    storage.rows.clear()
    template = initial_run._store.profile
    run_limits = template.run_limits.model_copy(update={"max_agent_calls": max_calls, "max_retrievals": 3, "max_replans": 3})
    template = template.model_copy(update={"run_limits": run_limits, "acceptance": template.acceptance.model_copy(update={"policy": run_limits})})
    chosen = policy(max_agent_calls=max_calls, **template.role_execution.model_dump())
    profile = AdaptiveAdmissionProfile(schema_id=RoleRecordKind.ADAPTIVE_PROFILE,
        policy=chosen, episode=template, max_handler_calls=max_handlers)
    selected = SimpleNamespace(facts_from_state=facts_from_state or (lambda state: facts(state,
        retrieval_needed=ROUTE_FACT_TRUE if state.routing_metadata.retrieval_count == 0 else ROUTE_FACT_FALSE,
        handoff_required=ROUTE_FACT_FALSE if state.routing_metadata.retrieval_count == 0 else ROUTE_FACT_UNKNOWN)))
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
    from incident_platform.persistence.roles import role_tool_producer
    monkeypatch.setattr(role_tool_producer, "write_transaction", transaction)
    monkeypatch.setattr(adaptive_store, "_current", role_tool_store._current)
    monkeypatch.setattr(adaptive_store, "read_state_row", role_tool_store.read_state_row)
    monkeypatch.setattr(adaptive_store, "state_from_row", lambda value: value)
    monkeypatch.setattr(adaptive_store, "read_observation", role_tool_store.read_observation)
    monkeypatch.setattr(adaptive_child, "read_observation", role_tool_store.read_observation)
    children = {}
    sequence = count()
    def factory(child_profile: SingleRoleProfile) -> RoleEpisodeRunner:
        key = digest(write_model_json(child_profile)).value
        if key not in children:
            doc = trace_doc(sealed=False)
            doc.update(run_id=storage.state.run_id, incident_id=storage.state.incident_id,
                trace_id=role_record_id("adaptive-trace", child_profile.parent_decision_id, 0),
                limits=child_profile.trace_limits.model_dump(mode="json"))
            child = build_single_role_runner(initial_run._store.sources, service_id="episode-store",
                profile=child_profile, adapter=adapter, new_call_id=lambda: "adaptive-call-" + str(next(sequence)),
                clock=initial_run._store.clock, source_factory=initial_run._source_factory, trace=new_session(doc))
            monkeypatch.setattr(child._store._state, "_commit_on", initial_run._store._state._commit_on)
            monkeypatch.setattr(child._store._state, "_receipt", initial_run._store._state._receipt)
            children[key] = child
        return children[key]
    verifier_doc = trace_doc(sealed=False)
    verifier_doc.update(run_id=storage.state.run_id, incident_id=storage.state.incident_id, trace_id="parent-trace", limits=profile.episode.trace_limits.model_dump(mode="json"))
    store = AdaptiveAdmissionStore(initial_run._store.sources, service_id="episode-store", profile=profile,
        routing_rules=selected, children=factory, verifier_adapter=adapter, verifier_trace=new_session(verifier_doc), clock=initial_run._store.clock)
    monkeypatch.setattr(store._state, "_commit_on", initial_run._store._state._commit_on)
    monkeypatch.setattr(store._state, "_receipt", initial_run._store._state._receipt)
    await store.start("adaptive", storage.state.run_id, storage.state.incident_id, "parent-trace")
    return store, storage, value, adapter, children


async def test_adaptive_run_continues_after_a_saved_source_read(monkeypatch):
    store, storage, _value, adapter, children = await installed(monkeypatch)
    original = adapter.generate
    async def scripted(request):
        adapter._replies.append(reply(request, request_tool=not adapter.received))
        return await original(request)
    adapter.generate = scripted
    history = await store.route("adaptive")
    assert history.step_to_finish is not None and storage.state.routing_metadata.retrieval_count == 1
    assert len(storage.receipts) == 1
    with pytest.raises(CommitOutcomeUnknown):
        await store.route("adaptive")
    with pytest.raises(CommitOutcomeUnknown):
        await store.resolve("adaptive")
    completed = await store.run_reserved_step("adaptive")
    assert completed.step_to_finish is None and not completed.stopped
    assert completed.provider_calls == len(adapter.received) == 2
    assert completed.handler_calls == 1 and len(storage.sources) == 2
    assert storage.state.routing_metadata.retrieval_count == 1
    assert len(storage.receipts) == 2
    stopped = await store.route("adaptive")
    assert stopped.stopped and stopped.events[-1].observation.reason == "unknown"
    assert stopped.events[-1].observation.disposition == "handoff_proposal"
    assert await store.inspect("adaptive") == stopped
    assert await store.run_reserved_step("adaptive") == stopped
    assert len(adapter.received) == 2
    assert all(child._store.profile.schema_id == RoleRecordKind.CHILD_PROFILE for child in children.values())
    assert "decision_commands" not in storage.rows
    assert replay_adaptive(stopped.execution, stopped.events) == stopped


@pytest.mark.parametrize("changes", [{"handoff_required": ROUTE_FACT_UNKNOWN}, {"sources_exhausted": ROUTE_FACT_TRUE}, {}])
async def test_no_candidate_stop_never_creates_finish_or_provider_call(monkeypatch, changes):
    store, storage, _, adapter, children = await installed(monkeypatch, facts_from_state=lambda state: facts(state, **changes))
    history = await store.route("adaptive")
    assert history.stopped and history.step_to_finish is None
    assert not children and not adapter.received and not storage.receipts
    assert "decision_commands" not in storage.rows
    assert await store.route("adaptive") == history


@pytest.mark.parametrize("kind", ["mutation", "stale", "exception", "cancel"])
async def test_failed_routing_check_does_not_admit_run(monkeypatch, kind):
    def facts_from_state(state):
        if kind == "mutation":
            object.__setattr__(state.routing_metadata, "retrieval_count", 1)
        if kind == "exception":
            raise ValueError("synthetic failure")
        if kind == "cancel":
            raise asyncio.CancelledError()
        result = facts(state, retrieval_needed=ROUTE_FACT_TRUE)
        if kind == "stale":
            return result.model_copy(update={"basis": result.basis.model_copy(update={"state_version": 999})})
        return result
    store, storage, _, adapter, _ = await installed(monkeypatch, facts_from_state=facts_from_state)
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


@pytest.mark.parametrize("changes,counter", [({"new_evidence": ROUTE_FACT_TRUE}, None), ({"unchecked_conflict": ROUTE_FACT_TRUE}, None), ({"plan_current": ROUTE_FACT_FALSE}, None), ({"replan_needed": ROUTE_FACT_TRUE}, "replan")])
async def test_real_selected_role_completion_and_global_call_exhaustion(monkeypatch, changes, counter):
    store, storage, value, adapter, children = await installed(monkeypatch, max_calls=1, facts_from_state=lambda state: facts(state, **changes))
    await plain_reply(adapter, storage, value)
    history = await store.route("adaptive")
    assert bool(history.step_to_finish.counter_receipt_id) == (counter is not None)
    completed = await store.run_reserved_step("adaptive")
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
        await child.admit_next(history.step_to_finish.child_execution_id)


async def test_repeated_children_reserve_only_remaining_global_calls(monkeypatch):
    store, storage, value, adapter, children = await installed(monkeypatch, max_calls=2,
        facts_from_state=lambda state: facts(state, new_evidence=ROUTE_FACT_TRUE))
    await plain_reply(adapter, storage, value)
    for remaining in (2, 1):
        routed = await store.route("adaptive")
        assert routed.step_to_finish.remaining_calls == remaining
        await store.run_reserved_step("adaptive")
    stopped = await store.route("adaptive")
    assert stopped.stopped and stopped.provider_calls == 2 and stopped.steps == 2
    assert sorted(c._store.profile.run_limits.max_agent_calls for c in children.values()) == [1, 2]
    assert len(adapter.received) == 2


@pytest.mark.parametrize("limit_kind", ["calls", "handlers"])
async def test_tool_continuation_exhaustion_does_not_invent_an_extra_call(monkeypatch, limit_kind):
    store, storage, value, adapter, _ = await installed(monkeypatch,
        max_calls=1 if limit_kind == "calls" else 3, max_handlers=0 if limit_kind == "handlers" else 6)
    await plain_reply(adapter, storage, value, tool=True)
    await store.route("adaptive")
    failed = await store.run_reserved_step("adaptive")
    assert failed.stopped and failed.events[-1].observation.outcome == EPISODE_FAILED
    assert failed.provider_calls == 1 and len(adapter.received) == 1
    assert failed.handler_calls == (1 if limit_kind == "calls" else 0)
    assert await store.route("adaptive") == failed
    assert await store.run_reserved_step("adaptive") == failed


async def test_lost_admission_commit_recovers_original_without_double_counter(monkeypatch):
    store, storage, _, adapter, _ = await installed(monkeypatch)
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await store.route("adaptive")
    history = await store.inspect("adaptive")
    assert history.step_to_finish is not None and storage.state.routing_metadata.retrieval_count == 1
    with pytest.raises(CommitOutcomeUnknown):
        await store.route("adaptive")
    assert len(storage.receipts) == 1 and not adapter.received


async def test_restart_does_not_repeat_an_unconfirmed_model_call(monkeypatch):
    store, storage, _, adapter, _ = await installed(monkeypatch)
    entered = asyncio.Event()
    async def blocked(request):
        adapter.received.append(request)
        entered.set()
        await asyncio.Future()
    adapter.generate = blocked
    await store.route("adaptive")
    task = asyncio.create_task(store.run_reserved_step("adaptive"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    resolved = await store.resolve("adaptive")
    assert resolved.stopped and resolved.events[-1].observation.outcome == EPISODE_CANCELLED
    assert resolved.provider_calls == len(adapter.received) == 1
    assert await store.run_reserved_step("adaptive") == resolved
    assert storage.state.routing_metadata.retrieval_count == 1


@pytest.mark.parametrize("fault", ["different_service", "profile", "factory_mutation", "installation"])
async def test_child_installation_cannot_rebind_parent_selection(monkeypatch, fault):
    from incident_platform.persistence.errors import PersistenceError
    store, storage, _, adapter, _ = await installed(monkeypatch)
    original = store.children
    def changed(profile):
        child = original(profile)
        if fault == "different_service":
            child._store.service_id = "foreign"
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
        assert history.step_to_finish is not None
        assert history.step_to_finish.decision_id != "foreign"
    else:
        with pytest.raises((PersistenceError, ValueError)):
            await store.route("adaptive")
        assert not storage.receipts and not adapter.received


async def test_adaptive_run_rejects_rewritten_completion_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.adaptive.adaptive_run_records import AdaptiveEvent
    store, storage, value, adapter, _ = await installed(monkeypatch)
    await plain_reply(adapter, storage, value)
    await store.route("adaptive")
    completed = await store.run_reserved_step("adaptive")
    rows = [r for r in storage.rows["role_episode_events"] if r["execution_id"] == "adaptive"]
    last = AdaptiveEvent.model_validate_json(rows[-1]["document"])
    tampered = last.model_copy(update={"observation": last.observation.model_copy(update={"provider_calls": 0})})
    raw = write_model_json(tampered)
    rows[-1].update(document=raw, storage_sha256=hash_bytes(raw))
    with pytest.raises(PersistenceError) as error:
        await store.inspect("adaptive")
    assert error.value.code == "ADAPTIVE_COMPLETION"
    assert completed.provider_calls == len(adapter.received) == 1


async def verification_setup(monkeypatch, *, max_calls=8):
    from test_role_archive_import import neutral_reply

    from incident_platform.persistence.adaptive import (
        adaptive_run_acceptance as adaptive_acceptance,
    )
    from incident_platform.persistence.decisions import final_decision_sources
    from incident_platform.persistence.roles import role_episode_store
    selected = {"action": "retrieve"}
    def facts_from_state(state):
        action = selected["action"]
        return facts(state, retrieval_needed=ROUTE_FACT_TRUE if action == "retrieve" else ROUTE_FACT_FALSE,
            plan_current=ROUTE_FACT_FALSE if action == "plan" else ROUTE_FACT_TRUE, waiting_for_verification=ROUTE_FACT_TRUE if action == "verify" else ROUTE_FACT_FALSE)
    store, storage, _value, adapter, _children = await installed(monkeypatch, facts_from_state=facts_from_state, max_calls=max_calls)
    monkeypatch.setattr(adaptive_acceptance, "write_transaction", adaptive_store.write_transaction)
    for name in ("read_state_row", "state_from_row", "read_observation"):
        monkeypatch.setattr(final_decision_sources, name, getattr(role_tool_store, name))
    monkeypatch.setattr(final_decision_sources, "state_source_reader", role_episode_store.state_source_reader)
    original_transaction = adaptive_store.write_transaction
    @asynccontextmanager
    async def source_check_transaction(engine):
        async with original_transaction(engine) as connection:
            connection.engine = engine
            connection.in_transaction = lambda: True
            yield connection
    for module in (adaptive_store, adaptive_acceptance):
        monkeypatch.setattr(module, "write_transaction", source_check_transaction)
        if hasattr(module, "read_transaction"):
            monkeypatch.setattr(module, "read_transaction", source_check_transaction)
    original = adapter.generate
    async def scripted(request):
        adapter._replies.append(neutral_reply(request))
        return await original(request)
    adapter.generate = scripted
    await store.route("adaptive")
    await store.run_reserved_step("adaptive")
    selected["action"] = "plan"
    await store.route("adaptive")
    planning = await store.run_reserved_step("adaptive")
    assert planning.provider_calls == 3
    selected["action"] = "verify"
    return store, storage, adapter, selected


async def test_adaptive_plan_checks_sources_once_before_handoff(monkeypatch):
    store, storage, adapter, selected = await verification_setup(monkeypatch)
    admitted = await store.route("adaptive")
    assert admitted.verification is not None and admitted.provider_calls == 3
    original_basis = admitted.basis
    completed = await store.run_reserved_step("adaptive")
    assert completed.completion.completed.acceptance.outcome == HUMAN_HANDOFF
    assert completed.completion.completed.decision is not None
    assert completed.completion.original_acceptance.result.verification is not None
    assert completed.completion.original_acceptance.result.restored().outcome == HUMAN_HANDOFF
    assert completed.provider_calls == len(adapter.received) == 4
    assert completed.basis == original_basis
    assert len(adapter.received[-1].messages) == 2
    assert adapter.received[-1].context.role == ROLE_VERIFICATION
    assert len(completed.verification_result.events) == 2
    selected["action"] = "finish"
    final = await store.route("adaptive")
    assert final.events[-1].observation.disposition == "finish_candidate"
    assert await store.inspect("adaptive") == final
    assert len(adapter.received) == 4
    assert "decision_commands" not in storage.rows  # CAS adapter is a separate explicit call.


async def finish_setup(monkeypatch):
    from incident_platform.persistence.adaptive import adaptive_run_finish as adaptive_finish
    from incident_platform.persistence.adaptive.adaptive_run_finish import (
        AdaptiveFinishStore,
    )
    from incident_platform.persistence.adaptive.adaptive_workflow_records import (
        AdaptiveFinishRequest,
    )
    from incident_platform.persistence.decisions import final_decision_commands
    store, storage, adapter, selected = await verification_setup(monkeypatch)
    await store.route("adaptive")
    await store.run_reserved_step("adaptive")
    selected["action"] = "finish"
    history = await store.route("adaptive")
    for module in (adaptive_finish, final_decision_commands):
        monkeypatch.setattr(module, "write_transaction", adaptive_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", adaptive_store.read_transaction)
    monkeypatch.setattr(final_decision_commands, "_current", role_tool_store._current)
    service = AdaptiveFinishStore(store, clock=store.clock)
    request = AdaptiveFinishRequest(schema_id="adaptive_finish_request",
        service_id=store.service_id, execution_id="adaptive", completion_sequence=len(history.events)-1,
        completion_hash=history.last_hash)
    return service, request, history, storage, adapter


async def test_actual_adaptive_finish_cas_and_historical_recovery(monkeypatch):
    from incident_platform.state.final_state import IncidentDecisionState
    service, request, history, storage, adapter = await finish_setup(monkeypatch)
    result = await service.submit(request)
    assert result.disposition == DECISION_COMMITTED
    assert isinstance(storage.state, IncidentDecisionState)
    assert storage.state.active_basis == history.basis
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["decision_outbox"]) == 1
    async def no_current_permission(*args, **kwargs):
        raise ValueError("current grant revoked after historical commit")
    monkeypatch.setattr(service.store.sources, "load_verified_view_on", no_current_permission)
    from incident_platform.persistence.adaptive.adaptive_run_finish import AdaptiveFinishStore
    previous = service.store
    restarted_trace = trace_doc(sealed=False)
    restarted_trace.update(run_id=history.basis.run_id, incident_id=history.basis.incident_id,
        trace_id=history.execution.trace_id, limits=previous.profile.episode.trace_limits.model_dump(mode="json"))
    restarted = AdaptiveAdmissionStore(previous.sources, service_id=previous.service_id, profile=previous.profile,
        routing_rules=previous.routing_rules, children=previous.children, verifier_adapter=previous.verifier_adapter,
        verifier_trace=new_session(restarted_trace), clock=previous.clock)
    # The test store keeps the saved counters when the workflow restarts.
    monkeypatch.setattr(restarted._state, "_receipt", previous._state._receipt)
    service = AdaptiveFinishStore(restarted, clock=previous.clock)
    assert await service.submit(request) == result
    assert await service.outcome(request) == result
    assert len(adapter.received) == 4


@pytest.mark.parametrize("stage", ["preparation", "finishing"])
async def test_adaptive_finish_unknown_commit_recovers_without_call(monkeypatch, stage):
    service, request, history, storage, adapter = await finish_setup(monkeypatch)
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
    assert result.disposition == DECISION_COMMITTED
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["decision_outbox"]) == 1
    assert len(adapter.received) == 4


@pytest.mark.parametrize("fault", ["provider", "malformed", "cancel"])
async def test_actual_adaptive_verifier_failure_or_cancellation_never_redispatches(monkeypatch, fault):
    from incident_platform.inference.fake import FakeReply
    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    original = adapter.generate
    async def failing(request):
        if request.context.role == ROLE_VERIFICATION:
            adapter._replies.append(FakeReply(hang=True) if fault == "cancel" else
                FakeReply(error=RuntimeError("synthetic-private-error")) if fault == "provider" else FakeReply(completion_text="not-json"))
            # Bypass the successful test data script, not the actual inference port.
            return await type(adapter).generate(adapter, request)
        return await original(request)
    adapter.generate = failing
    if fault == "cancel":
        task = asyncio.create_task(store.run_reserved_step("adaptive"))
        await asyncio.wait_for(adapter.call_started(3).wait(), timeout=30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
    else:
        result = await store.run_reserved_step("adaptive")
        assert result.completion.completed.acceptance.outcome == ACCEPTANCE_FAILED
        assert result.completion.completed.decision is None
        assert result.completion.original_acceptance.result.verification is None
        assert (await store.inspect("adaptive")).completion.original_acceptance == result.completion.original_acceptance
        assert "synthetic-private-error" not in result.completion.model_dump_json()
    history = await store.inspect("adaptive")
    assert history.completion is None or history.completion.completed.decision is None
    try:
        await store.run_reserved_step("adaptive")
    except CommitOutcomeUnknown:
        pass
    assert len(adapter.received) == 4
    assert "decision_commands" not in storage.rows


@pytest.mark.parametrize("phase", ["after_await", "publication"])
async def test_adaptive_verifier_source_drift_never_publishes_acceptance(monkeypatch, phase):
    from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources
    from incident_platform.persistence.errors import PersistenceError
    store, storage, adapter, _ = await verification_setup(monkeypatch)
    await store.route("adaptive")
    original = LoadedDecisionSources.material
    after = 0
    def changed(loaded, request):
        nonlocal after
        material = original(loaded, request)
        if len(adapter.received) == 4:
            after += 1
            if phase == "after_await" or after == 2:
                return b"actual current material no longer matches"
        return material
    monkeypatch.setattr(LoadedDecisionSources, "material", changed)
    with pytest.raises(PersistenceError, match="source.*changed"):
        await store.run_reserved_step("adaptive")
    history = await store.inspect("adaptive")
    assert history.completion is None and history.verification_result is not None
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_reserved_step("adaptive")
    assert len(adapter.received) == 4 and "decision_commands" not in storage.rows


@pytest.mark.parametrize("field", ["service_id", "execution_id", "completion_sequence", "completion_hash"])
async def test_adaptive_decision_selector_never_grants_authority(monkeypatch, field):
    from incident_platform.persistence.errors import PersistenceError
    service, request, history, storage, adapter = await finish_setup(monkeypatch)
    changes = {"service_id": "other", "execution_id": "other", "completion_sequence": 0,
        "completion_hash": history.execution.profile_hash}
    with pytest.raises(PersistenceError):
        await service.submit(request.model_copy(update={field: changes[field]}))
    assert "decision_commands" not in storage.rows and len(adapter.received) == 4


@pytest.mark.parametrize("fault", ["actor", "request", "claim check", "missing_trace_events"])
async def test_adaptive_rehashed_verifier_tail_is_not_authority(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.contracts.envelope import EnvelopeError
    from incident_platform.persistence.adaptive.adaptive_run_records import (
        AdaptiveEvent,
        VerificationObserved,
    )
    service, _request, _history, storage, adapter = await finish_setup(monkeypatch)
    rows = [r for r in storage.rows["role_episode_events"] if r["execution_id"] == "adaptive"]
    previous = None
    for row in rows:
        event = AdaptiveEvent.model_validate_json(row["document"])
        changes = {}
        if isinstance(event.observation, VerificationObserved):
            observed = event.observation
            if fault == "missing_trace_events":
                changes["observation"] = observed.model_copy(update={"events": ()})
            elif fault == "claim check":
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
        raw = write_model_json(event)
        row.update(document=raw, storage_sha256=hash_bytes(raw))
        previous = digest(raw)
    with pytest.raises((ValueError, PersistenceError, EnvelopeError)):
        await service.store.inspect("adaptive")
    assert len(adapter.received) == 4 and "decision_commands" not in storage.rows


async def test_exhausted_planning_prefix_never_invokes_over_budget_verifier(monkeypatch):
    store, storage, adapter, _ = await verification_setup(monkeypatch, max_calls=3)
    history = await store.route("adaptive")
    assert history.stopped and history.events[-1].observation.action == ROUTE_HANDOFF
    assert history.verification is history.completion is None
    assert await store.run_reserved_step("adaptive") == history
    assert len(adapter.received) == 3 and "decision_commands" not in storage.rows


async def test_original_planning_candidate_is_not_rebound_after_another_source_episode(monkeypatch):
    store, _storage, adapter, selected = await verification_setup(monkeypatch)
    old = await store.inspect("adaptive")
    selected["action"] = "retrieve"
    await store.route("adaptive")
    current = await store.run_reserved_step("adaptive")
    assert current.basis.state_version > old.basis.state_version
    selected["action"] = "verify"
    with pytest.raises(PersistenceError, match="original planning scope"):
        await store.route("adaptive")
    saved = await store.inspect("adaptive")
    assert saved == current and saved.verification is None
    assert all(request.context.role != ROLE_VERIFICATION for request in adapter.received)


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
        await store.run_reserved_step("adaptive")
    store.profile = installed_profile
    history = await store.inspect("adaptive")
    assert history.completion is None
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_reserved_step("adaptive")
    assert len(adapter.received) == 4 and "decision_commands" not in storage.rows


async def test_second_verifier_waits_for_the_first_to_finish(monkeypatch):
    from incident_platform.persistence.adaptive import (
        adaptive_run_acceptance as adaptive_acceptance,
    )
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
    first = asyncio.create_task(store.run_reserved_step("adaptive"))
    await asyncio.wait_for(entered.wait(), timeout=30)
    started_verification = await store.inspect("adaptive")
    assert started_verification.verification_started and started_verification.verification_request is None
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_reserved_step("adaptive")
    assert entries == 1 and len(adapter.received) == 3
    release.set()
    completed = await first
    assert completed.completion.completed.decision is not None
    assert completed.completion.original_acceptance.result.outcome == HUMAN_HANDOFF
    assert entries == 1 and len(adapter.received) == 4


async def test_lost_verification_start_reply_does_not_allow_another_model_call(monkeypatch):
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
        await store.run_reserved_step("adaptive")
    monkeypatch.setattr(store, "_append", append)
    history = await store.inspect("adaptive")
    assert history.verification_started and history.verification_request is None
    assert history.completion is None and history.provider_calls == 3
    with pytest.raises(CommitOutcomeUnknown):
        await store.run_reserved_step("adaptive")
    with pytest.raises(CommitOutcomeUnknown):
        await store.resolve("adaptive")
    assert len(adapter.received) == 3
