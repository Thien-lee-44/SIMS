"""Actual scripted ports with explicit transaction/ledger unit doubles; not PostgreSQL evidence."""

import json
from copy import deepcopy
from itertools import count

import pytest
from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.agents.role_settings import get_role_settings
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import CALL_CANCELLED, CALL_PROVIDER_ERROR, SourceToolKind
from incident_platform.persistence.errors import (
    ROLE_CALL_NOT_READY,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.roles import (
    role_episode_store,
    role_tool_producer,
    role_tool_store,
)
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_producer import RoleEpisodeRunner
from incident_platform.persistence.roles.role_tool_records import ToolEpisodeProfile, tool_roles
from incident_platform.tools.source_settings import state_source_profile
from incident_platform.tools.source_updates import SOURCE_UPDATE_COMPLETED
from incident_platform.tools.state_source_tools import StateToolSources
from sop_evaluation_test_setup import setup
from test_action_trace_runtime import new_session
from test_fixed_workflow import response
from test_role_sessions import episode_profile, installed
from trace_test_data import trace_doc


def tool_profile(value=None):
    value, old = episode_profile(value)
    _, _, selection = setup(state=value.state)
    return value, ToolEpisodeProfile(
        schema_id=RoleRecordKind.TOOL_PROFILE,
        profile_id="synthetic-role-tools",
        model=old.model, settings=old.settings,
        limits=old.limits, timeout_ms=old.timeout_ms, roles=tuple(get_role_settings(r) for r in tool_roles()),
        source_profile=state_source_profile({"synthetic-sop": selection}, {}),
        source_material_policy=old.resources.source_material_policy,
        role_execution=old.role_execution.model_copy(update={"max_tool_rounds": 2}), run_limits=old.run_limits,
        tool_limits=old.resources.tool_limits, tool_policy=old.resources.tool_policy,
        tool_timeout_ms=old.resources.tool_timeout_ms, trace_limits=old.resources.trace_limits,
        max_tools_per_call=1,
    )


async def installed_tools(monkeypatch, *, profile=None, producer_type=RoleEpisodeRunner):
    old, storage, value, _ = await installed(monkeypatch)
    value, default = tool_profile(value)
    profile = profile or default
    adapter = FakeInferenceAdapter([])
    document = trace_doc(sealed=False)
    document.update(run_id=storage.state.run_id, incident_id=storage.state.incident_id,
                    trace_id="trace", limits=profile.trace_limits.model_dump(mode="json"))
    trace = new_session(document)
    calls = count()

    async def sources(connection, state, contexts):
        reader, _, inp = setup(state=state.model_dump(mode="json"))
        return StateToolSources(reader, {"synthetic-sop": inp}, None, {}, lambda value: None)

    producer = producer_type(old._store.sources, service_id="episode-store", profile=profile,
        adapter=adapter, new_call_id=lambda: "tool-call-" + str(next(calls)),
        clock=lambda: "2026-01-01T00:00:00.000000Z", source_factory=sources, trace=trace)
    storage.rows.clear()
    for module in (role_tool_store, role_tool_producer):
        monkeypatch.setattr(module, "write_transaction", role_episode_store.write_transaction)
    for module in (role_tool_store, role_tool_producer):
        monkeypatch.setattr(module, "read_transaction", role_episode_store.read_transaction)
    monkeypatch.setattr(role_tool_store, "_current", role_episode_store._current)
    monkeypatch.setattr(role_tool_store, "association_row", role_episode_store.association_row)
    monkeypatch.setattr(producer._store._state, "_commit_on", old._store._state._commit_on)
    monkeypatch.setattr(producer._store._state, "_receipt", old._store._state._receipt)
    monkeypatch.setattr(producer._store, "session", old._store.session)
    await producer.start("execution", storage.state.run_id, storage.state.incident_id, "trace")
    return producer, storage, value, adapter


async def test_unfinished_role_tool_profile_keeps_real_call_and_episode_counts(monkeypatch):
    producer, storage, value, adapter = await installed_tools(monkeypatch)
    for ordinal in range(4):
        await producer.admit_next("execution")
        current = deepcopy(value)
        current.state = storage.state.model_dump(mode="json")
        adapter._replies.append(FakeReply(completion_text=json.dumps(response(ordinal, current))))
        actual = await producer.invoke("execution")
        assert actual.status == SOURCE_UPDATE_COMPLETED
        await producer.consume("execution", actual.call_id, f"consume-{ordinal}")
    history = await producer.inspect("execution")
    assert history.provider_calls == 4 and history.handler_calls == history.tool_attempts == 0
    assert storage.state.routing_metadata.retrieval_count == 1
    assert storage.state.routing_metadata.replan_count == 0
    assert len(producer._trace.read_trace().events) == 8
    from incident_platform.state.transition import SUPPORTED_OPEN_INCIDENT_CHANGE_RULES

    assert all(
        json.loads(request.messages[1].content)["supported_change_rules"]
        == sorted(SUPPORTED_OPEN_INCIDENT_CHANGE_RULES)
        for request in adapter.received
    )
    assert all(not request.allowed_tools for request in adapter.received[:2])
    assert all(len(request.allowed_tools) == 3 for request in adapter.received[2:])
    with pytest.raises(PersistenceError, match="All scheduled role steps have finished"):
        await producer.admit_next("execution")


async def sourceful_tools(monkeypatch, *, profile=None, producer_type=RoleEpisodeRunner):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    import rfc8785
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.persistence.observation_records import SourceObservationReceipt
    from incident_platform.sop.evaluator import evaluate_sop
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.transition import apply_state_delta
    from sop_evaluation_test_setup import History

    async def installed_sources(connection, state, contexts):
        return await sources(connection, state, contexts)

    def construct(*args, **kwargs):
        # Install the test source reader before construction. New
        # producers must not require post-construction dependency substitution.
        kwargs["source_factory"] = installed_sources
        return producer_type(*args, **kwargs)

    producer, storage, value, adapter = await installed_tools(monkeypatch, profile=profile, producer_type=construct)
    storage.sources = {}
    storage.audits = {}
    initial = storage.state
    original_transaction = role_tool_store.write_transaction
    original_commit = producer._store._state._commit_on

    @asynccontextmanager
    async def transaction(engine):
        previous = {key: type(value).model_validate(value.model_dump(mode="json"))
                    for key, value in storage.audits.items()}
        try:
            async with original_transaction(engine) as connection:
                yield connection
        except CommitOutcomeUnknown:
            raise
        except BaseException:
            storage.audits = previous
            raise

    async def commit(connection, before, delta, receipt_id, transition, audit_matches):
        async def checked(conn, current):
            after, audit = await transition(conn, current)
            if audit is not None:
                storage.audits[receipt_id] = audit
            return after, audit
        return await original_commit(connection, before, delta, receipt_id, checked, audit_matches)

    def reader_for(state):
        reader, _, inp = setup(state=state.model_dump(mode="json"))
        from incident_platform.sop.evaluation_model import SopEvaluation
        reader.history = History(tuple(a for a in storage.audits.values() if isinstance(a, SopEvaluation)))
        reader._evidence = dict(reader.records)
        return reader, inp

    async def sources(connection, state, contexts):
        reader, inp = reader_for(state)
        return StateToolSources(reader, {"synthetic-sop": inp}, None, {}, lambda value: None)

    async def known(connection, identity):
        return storage.sources.get(identity)

    async def read(connection, state, *args):
        return reader_for(state)[0]

    async def view(connection, ids, basis, *, position):
        assert ids and len(set(ids)) == len(ids)
        if position == "current":
            assert basis == bind_incident_state(storage.state)
        selected = [storage.sources[identity] for identity in ids]
        assert all(receipt.basis == basis for receipt in selected)
        class SelectedSourceReader:
            def load(self, reference):
                return next((receipt.artifact.model_dump_json().encode() for receipt in selected
                             if receipt.reference == reference), None)
        return SimpleNamespace(sop_reader=reader_for(await version(connection, basis))[0], evaluation_reader=SelectedSourceReader(), context_service=None)

    async def observe(receipt_id, native_id, inp):
        assert not storage.inside  # Real source production is outside the command transaction.
        assert inp.state == bind_incident_state(storage.state)
        reader, _ = reader_for(storage.state)
        artifact = evaluate_sop(native_id, inp, saved_state=storage.state, source_reader=reader)
        _, reference, basis = artifact_identity(artifact)
        receipt = SourceObservationReceipt(receipt_id, basis, reference, artifact, rfc8785.dumps({
            "operation": CHECK_SOP, "evaluation_id": native_id, "input": inp.model_dump(mode="json"),
            "resolver_id": reader.resolver_id, "source_rules": reader.source_rules,
        }))
        assert receipt_id not in storage.sources
        storage.sources[receipt_id] = receipt
        return receipt

    async def version(connection, basis):
        state = initial
        for receipt in storage.receipts.values():
            if state.state_version == basis.state_version:
                break
            state = apply_state_delta(state, receipt.delta)
        assert bind_incident_state(state) == basis
        return state

    async def audit(connection, receipt):
        return storage.audits.get(receipt.receipt_id)

    for module in (role_tool_store, role_tool_producer):
        monkeypatch.setattr(module, "write_transaction", transaction)
        monkeypatch.setattr(module, "read_observation", known)
    monkeypatch.setattr(role_tool_store, "read_transaction", transaction)
    monkeypatch.setattr(role_tool_store, "read_state_row", version)
    monkeypatch.setattr(role_tool_store, "state_from_row", lambda state: state)
    monkeypatch.setattr(role_tool_store, "association_row", audit)
    monkeypatch.setattr(role_tool_store, "association_from_row", lambda row: row)
    monkeypatch.setattr(role_episode_store, "state_source_reader", read)
    monkeypatch.setattr(role_episode_store, "read_observation", known)
    producer._store.sources._resolver = object()
    producer._store.sources.load_verified_view_on = view
    producer._store.sources.observe_sop = observe
    monkeypatch.setattr(producer._store._state, "_commit_on", commit)
    monkeypatch.setattr(producer._store, "session", role_tool_store.RoleToolStore.session.__get__(producer._store))
    return producer, storage, value, adapter


async def enter_retrieval(producer, storage, value, adapter):
    for ordinal in range(2):
        await producer.admit_next("execution")
        adapter._replies.append(FakeReply(completion_text=json.dumps(response(ordinal, value))))
        actual = await producer.invoke("execution")
        await producer.consume("execution", actual.call_id, f"consume-{ordinal}")
    await producer.admit_next("execution")


async def test_actual_source_tool_changes_then_noops_within_one_episode(monkeypatch):
    from incident_platform.inference.model import SourceToolKind, ToolRequest

    producer, storage, value, adapter = await sourceful_tools(monkeypatch)
    await enter_retrieval(producer, storage, value, adapter)
    admission_version = storage.state.state_version
    for changes_state in (True, False):
        current = deepcopy(value)
        current.state = storage.state.model_dump(mode="json")
        adapter._replies.append(FakeReply(completion_text=json.dumps(response(2, current)),
            tool_requests=(ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
            arguments_json='{"resource_id":"synthetic-sop"}'),)))
        call = await producer.invoke("execution")
        observed = await producer.execute_tool("execution", call.call_id)
        assert observed.tool_observed.status == "succeeded"
        committed = await producer.commit_tool("execution", call.call_id)
        assert (committed.tool_committed.state_receipt_id is not None) == changes_state
        refreshed = await producer.refresh("execution", call.call_id)
        assert refreshed.tool_refreshed is not None
        assert storage.state.routing_metadata.retrieval_count == 1
    assert storage.state.state_version == admission_version + 1
    assert len(storage.sources) == 3  # Two real handlers; one explicit new-basis refresh.
    assert refreshed.provider_calls == 4 and refreshed.handler_calls == refreshed.tool_attempts == 2
    current = deepcopy(value)
    current.state = storage.state.model_dump(mode="json")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(2, current))))
    actual = await producer.invoke("execution")
    with pytest.raises(PersistenceError, match="original saved role call"):
        await producer.consume("execution", "another-call", "consume-retrieval")
    completed = await producer.consume("execution", actual.call_id, "consume-retrieval")
    assert len(adapter.received) == 5
    # A continuation cannot discard its actual current source receipts, nor can a
    # no-op on the same basis substitute an earlier observation for this result.
    last_reserved = max(i for i, event in enumerate(completed.events)
                        if event.observation.kind == "call_reserved")
    reject_changed_progress(completed, last_reserved, source_receipt_ids=())
    noop_refresh = max(i for i, event in enumerate(completed.events)
                       if event.observation.kind == "source_tool_refreshed")
    original = completed.events[noop_refresh].observation
    refresh_receipt_id = refreshed.tool_reserved.observation_receipt_id
    reject_changed_progress(completed, noop_refresh,
                            receipt_ids=tuple(identity for identity in original.receipt_ids if identity != refresh_receipt_id))
    retrieval_admission = next(i for i, event in enumerate(completed.events)
                              if event.observation.kind == "episode_admitted" and event.observation.ordinal == 2)
    admitted = completed.events[retrieval_admission].observation
    reject_changed_progress(completed, retrieval_admission,
                            after=admitted.after.model_copy(update={"state_version": admitted.after.state_version + 1}))


async def selected_tool(monkeypatch):
    from incident_platform.inference.model import ToolRequest

    producer, storage, value, adapter = await sourceful_tools(monkeypatch)
    await enter_retrieval(producer, storage, value, adapter)
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{"resource_id":"synthetic-sop"}'),)))
    call = await producer.invoke("execution")
    return producer, storage, value, adapter, call


@pytest.mark.parametrize("phase", ["call_reservation", "call_result"])
async def test_uncertain_provider_phase_never_redispatches(monkeypatch, phase):
    producer, storage, value, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(0, value))))
    original = adapter.generate

    async def generate(request):
        result = await original(request)
        storage.lost = True
        return result

    if phase == "call_result":
        monkeypatch.setattr(adapter, "generate", generate)
    else:
        storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await producer.invoke("execution")
    history = await producer.inspect("execution")
    assert history.reservation is not None
    assert (history.result is not None) == (phase == "call_result")
    count = len(adapter.received)
    with pytest.raises(PersistenceError) as rejected:
        await producer.invoke("execution")
    assert rejected.value.code == ROLE_CALL_NOT_READY
    assert len(adapter.received) == count == int(phase == "call_result")


@pytest.mark.parametrize("phase", ["tool_reservation", "tool_result", "command", "refresh_reservation", "refresh_production", "refresh_completion"])
async def test_uncertain_tool_commit_recovers_only_saved_receipts(monkeypatch, phase):
    producer, storage, _, adapter, call = await selected_tool(monkeypatch)
    original = producer._store.sources.observe_sop

    async def uncertain_observe(*args):
        receipt = await original(*args)
        if phase == "refresh_production":
            raise CommitOutcomeUnknown()
        storage.lost = True
        return receipt

    if phase == "tool_reservation":
        storage.lost = True
        with pytest.raises(CommitOutcomeUnknown):
            await producer.execute_tool("execution", call.call_id)
        with pytest.raises(PersistenceError) as rejected:
            await producer.execute_tool("execution", call.call_id)
        assert rejected.value.code == "TOOL_REQUEST_REQUIRED"
        assert not storage.sources
        return
    if phase == "tool_result":
        monkeypatch.setattr(producer._store.sources, "observe_sop", uncertain_observe)
        with pytest.raises(CommitOutcomeUnknown):
            await producer.execute_tool("execution", call.call_id)
        assert (await producer.inspect("execution")).tool_observed.status == "succeeded"
        monkeypatch.setattr(producer._store.sources, "observe_sop", original)
    else:
        await producer.execute_tool("execution", call.call_id)
    with pytest.raises(PersistenceError) as rejected:
        await producer.execute_tool("execution", call.call_id)
    assert rejected.value.code == "TOOL_REQUEST_REQUIRED"
    if phase == "command":
        storage.lost = True
        with pytest.raises(CommitOutcomeUnknown):
            await producer.commit_tool("execution", call.call_id)
    committed = await producer.commit_tool("execution", call.call_id)
    assert committed.tool_committed.after == committed.basis
    source_count = len(storage.sources)
    if phase == "refresh_reservation":
        storage.lost = True
        with pytest.raises(CommitOutcomeUnknown):
            await producer.refresh("execution", call.call_id)
        with pytest.raises(CommitOutcomeUnknown):
            await producer.refresh("execution", call.call_id)
        assert len(storage.sources) == source_count
        return
    if phase in ("refresh_production", "refresh_completion"):
        monkeypatch.setattr(producer._store.sources, "observe_sop", uncertain_observe)
        with pytest.raises(CommitOutcomeUnknown):
            await producer.refresh("execution", call.call_id)
        monkeypatch.setattr(producer._store.sources, "observe_sop", original)
    final = await producer.refresh("execution", call.call_id)
    assert final.tool_refreshed is not None
    assert final.provider_calls == 3 and final.handler_calls == 1
    assert storage.state.routing_metadata.retrieval_count == 1
    assert len(storage.sources) == 2 and len(adapter.received) == 3


@pytest.mark.parametrize("method", ["execute_tool", "commit_tool", "refresh"])
async def test_original_tool_selector_cannot_act_on_another_call(monkeypatch, method):
    producer, storage, _, _, _ = await selected_tool(monkeypatch)
    before = deepcopy(storage.rows)
    with pytest.raises(PersistenceError):
        await getattr(producer, method)("execution", "not-original")
    assert storage.rows == before and not storage.sources


@pytest.mark.parametrize("fault", ["error", "timeout", "cancelled"])
async def test_real_handler_failure_keeps_admission_and_stops_continuation(monkeypatch, fault):
    import asyncio

    producer, storage, _, adapter, call = await selected_tool(monkeypatch)
    entered = asyncio.Event()
    deadlines = []
    original_timeout = asyncio.timeout

    def timeout(seconds):
        assert seconds == producer._store.profile.tool_timeout_ms / 1000
        value = original_timeout(seconds)
        deadlines.append(value)
        return value

    if fault == "timeout":
        monkeypatch.setattr(asyncio, "timeout", timeout)

    async def failed(*args):
        entered.set()
        if fault == "error":
            raise RuntimeError("secret dependency error")
        await asyncio.Event().wait()

    monkeypatch.setattr(producer._store.sources, "observe_sop", failed)
    if fault in ("cancelled", "timeout"):
        task = asyncio.create_task(producer.execute_tool("execution", call.call_id))
        await entered.wait()
        if fault == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert len(deadlines) == 1
            deadlines[0].reschedule(asyncio.get_running_loop().time())
            await task
    else:
        await producer.execute_tool("execution", call.call_id)
    history = await producer.inspect("execution")
    assert history.tool_observed.status == ("error" if fault == "error" else fault)
    assert history.handler_calls == 1 and history.tool_attempts == 1
    assert "secret" not in history.tool_observed.model_dump_json()
    for method in (producer.commit_tool, producer.refresh):
        with pytest.raises(PersistenceError):
            await method("execution", call.call_id)
    with pytest.raises(PersistenceError):
        await producer.invoke("execution")
    assert storage.state.routing_metadata.retrieval_count == 1
    assert len(adapter.received) == 3 and not storage.sources


async def test_restart_keeps_completed_trace_events_and_continues_once(monkeypatch):
    producer, storage, value, adapter, call = await selected_tool(monkeypatch)
    await producer.execute_tool("execution", call.call_id)
    await producer.commit_tool("execution", call.call_id)
    await producer.refresh("execution", call.call_id)
    original_events = producer._trace.read_trace().events
    document = producer._trace.read_trace().model_dump(mode="json")
    document.update(events=[], trace_status="open")
    producer._trace = new_session(document, identifiers=(f"restart-{i}" for i in count()))
    current = deepcopy(value)
    current.state = storage.state.model_dump(mode="json")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(2, current))))
    result = await producer.invoke("execution")
    await producer.consume("execution", result.call_id, "after-restart")
    assert producer._trace.read_trace().events[:len(original_events)] == original_events
    assert len(adapter.received) == 4
    assert (await producer.inspect("execution")).handler_calls == 1


@pytest.mark.parametrize("fault", ["not_empty", "unfinished", "wrong_scope", "duplicate", "unsupported"])
async def test_trace_prefix_restore_is_closed_and_never_creates_active_handles(fault):
    from incident_platform.tracing.errors import TraceValidationError
    from test_action_trace_runtime import begin, finish

    original = new_session()
    handle = begin(original)
    if fault != "unfinished":
        finish(original, handle)
    events = original.read_trace().events
    target = new_session()
    if fault == "not_empty":
        begin(target)
    elif fault == "wrong_scope":
        events = (events[0].model_copy(update={"run_id": "other"}), *events[1:])
    elif fault == "duplicate":
        events = (*events, *events)
    elif fault == "unsupported":
        events = (events[0].model_copy(update={"phase": "unknown"}), *events[1:])
    before = target.read_trace()
    with pytest.raises(TraceValidationError):
        target.restore_completed_prefix(events)
    assert target.read_trace() == before


async def test_loading_a_closed_trace_keeps_events_and_limits():
    from test_action_trace_runtime import begin, finish

    original = new_session()
    handle = begin(original)
    finish(original, handle)
    events = original.read_trace().events
    target = new_session(identifiers=(f"restored-{i}" for i in count()))
    target.restore_completed_prefix(events)
    assert target.read_trace().events == events
    handle = begin(target, "role_action")
    finish(target, handle, "role_action")
    assert target.seal().events[:2] == events


@pytest.mark.parametrize("fault", ["unknown_resource", "two_tools", "mixed_proposal", "wrong_role", "wrong_basis"])
async def test_selected_tool_cannot_escape_actual_call_scope(monkeypatch, fault):
    from incident_platform.inference.model import ToolRequest
    from test_role_sessions import hypothesis

    producer, storage, value, adapter = await sourceful_tools(monkeypatch)
    await enter_retrieval(producer, storage, value, adapter)
    resource = "unknown" if fault == "unknown_resource" else "synthetic-sop"
    request = ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
                          arguments_json=json.dumps({"resource_id": resource}))
    content = None
    if fault in ("mixed_proposal", "wrong_role", "wrong_basis"):
        current = deepcopy(value)
        current.state = storage.state.model_dump(mode="json")
        document = response(2, current)
        if fault == "mixed_proposal":
            document["proposals"] = [hypothesis(current).model_dump(mode="json")]
        elif fault == "wrong_role":
            document["role_id"] = "planning"
        else:
            document["basis"]["state_version"] += 1
        content = json.dumps(document)
    adapter._replies.append(FakeReply(completion_text=content,
                                    tool_requests=(request, request) if fault == "two_tools" else (request,)))
    call = await producer.invoke("execution")
    if fault == "unknown_resource":
        history = await producer.execute_tool("execution", call.call_id)
        assert history.tool_observed.status == "rejected"
        assert not history.tool_observed.handler_invoked
        assert history.handler_calls == 0 and history.tool_attempts == 1
    else:
        with pytest.raises(PersistenceError):
            await producer.execute_tool("execution", call.call_id)
    assert not storage.sources and storage.state.routing_metadata.retrieval_count == 1


async def test_roles_without_source_permission_cannot_dispatch_requested_source(monkeypatch):
    from incident_platform.inference.model import ToolRequest

    producer, storage, _, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{"resource_id":"synthetic-sop"}'),)))
    call = await producer.invoke("execution")
    assert call.status == "rejected" and call.adapter_invoked
    with pytest.raises(PersistenceError):
        await producer.execute_tool("execution", call.call_id)
    assert storage.state.routing_metadata.retrieval_count == 0


@pytest.mark.parametrize("fault", ["profile", "selection", "current_state"])
async def test_awaited_source_selection_drift_rejects_before_model_effect(monkeypatch, fault):
    producer, storage, _, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    original = producer._source_factory

    async def changed(connection, state, contexts):
        selected = await original(connection, state, contexts)
        if fault == "profile":
            producer._store.profile = producer._store.profile.model_copy(update={"profile_id": "changed"})
        elif fault == "selection":
            selected.evaluations.clear()
        else:
            from incident_platform.state.transition import apply_state_delta
            from test_role_sessions import hypothesis
            changed_data = deepcopy(tool_profile()[0])
            changed_data.state = storage.state.model_dump(mode="json")
            storage.state = apply_state_delta(storage.state, hypothesis(changed_data).delta)
        return selected

    monkeypatch.setattr(producer, "_source_factory", changed)
    with pytest.raises(PersistenceError):
        await producer.invoke("execution")
    assert not adapter.received
    assert all(json.loads(row["document"])["observation"]["kind"] != "call_reserved"
               for row in storage.rows.get("role_episode_events", []))


async def test_failed_trace_finish_keeps_real_call_but_cannot_authorize_commands(monkeypatch):
    producer, _, value, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(0, value))))

    def failed(*args, **kwargs):
        raise ValueError("synthetic trace recorder failure")

    monkeypatch.setattr(producer._trace, "finish", failed)
    with pytest.raises(ValueError, match="trace recorder"):
        await producer.invoke("execution")
    history = await producer.inspect("execution")
    assert history.result.result.adapter_invoked and len(history.result.events) == 1
    with pytest.raises(PersistenceError, match="unfinished call cannot approve a proposal"):
        await producer.consume("execution", history.result.result.call_id, "cannot-consume")
    assert len(adapter.received) == 1


@pytest.mark.parametrize("fault", ["wrong_basis", "wrong_role", "output", "counter"])
async def test_actual_response_keeps_its_starting_state_and_does_not_end_the_run(monkeypatch, fault):
    from test_role_sessions import hypothesis

    producer, storage, value, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    document = response(0, value)
    if fault == "wrong_basis":
        document["basis"]["state_version"] += 1
    elif fault == "wrong_role":
        document["role_id"] = "planning"
    elif fault == "output":
        document.update(role_id=ROLE_PLANNING, output=value.output)
    else:
        candidate = hypothesis(value).model_dump(mode="json")
        candidate["delta"]["changes"] = [{"op": "increment_routing_counter", "counter": "retrieval"}]
        document["proposals"] = [candidate]
    adapter._replies.append(FakeReply(completion_text=json.dumps(document)))
    call = await producer.invoke("execution")
    with pytest.raises(PersistenceError):
        await producer.consume("execution", call.call_id, "consume")
    assert not storage.receipts


@pytest.mark.parametrize("phase", ["precommit", "final"])
async def test_source_withdrawal_rolls_back_command_but_not_actual_handler(monkeypatch, phase):
    producer, storage, _, _, call = await selected_tool(monkeypatch)
    await producer.execute_tool("execution", call.call_id)
    before = storage.state
    original = producer._store.sources.load_verified_view_on
    visits = 0

    async def changed(*args, **kwargs):
        nonlocal visits
        visits += 1
        if visits == (1 if phase == "precommit" else 3):
            raise ValueError("synthetic current source withdrawal")
        return await original(*args, **kwargs)

    monkeypatch.setattr(producer._store.sources, "load_verified_view_on", changed)
    with pytest.raises(ValueError, match="withdrawal"):
        await producer.commit_tool("execution", call.call_id)
    assert storage.state == before and not storage.audits
    assert (await producer.inspect("execution")).tool_observed.handler_invoked
    assert len(storage.sources) == 1


@pytest.mark.parametrize("fault", ["roles", "inference_timeout", "tool_timeout", "old_version", "extra"])
def test_new_permission_keeps_limits_from_the_selected_source(fault):
    from incident_platform.persistence.roles.role_episode_records import EpisodeProfile
    from pydantic import ValidationError

    _, profile = tool_profile()
    document = profile.model_dump(mode="json")
    with pytest.raises(ValidationError):
        EpisodeProfile.model_validate(document)
    if fault == "roles":
        document["roles"][2]["allowed_tools"] = []
    elif fault == "inference_timeout":
        document["timeout_ms"] = profile.limits.max_timeout_ms + 1
    elif fault == "tool_timeout":
        document["tool_timeout_ms"] = profile.tool_limits.max_timeout_ms + 1
    elif fault == "old_version":
        document["schema_version"] = "unexpected_format"
    else:
        document["accepted"] = True
    with pytest.raises(ValidationError):
        ToolEpisodeProfile.model_validate(document)


@pytest.mark.parametrize("fault", ["missing", "service", "index", "bytes", "event_index", "sequence"])
async def test_inspection_uses_saved_tool_history_before_accepting_the_id(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from incident_platform.common.content_hash import hash_bytes

    producer, storage, _, _ = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    header = storage.rows["role_episode_executions"][0]
    event = storage.rows["role_episode_events"][0]
    if fault == "missing":
        storage.rows["role_episode_executions"].clear()
    elif fault == "service":
        producer._store.service_id = "other-run-store"
    elif fault == "index":
        header["state_version"] += 1
    elif fault == "bytes":
        header["document"] += b" "
    elif fault == "event_index":
        event["sequence"] += 1
    else:
        document = json.loads(event["document"])
        document["sequence"] += 1
        from incident_platform.common.json_bytes import write_model_json
        from incident_platform.persistence.roles.role_tool_records import ToolEpisodeEvent
        event["document"] = write_model_json(ToolEpisodeEvent.model_validate(document))
        event["storage_sha256"] = hash_bytes(event["document"])
        event["sequence"] += 1
    with pytest.raises(PersistenceError):
        await producer.inspect("execution")


@pytest.mark.parametrize("fault", ["rounds", "providers"])
async def test_actual_call_budget_blocks_next_dispatch_before_provider(monkeypatch, fault):
    _, profile = tool_profile()
    document = profile.model_dump(mode="json")
    if fault == "providers":
        document["run_limits"]["max_agent_calls"] = 3
    else:
        document["role_execution"]["max_rounds_per_role"] = 1
    producer, storage, value, adapter = await sourceful_tools(monkeypatch, profile=ToolEpisodeProfile.model_validate(document))
    await enter_retrieval(producer, storage, value, adapter)
    from incident_platform.inference.model import ToolRequest
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{ "resource_id": "synthetic-sop" }'),)))
    call = await producer.invoke("execution")
    await producer.execute_tool("execution", call.call_id)
    await producer.commit_tool("execution", call.call_id)
    await producer.refresh("execution", call.call_id)
    with pytest.raises(PersistenceError):
        await producer.invoke("execution")
    assert len(adapter.received) == 3
    assert storage.state.routing_metadata.retrieval_count == 1


async def sourceful_dt_tools(monkeypatch):
    import rfc8785
    from incident_platform.digital_twin.context_model import DtContext
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.persistence.observation_records import SourceObservationReceipt
    from incident_platform.state.binding import bind_incident_state
    from test_digital_twin_context import _environment

    value, profile = tool_profile()
    environment = _environment(state=bind_incident_state(value.state))
    _, _, selection = setup(state=value.state)
    profile = profile.model_copy(update={"source_profile": state_source_profile(
        {"synthetic-sop": selection}, {"synthetic-dt": environment.query})})
    producer, storage, value, adapter = await sourceful_tools(monkeypatch, profile=profile)
    original_factory = producer._source_factory
    original_view = producer._store.sources.load_verified_view_on
    environments = {}

    def current_environment(state):
        version = state.state_version
        if version not in environments:
            env = _environment(state=bind_incident_state(state))
            env.sources.state = state
            from incident_platform.digital_twin.context_service import ContextService
            env.service = ContextService(sources=env.sources, policy=env.policy,
                clock=lambda: "2026-10-24T03:00:10.000Z",
                new_context_id=lambda: f"context-{version}-{len(storage.sources)}")
            environments[version] = env
        return environments[version]

    async def selectors(connection, state, contexts):
        selected = await original_factory(connection, state, contexts)
        query = current_environment(state).query
        return StateToolSources(selected.reader, selected.evaluations, None,
                                {"synthetic-dt": query}, lambda value: None)

    async def view(connection, ids, basis, *, position):
        value = await original_view(connection, ids, basis, position=position)
        env = environments[basis.state_version]
        for identity in ids:
            receipt = storage.sources[identity]
            if isinstance(receipt.artifact, DtContext):
                env.service.check_current_context(receipt.reference)
        value.context_service = env.service
        return value

    async def observe(receipt_id, query):
        assert not storage.inside
        env = current_environment(storage.state)
        artifact = env.service.retrieve(query)
        env.sources.save_context(artifact)
        _, reference, basis = artifact_identity(artifact)
        receipt = SourceObservationReceipt(receipt_id, basis, reference, artifact,
            rfc8785.dumps({"operation": READ_DIGITAL_TWIN, "query": query.model_dump(mode="json")}))
        storage.sources[receipt_id] = receipt
        return receipt

    producer._source_factory = selectors
    producer._store.sources.observe_dt = observe
    monkeypatch.setattr(producer._store.sources, "load_verified_view_on", view)
    return producer, storage, value, adapter, environments


@pytest.mark.parametrize("fault", [None, "current_permission", "building_map"])
async def test_actual_dt_source_command_rechecks_independent_material_and_refreshes_once(monkeypatch, fault):
    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.inference.model import ToolRequest

    producer, storage, value, adapter, environments = await sourceful_dt_tools(monkeypatch)
    await enter_retrieval(producer, storage, value, adapter)
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=DIGITAL_TWIN_SOURCE_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{"resource_id":"synthetic-dt"}'),)))
    call = await producer.invoke("execution")
    observed = await producer.execute_tool("execution", call.call_id)
    assert observed.tool_observed.status == "succeeded"
    before = storage.state
    env = environments[before.state_version]
    if fault == "current_permission":
        env.policy.current_denied = True
    elif fault == "building_map":
        env.sources.map_document = None
    if fault:
        with pytest.raises(DtContextValidationError):
            await producer.commit_tool("execution", call.call_id)
        assert storage.state == before and len(storage.sources) == 1
        return
    committed = await producer.commit_tool("execution", call.call_id)
    final = await producer.refresh("execution", call.call_id)
    assert final.refresh_observed.observation.artifact.query.state == committed.basis
    assert final.tool_observed.result.artifact.query.state != committed.basis
    assert final.handler_calls == 1 and len(storage.sources) == 2
    assert storage.state.routing_metadata.retrieval_count == 1
    assert storage.state.digital_twin_context_refs


@pytest.mark.parametrize("fault", [
    "admission_order", "admission_counter", "admission_basis", "nonretrieval_state",
    "call_without_admission", "call_scope", "call_source", "call_duplicate_source",
    "result_without_reservation", "result_scope", "tool_without_result", "tool_ids",
    "tool_call", "tool_trace", "tool_observation_without_reservation", "command_call",
    "command_without_tool", "refresh_call", "refresh_resource", "refresh_basis",
    "refresh_observation_identity", "refresh_without_request", "refreshed_duplicate",
    "refreshed_stale", "refreshed_without_command", "consumption_without_call",
    "consumption_call", "consumption_after", "response_without_call",
])
async def test_run_history_rejects_changed_step_records(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from incident_platform.common.json_bytes import write_model_json
    from incident_platform.persistence.roles.role_execution_records import digest
    from incident_platform.persistence.roles.role_tool_history import replay_tool_episodes
    from incident_platform.persistence.roles.role_tool_records import ToolEpisodeEvent

    producer, _, _, _, call = await selected_tool(monkeypatch)
    await producer.execute_tool("execution", call.call_id)
    await producer.commit_tool("execution", call.call_id)
    complete = await producer.refresh("execution", call.call_id)
    events = list(complete.events)
    kind = {
        "admission": "episode_admitted", "nonretrieval": "episode_admitted",
        "call": "call_reserved", "result": "call_observed", "tool": "source_tool_reserved",
        "command": "source_tool_committed", "refresh": "source_refresh_reserved",
        "refreshed": "source_tool_refreshed", "consumption": "response_consumed",
    }.get(fault.split("_")[0])
    if fault == "response_without_call":
        with pytest.raises(PersistenceError):
            replay_tool_episodes(complete.execution, ()).response()
        return
    if fault in ("tool_trace", "tool_observation_without_reservation"):
        kind = "source_tool_observed"
    if fault in ("refresh_observation_identity", "refresh_without_request"):
        kind = "source_refresh_observed"
    selected = next(i for i, event in enumerate(events) if event.observation.kind == kind)
    event = events[selected]
    observed = event.observation
    changes = {}
    if fault in ("call_without_admission", "result_without_reservation", "tool_without_result",
                 "tool_observation_without_reservation", "command_without_tool", "refresh_without_request",
                 "refreshed_without_command", "consumption_without_call"):
        events = []
        selected = 0
    elif fault == "admission_order":
        changes["ordinal"] = 1
    elif fault == "admission_counter":
        changes["counter_receipt_id"] = "unexpected"
    elif fault in ("admission_basis", "refresh_basis"):
        if fault == "admission_basis":
            changes["before"] = observed.before.model_copy(update={"state_version": 999})
        else:
            changes["request"] = observed.request.model_copy(update={"input": observed.request.input.model_copy(
                update={"state": observed.request.input.state.model_copy(update={"state_version": 999})})})
    elif fault == "nonretrieval_state":
        changes["after"] = observed.after.model_copy(update={"state_version": 999})
    elif fault == "call_scope":
        changes["request"] = observed.request.model_copy(update={"context": observed.request.context.model_copy(update={"trace_id": "other"})})
    elif fault == "call_source":
        changes["source_profile"] = observed.source_profile.model_copy(update={"sop": ()})
    elif fault == "call_duplicate_source":
        changes["source_receipt_ids"] = ("same", "same")
    elif fault == "result_scope":
        changes["result"] = observed.result.model_copy(update={"call_id": "other"})
    elif fault == "tool_ids":
        changes["command_id"] = observed.observation_receipt_id
    elif fault in ("tool_call", "command_call", "refresh_call", "consumption_call"):
        changes["call_id"] = "other"
    elif fault == "tool_trace":
        changes["events"] = ()
    elif fault == "refresh_resource":
        changes["resource_id"] = "other"
    elif fault == "refresh_observation_identity":
        changes["receipt_id"] = "other"
    elif fault == "refreshed_duplicate":
        changes["receipt_ids"] = (*observed.receipt_ids, *observed.receipt_ids)
    elif fault == "refreshed_stale":
        changes["receipt_ids"] = (complete.tool_reserved.observation_receipt_id,)
    elif fault == "consumption_after":
        changes["after"] = observed.after.model_copy(update={"state_version": 999})
    prefix = tuple(events[:selected])
    previous = digest(write_model_json(prefix[-1] if prefix else complete.execution))
    changed = ToolEpisodeEvent.model_validate(event.model_copy(update={
        "sequence": len(prefix), "previous_hash": previous,
        "observation": observed.model_copy(update=changes),
    }).model_dump(mode="json"))
    with pytest.raises(PersistenceError):
        replay_tool_episodes(complete.execution, (*prefix, changed))


@pytest.mark.parametrize("fault", [None, "stale_second", "missing_receipt", "foreign_audit", "final_basis"])
async def test_whole_original_response_is_atomic_and_recovery_resolves_actual_receipts(monkeypatch, fault):
    from dataclasses import replace

    from incident_platform.state.transition import StateTransitionError
    from test_role_sessions import hypothesis

    producer, storage, value, adapter = await installed_tools(monkeypatch)
    first = hypothesis(value, "one")
    later = deepcopy(value)
    if fault != "stale_second":
        later.state["state_version"] += 1
    second = hypothesis(later, "two")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(0, value,
        proposals=[first.model_dump(mode="json"), second.model_dump(mode="json")]))))
    await producer.admit_next("execution")
    call = await producer.invoke("execution")
    before = storage.state
    if fault == "stale_second":
        with pytest.raises((PersistenceError, StateTransitionError, ValueError)):
            await producer.consume("execution", call.call_id, "consume")
        assert storage.state == before and not storage.receipts
        return
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await producer.consume("execution", call.call_id, "consume")
    history = await producer.consume("execution", call.call_id, "consume")
    assert len(history.consumption.proposal_receipt_ids) == 2
    assert tuple(r.delta for r in storage.receipts.values()) == (first.delta, second.delta)
    with pytest.raises(PersistenceError):
        await producer.consume("execution", call.call_id, "different-command")
    if fault == "missing_receipt":
        storage.receipts.clear()
    elif fault == "foreign_audit":
        async def audit(*args):
            return {"not": "a domain audit"}
        monkeypatch.setattr(role_tool_store, "association_row", audit)
    elif fault == "final_basis":
        identity = history.consumption.proposal_receipt_ids[-1]
        receipt = storage.receipts[identity]
        storage.receipts[identity] = replace(receipt,
            after=receipt.after.model_copy(update={"state_hash": receipt.before.state_hash}))
    if fault:
        with pytest.raises(PersistenceError):
            await producer.inspect("execution")
    assert len(adapter.received) == 1


@pytest.mark.parametrize("phase", ["reservation", "precommand", "publication"])
async def test_source_material_drift_rolls_back_only_unpublished_commands(monkeypatch, phase):
    producer, storage, value, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(0, value))))
    if phase != "reservation":
        call = await producer.invoke("execution")
    original = producer._store.material
    visits = 0

    async def changed(*args, **kwargs):
        nonlocal visits
        session, material, artifacts = await original(*args, **kwargs)
        visits += 1
        if visits == (1 if phase == "precommand" else 2):
            material = material.model_copy(update={"policy": material.policy.model_copy(update={"max_contexts": 99})})
        return session, material, artifacts

    monkeypatch.setattr(producer._store, "material", changed)
    with pytest.raises(PersistenceError):
        if phase == "reservation":
            await producer.invoke("execution")
        else:
            await producer.consume("execution", call.call_id, "consume")
    assert not storage.receipts
    assert len(adapter.received) == (0 if phase == "reservation" else 1)
    assert (await producer.inspect("execution")).consumption is None


@pytest.mark.parametrize("fault", ["error", "cancelled", "cancelled_unknown"])
async def test_actual_failed_provider_observation_never_authorizes_response_or_redispatch(monkeypatch, fault):
    import asyncio

    producer, storage, _, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(error=ValueError("secret-provider-text")) if fault == "error"
                            else FakeReply(hang=True))
    if fault == "error":
        await producer.invoke("execution")
    else:
        task = asyncio.create_task(producer.invoke("execution"))
        await adapter.call_started(0).wait()
        if fault == "cancelled_unknown":
            storage.lost = True
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    history = await producer.inspect("execution")
    assert history.result.result.status == (CALL_PROVIDER_ERROR if fault == "error" else CALL_CANCELLED)
    assert history.provider_calls == 1 and "secret-provider-text" not in history.result.model_dump_json()
    with pytest.raises(PersistenceError):
        await producer.consume("execution", history.result.result.call_id, "consume")
    with pytest.raises(PersistenceError):
        await producer.invoke("execution")
    assert not storage.receipts and len(adapter.received) == 1


@pytest.mark.parametrize("fault", ["hash", "no_result", "handler", "error_code", "failed_code", "noop_basis", "transition", "refresh_family"])
async def test_source_operation_records_cannot_claim_incompatible_success_or_transition(monkeypatch, fault):
    from incident_platform.persistence.roles.role_tool_records import (
        SourceRefreshReserved,
        SourceToolCommitted,
        SourceToolObserved,
        ToolEpisodeExecution,
    )
    from pydantic import ValidationError

    producer, _, _, _, call = await selected_tool(monkeypatch)
    await producer.execute_tool("execution", call.call_id)
    await producer.commit_tool("execution", call.call_id)
    complete = await producer.refresh("execution", call.call_id)
    if fault == "hash":
        model, document = ToolEpisodeExecution, complete.execution.model_dump(mode="json")
        document["profile_hash"]["value"] = "0" * 64
    elif fault in ("noop_basis", "transition"):
        model, document = SourceToolCommitted, complete.tool_committed.model_dump(mode="json")
        if fault == "noop_basis":
            document["state_receipt_id"] = None
        else:
            document["after"]["state_version"] += 1
    elif fault == "refresh_family":
        model, document = SourceRefreshReserved, complete.refresh_reservation.model_dump(mode="json")
        document["operation"] = READ_DIGITAL_TWIN
    else:
        model, document = SourceToolObserved, complete.tool_observed.model_dump(mode="json")
        if fault == "no_result":
            document["result"] = None
        elif fault == "handler":
            document["handler_invoked"] = False
        elif fault == "error_code":
            document["error_code"] = "UNEXPECTED"
        else:
            document.update(status="error", result=None, error_code=None)
    with pytest.raises(ValidationError):
        model.model_validate(document)


async def test_source_refresh_requires_a_record_for_the_new_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.common.json_bytes import write_model_json
    from incident_platform.persistence.roles.role_execution_records import digest
    from incident_platform.persistence.roles.role_tool_history import replay_tool_episodes
    from incident_platform.persistence.roles.role_tool_records import ToolEpisodeEvent

    producer, _, _, _, call = await selected_tool(monkeypatch)
    await producer.execute_tool("execution", call.call_id)
    committed = await producer.commit_tool("execution", call.call_id)
    refreshed = await producer.refresh("execution", call.call_id)
    observed = refreshed.events[-1].observation
    forged_progress = ToolEpisodeEvent(schema_id=RoleRecordKind.TOOL_STEP,
        execution_id="execution", sequence=len(committed.events), previous_hash=digest(write_model_json(committed.events[-1])),
        observation=observed)
    with pytest.raises(PersistenceError):
        replay_tool_episodes(committed.execution, (*committed.events, forged_progress))


@pytest.mark.parametrize("fault", ["trace_limits", "provider", "trace_scope", "existing_trace"])
async def test_installed_observer_provider_and_original_scope_are_checked(monkeypatch, fault):
    producer, _, value, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    if fault == "provider":
        producer._adapter = FakeInferenceAdapter([], provider="other")
    else:
        document = producer._trace.read_trace().model_dump(mode="json")
        if fault == "trace_limits":
            document["limits"]["max_events"] += 2
        elif fault == "trace_scope":
            document["trace_id"] = "other"
        producer._trace = new_session(document)
        if fault == "existing_trace":
            from test_action_trace_runtime import begin, finish
            handle = begin(producer._trace)
            finish(producer._trace, handle)
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(0, value))))
    with pytest.raises(PersistenceError):
        await producer.invoke("execution")
    assert not adapter.received


@pytest.mark.parametrize("fault", ["start_same", "start_conflict", "initial_counter", "model_call_limit", "retrieval_limit", "already_admitted"])
async def test_start_and_admission_keep_the_installed_run_limits(monkeypatch, fault):
    _, profile = tool_profile()
    if fault in ("model_call_limit", "retrieval_limit"):
        values = profile.model_dump(mode="json")
        values["run_limits"]["max_agent_calls" if fault == "model_call_limit" else "max_retrievals"] = (1 if fault == "model_call_limit" else 0)
        profile = ToolEpisodeProfile.model_validate(values)
    producer, storage, value, adapter = await installed_tools(monkeypatch, profile=profile)
    if fault == "start_same":
        assert await producer.start("execution", storage.state.run_id, storage.state.incident_id, "trace") == await producer.inspect("execution")
    elif fault == "start_conflict":
        with pytest.raises(PersistenceError):
            await producer.start("execution", storage.state.run_id, storage.state.incident_id, "other")
    elif fault == "initial_counter":
        from incident_platform.state.transition import apply_state_delta
        from incident_state_test_data import delta
        storage.state = apply_state_delta(storage.state, delta(storage.state.state_version,
            [{"op": "increment_routing_counter", "counter": "retrieval"}]))
        storage.rows["role_episode_executions"].clear()
        with pytest.raises(PersistenceError):
            await producer.start("other", storage.state.run_id, storage.state.incident_id, "trace")
    elif fault == "already_admitted":
        first = await producer.admit_next("execution")
        assert await producer.admit_next("execution") == first
    else:
        for ordinal in range(1 if fault == "model_call_limit" else 2):
            await producer.admit_next("execution")
            adapter._replies.append(FakeReply(completion_text=json.dumps(response(ordinal, value))))
            call = await producer.invoke("execution")
            await producer.consume("execution", call.call_id, f"consume-{ordinal}")
        with pytest.raises(PersistenceError):
            await producer.admit_next("execution")


@pytest.mark.parametrize("fault", ["missing_production", "different_production", "missing_admission", "missing_command", "missing_audit", "wrong_audit"])
async def test_role_recovery_requires_original_source_and_state_write_records(monkeypatch, fault):
    from dataclasses import replace

    producer, storage, _, _, call = await selected_tool(monkeypatch)
    await producer.execute_tool("execution", call.call_id)
    committed = await producer.commit_tool("execution", call.call_id)
    production_id = committed.tool_reserved.observation_receipt_id
    if fault == "missing_production":
        storage.sources.pop(production_id)
    elif fault == "different_production":
        receipt = storage.sources[production_id]
        artifact = receipt.artifact.model_copy(update={"evaluation_id": "another-evaluation"})
        storage.sources[production_id] = replace(receipt, artifact=artifact)
    elif fault == "missing_admission":
        storage.receipts.pop(committed.admissions[-1].counter_receipt_id)
    elif fault == "missing_command":
        storage.receipts.pop(committed.tool_committed.state_receipt_id)
    elif fault == "missing_audit":
        storage.audits.clear()
    else:
        identity = committed.tool_committed.state_receipt_id
        storage.audits[identity] = storage.audits[identity].model_copy(update={"evaluation_id": "other-audit"})
    with pytest.raises(PersistenceError):
        await producer.inspect("execution")


@pytest.mark.parametrize("fault", ["phase", "missing", "basis", "artifact", "request"])
async def test_refresh_recovery_rejects_a_result_outside_the_saved_source_read(monkeypatch, fault):
    from dataclasses import replace

    from incident_platform.persistence.roles.role_tool_history import replay_tool_episodes

    producer, storage, _, _, call = await selected_tool(monkeypatch)
    await producer.execute_tool("execution", call.call_id)
    await producer.commit_tool("execution", call.call_id)
    complete = await producer.refresh("execution", call.call_id)
    observed = complete.refresh_observed
    index = next(i for i, e in enumerate(complete.events) if e.observation.kind == "source_refresh_observed")
    unfinished_tool_history = replay_tool_episodes(complete.execution, complete.events[:index])
    receipt = storage.sources[observed.receipt_id]
    if fault == "phase":
        unfinished_tool_history = replay_tool_episodes(complete.execution, ())
    elif fault == "missing":
        storage.sources.pop(observed.receipt_id)
    elif fault == "basis":
        storage.sources[observed.receipt_id] = replace(receipt, basis=complete.execution.initial_basis)
    elif fault == "artifact":
        storage.sources[observed.receipt_id] = replace(receipt,
            artifact=receipt.artifact.model_copy(update={"evaluation_id": "other"}))
    else:
        document = json.loads(receipt.request_document)
        document["evaluation_id"] = "other"
        storage.sources[observed.receipt_id] = replace(receipt, request_document=json.dumps(document).encode())
    async with role_tool_store.write_transaction(producer._store.sources.engine) as connection:
        with pytest.raises(PersistenceError):
            await producer._store.refreshed_production(connection, unfinished_tool_history, observed)


async def test_missing_information_tool_keeps_the_same_retrieval_count(monkeypatch):
    from incident_platform.inference.model import ToolRequest

    producer, storage, value, adapter = await sourceful_tools(monkeypatch)
    await enter_retrieval(producer, storage, value, adapter)
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=SOP_MISSING_FACTS_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{"resource_id":"synthetic-sop"}'),)))
    call = await producer.invoke("execution")
    await producer.execute_tool("execution", call.call_id)
    await producer.commit_tool("execution", call.call_id)
    final = await producer.refresh("execution", call.call_id)
    assert final.tool_observed.result.operation == "sop_missing"
    assert final.handler_calls == 1 and storage.state.routing_metadata.retrieval_count == 1


@pytest.mark.parametrize("fault", ["phase", "action", "scope", "result"])
async def test_saved_call_requires_original_scope_and_result(monkeypatch, fault):
    from incident_platform.persistence.roles.role_tool_history import call_record_complete

    producer, _, value, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(0, value))))
    await producer.invoke("execution")
    history = await producer.inspect("execution")
    original = history.result
    first, last = original.events
    if fault == "phase":
        events = (last, first)
    elif fault == "action":
        events = (first, last.model_copy(update={"action_id": "other"}))
    elif fault == "scope":
        events = (first.model_copy(update={"run_id": "other"}), last)
    else:
        events = (first, last.model_copy(update={"details": last.details.model_copy(update={"status": "error"})}))
    assert not call_record_complete(history.reservation, original.model_copy(update={"events": events}))
    assert call_record_complete(history.reservation, original)


def reject_changed_progress(history, index, **changes):
    from incident_platform.persistence.roles.role_tool_history import replay_tool_episodes

    event = history.events[index]
    changed = event.model_copy(update={"observation": event.observation.model_copy(update=changes)})
    with pytest.raises(PersistenceError):
        replay_tool_episodes(history.execution, (*history.events[:index], changed))


async def test_same_profile_source_selector_cannot_rebind_to_another_active_basis(monkeypatch):
    producer, _, _, adapter = await installed_tools(monkeypatch)
    await producer.admit_next("execution")
    original = producer._source_factory

    async def stale(connection, state, contexts):
        selected = await original(connection, state, contexts)
        inp = selected.evaluations["synthetic-sop"]
        selected.evaluations["synthetic-sop"] = inp.model_copy(update={
            "state": inp.state.model_copy(update={"state_version": inp.state.state_version + 1})})
        return selected

    monkeypatch.setattr(producer, "_source_factory", stale)
    with pytest.raises(PersistenceError, match="selector is not current"):
        await producer.invoke("execution")
    assert not adapter.received
    assert (await producer.inspect("execution")).reservation is None
