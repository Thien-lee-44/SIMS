"""Check how PostgreSQL saves tool calls, source reads and uncertain writes."""

import json
from copy import deepcopy
from itertools import count

import pytest
from sop_evaluation_test_setup import setup
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_storage_test_data import saved_state_bytes
from test_action_trace_runtime import new_session
from test_associations import register_record
from test_fixed_workflow import response
from test_role_tool_commands import tool_profile
from trace_test_data import trace_doc

from incident_platform.contracts.source_operations import DIGITAL_TWIN_SOURCE_TOOL, SOP_CHECK_TOOL
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import SourceToolKind, ToolRequest
from incident_platform.persistence.associations import SopResolverIdentity, sop_sources
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.role_tool_producer import RoleEpisodeRunner
from incident_platform.state.loader import parse_incident_state
from incident_platform.tools.state_source_tools import StateToolSources


async def installed(store, *, with_dt=False, producer_type=RoleEpisodeRunner, profile_factory=tool_profile):
    value, profile = profile_factory()
    for raw in value.sources.records.values():
        await register_record(store, strict_json_loads(raw))
    await store.register_source("role-tools-sop", next(iter(value.sources.sops.values())))
    state = parse_incident_state(value.state)
    await store.register_incident(saved_state_bytes(state, "role-tools-initial", None))
    dependencies = None
    if with_dt:
        from test_digital_twin_context import _environment

        from incident_platform.persistence.associations import (
            DtVerificationDependencies,
        )
        from incident_platform.persistence.records import document_bytes
        from incident_platform.state.binding import bind_incident_state
        from incident_platform.tools.source_settings import (
            state_source_profile,
        )

        environment = _environment(state=bind_incident_state(state))
        await store.register_source("role-tools-dt", document_bytes(environment.building_map))
        context_ids = count()

        class ExactTestPolicy:
            denied = False

            def authorize(self, query):
                expected = _environment(state=query.state)
                return None if self.denied or query != expected.query else expected.policy.access

            def resolve_recorded_permission(self, identity, query):
                expected = _environment(state=query.state)
                access = expected.policy.recorded
                return access if query == expected.query and access.identity == identity else None

        dependencies = DtVerificationDependencies(environment.sources, ExactTestPolicy(),
            lambda: "2026-10-24T03:00:10.000Z", lambda: f"actual-role-context-{next(context_ids)}")
        _, _, selection = setup(state=value.state)
        profile = profile.model_copy(update={"source_profile": state_source_profile(
            {"synthetic-sop": selection}, {"synthetic-dt": environment.query})})
    source_services = SourceObservationStore(store.engine, sop_resolver=SopResolverIdentity(
        value.sources.resolver_id, value.sources.source_rules), dt_verification=dependencies)
    adapter = FakeInferenceAdapter([])

    async def selection(connection, current, contexts):
        assert connection.engine is store.engine and connection.in_transaction()
        _, _, inp = setup(state=current.model_dump(mode="json"))
        reader = await sop_sources(connection, current, inp, source_services._resolver)
        queries = {}
        if with_dt:
            from test_digital_twin_context import _environment

            from incident_platform.state.binding import bind_incident_state

            queries = {"synthetic-dt": _environment(state=bind_incident_state(current)).query}
        return StateToolSources(reader, {"synthetic-sop": inp}, None, queries, lambda value: None)

    def producer(prefix):
        document = trace_doc(sealed=False)
        document.update(run_id=state.run_id, incident_id=state.incident_id, trace_id="trace",
                        limits=profile.trace_limits.model_dump(mode="json"))
        calls = count()
        return producer_type(source_services, service_id="role-tool-store", profile=profile, adapter=adapter,
            new_call_id=lambda: prefix + str(next(calls)), clock=lambda: "2026-01-01T00:00:00.000000Z",
            source_factory=selection,
            trace=new_session(document, identifiers=(prefix + "event-" + str(i) for i in count())))

    original = producer("original-")
    await original.start("execution", state.run_id, state.incident_id, "trace")
    return original, source_services, adapter, value, state, producer


async def retrieval(store):
    producer, source_services, adapter, value, state, restart = await installed(store)
    for ordinal in range(2):
        await producer.admit_next("execution")
        adapter._replies.append(FakeReply(completion_text=json.dumps(response(ordinal, value))))
        call = await producer.invoke("execution")
        await producer.consume("execution", call.call_id, f"consume-{ordinal}")
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{"resource_id":"synthetic-sop"}'),)))
    call = await producer.invoke("execution")
    return producer, source_services, adapter, value, state, restart, call


async def test_source_changes_noop_and_restart_keep_actual_episode_and_handler_counts(store):
    producer, _source_services, adapter, value, state, restart, call = await retrieval(store)
    await producer.execute_tool("execution", call.call_id)
    command = await producer.commit_tool("execution", call.call_id)
    committed = command.tool_committed
    assert committed.before.state_version == state.state_version + 1
    assert committed.after.state_version == committed.before.state_version + 1
    receipt = await store.receipt(committed.state_receipt_id)
    assert all(change.op != "increment_routing_counter" for change in receipt.delta.changes)
    audit = await store.accepted_artifact(receipt.receipt_id)
    assert audit is not None and audit.artifact.input.state == receipt.before
    await producer.refresh("execution", call.call_id)
    restarted_session = restart("restarted-")
    await restarted_session.start("execution", state.run_id, state.incident_id, "trace")
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{"resource_id":"synthetic-sop"}'),)))
    second = await restarted_session.invoke("execution")
    await restarted_session.execute_tool("execution", second.call_id)
    no_op = await restarted_session.commit_tool("execution", second.call_id)
    assert no_op.tool_committed.state_receipt_id is None
    assert no_op.tool_committed.before == no_op.tool_committed.after == receipt.after
    await restarted_session.refresh("execution", second.call_id)
    current = await store.current_state(state.run_id, state.incident_id)
    rendered = deepcopy(value)
    rendered.state = current.model_dump(mode="json")
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(2, rendered))))
    final_call = await restarted_session.invoke("execution")
    final = await restarted_session.consume("execution", final_call.call_id, "retrieval-complete")
    assert final.provider_calls == 5 and final.handler_calls == final.tool_attempts == 2
    assert current.routing_metadata.retrieval_count == 1 and current.routing_metadata.replan_count == 0
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM source_observations"))).scalar_one() == 3
        assert (await connection.execute(text("SELECT count(*) FROM state_deltas"))).scalar_one() == 2
    assert await store.current_state(state.run_id, state.incident_id) == current


@pytest.mark.parametrize("phase", ["tool_reservation", "tool_result", "command", "refresh_reservation", "refresh_production", "refresh_completion"])
async def test_real_commit_ack_loss_never_repeats_original_dispatch(store, monkeypatch, phase):
    producer, _source_services, adapter, _, state, restart, call = await retrieval(store)
    if phase in ("command", "refresh_reservation", "refresh_production", "refresh_completion"):
        await producer.execute_tool("execution", call.call_id)
    if phase.startswith("refresh"):
        await producer.commit_tool("execution", call.call_id)
    # Each exact write sequence is: tool reservation / source production / result;
    # refresh reservation / source production / completion. Only explicit write commits are faulted.
    target = {"tool_reservation": 1, "tool_result": 3, "command": 1,
              "refresh_reservation": 1, "refresh_production": 2, "refresh_completion": 3}[phase]
    original = AsyncTransaction.commit
    writes = 0

    async def commit(transaction):
        nonlocal writes
        await original(transaction)
        writes += 1
        if writes == target:
            raise OSError("synthetic lost acknowledgment after actual commit")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    operation = (producer.execute_tool if phase.startswith("tool") else producer.commit_tool
                 if phase == "command" else producer.refresh)
    with pytest.raises(CommitOutcomeUnknown):
        await operation("execution", call.call_id)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    restored = restart("recovery-")
    history = await restored.inspect("execution")
    assert len(adapter.received) == 3
    if phase == "tool_reservation":
        assert history.tool_reserved is not None and history.tool_observed is None
        with pytest.raises(PersistenceError):
            await restored.execute_tool("execution", call.call_id)
    elif phase == "refresh_reservation":
        with pytest.raises(CommitOutcomeUnknown):
            await restored.refresh("execution", call.call_id)
    else:
        if history.tool_committed is None:
            await restored.commit_tool("execution", call.call_id)
        final = await restored.refresh("execution", call.call_id)
        assert final.tool_refreshed is not None and final.handler_calls == 1
    current = await store.current_state(state.run_id, state.incident_id)
    assert current.routing_metadata.retrieval_count == 1 and len(adapter.received) == 3


async def test_revoked_source_rolls_back_the_command_and_keeps_original_tool_result(store, monkeypatch):
    producer, source_services, adapter, _, state, _, call = await retrieval(store)
    await producer.execute_tool("execution", call.call_id)
    before = await store.current_state(state.run_id, state.incident_id)
    original = source_services.load_verified_view_on
    visits = 0

    async def changed(*args, **kwargs):
        nonlocal visits
        view = await original(*args, **kwargs)
        visits += 1
        if visits == 3:
            raise ValueError("synthetic final source withdrawal")
        return view

    monkeypatch.setattr(source_services, "load_verified_view_on", changed)
    with pytest.raises(ValueError, match="withdrawal"):
        await producer.commit_tool("execution", call.call_id)
    assert await store.current_state(state.run_id, state.incident_id) == before
    history = await producer.inspect("execution")
    assert history.tool_observed.status == "succeeded" and history.tool_committed is None
    assert history.handler_calls == 1 and len(adapter.received) == 3


@pytest.mark.parametrize("revoke", [False, True])
async def test_map_tool_refresh_checks_permission_without_another_tool_call(store, revoke):
    producer, source_services, adapter, value, state, _ = await installed(store, with_dt=True)
    for ordinal in range(2):
        await producer.admit_next("execution")
        adapter._replies.append(FakeReply(completion_text=json.dumps(response(ordinal, value))))
        call = await producer.invoke("execution")
        await producer.consume("execution", call.call_id, f"consume-{ordinal}")
    await producer.admit_next("execution")
    adapter._replies.append(FakeReply(tool_requests=(ToolRequest(name=DIGITAL_TWIN_SOURCE_TOOL, source_kind=SourceToolKind.INCIDENT,
        arguments_json='{"resource_id":"synthetic-dt"}'),)))
    call = await producer.invoke("execution")
    observed = await producer.execute_tool("execution", call.call_id)
    assert observed.tool_observed.status == "succeeded" and observed.handler_calls == 1
    original = await source_services.receipt(observed.tool_reserved.observation_receipt_id)
    assert original.basis.state_version == state.state_version + 1
    if revoke:
        source_services._dt.policy.denied = True
        before = await store.current_state(state.run_id, state.incident_id)
        from incident_platform.digital_twin.context import DtContextValidationError
        with pytest.raises(DtContextValidationError):
            await producer.commit_tool("execution", call.call_id)
        assert await store.current_state(state.run_id, state.incident_id) == before
        return
    committed = await producer.commit_tool("execution", call.call_id)
    final = await producer.refresh("execution", call.call_id)
    refreshed = await source_services.receipt(final.refresh_observed.receipt_id)
    assert refreshed.basis == committed.basis and refreshed.basis != original.basis
    assert refreshed.reference != original.reference
    assert final.handler_calls == 1 and final.provider_calls == 3
    current = await store.current_state(state.run_id, state.incident_id)
    assert current.routing_metadata.retrieval_count == 1
    assert current.digital_twin_context_refs
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM source_observations"))).scalar_one() == 2
