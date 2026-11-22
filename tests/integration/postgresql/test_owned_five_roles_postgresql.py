"""Scripted full B3 ownership/terminal definitions; never calls a real model."""

import pytest
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.five_role_producer import OwnedFiveRoleProducer
from incident_platform.persistence.five_role_terminal import (
    FiveRoleTerminalRequest,
    FiveRoleTerminalStore,
)
from incident_platform.state.binding import bind_incident_state
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_owned_five_roles import full_profile, reply
from test_owned_role_tools_postgresql import installed


async def ready(store):
    producer, _owner, adapter, _value, _initial, restart = await installed(
        store, producer_type=OwnedFiveRoleProducer, profile_factory=full_profile)
    generate = adapter.generate

    async def scripted(request):
        adapter._replies.append(reply(request))
        return await generate(request)

    adapter.generate = scripted
    history = await producer.run("execution")
    request = FiveRoleTerminalRequest(schema_id="role_terminal_request", schema_version="2.0.0",
        capability="owned-mutable-five-role-terminal-commit-r1", owner_id=history.execution.owner_id,
        execution_id=history.execution.execution_id, completion_sequence=len(history.events) - 1,
        completion_hash=history.last_hash)
    commands = FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    return producer, commands, request, history, adapter, restart


async def test_sourceful_five_roles_finalize_original_basis_then_restart_without_calls(store):
    _producer, commands, request, history, adapter, restart = await ready(store)
    assert history.provider_calls == 6 and history.handler_calls == 1
    assert history.acceptance.context.counts.agent_call_count == 5
    assert history.completion.final_provider_calls == 6
    assert len(history.acceptance.source_receipt_ids) == 1
    outcome = await commands.submit(request)
    assert outcome.disposition == "committed"
    terminal = await commands._commands.current(history.basis.run_id, history.basis.incident_id)
    assert terminal.active_basis == history.basis
    assert terminal.state_version == history.basis.state_version + 1
    assert terminal.terminal == history.completion.decision
    restored = restart("restart-")
    structural = await restored.inspect_structure("execution")
    assert structural == history
    reopened = FiveRoleTerminalStore(restored, clock=lambda: "2026-01-02T00:00:00.000000Z")
    assert await reopened.submit(request) == outcome
    assert await reopened.outcome(request) == outcome
    assert len(adapter.received) == 6
    async with store.engine.connect() as connection:
        for table in ("terminal_commands", "terminal_preparations", "terminal_outcomes", "terminal_outbox"):
            assert (await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one() == 1
        assert (await connection.execute(text("SELECT count(*) FROM role_terminal_intents"))).scalar_one() == 0
    with pytest.raises(PersistenceError):
        await reopened.submit(request.model_copy(update={"completion_sequence": request.completion_sequence - 1}))
    with pytest.raises(PersistenceError):
        await restored.run("execution")
    assert len(adapter.received) == 6


@pytest.mark.parametrize("stage", ["preparation", "terminal"])
async def test_uncertain_ack_recovers_original_owned_completion_without_verifier_repeat(store, monkeypatch, stage):
    _producer, commands, request, history, adapter, restart = await ready(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        table = "terminal_preparations" if stage == "preparation" else "terminal_outcomes"
        retained = (await transaction.connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()
        await original(transaction)
        if retained == 1 and not lost:
            lost = True
            raise TimeoutError("synthetic lost acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    reopened = FiveRoleTerminalStore(restart("recovery-"), clock=lambda: "2026-01-02T00:00:00.000000Z")
    assert (await reopened.submit(request)).disposition == "committed"
    terminal = await reopened._commands.current(history.basis.run_id, history.basis.incident_id)
    assert terminal.state_version == history.basis.state_version + 1 and len(adapter.received) == 6


async def test_later_head_cannot_relabel_original_acceptance_as_fresh(store):
    from persistence_fixtures import counter_delta

    _producer, commands, request, history, adapter, _restart = await ready(store)
    state = await commands._commands.current(history.basis.run_id, history.basis.incident_id)
    await store.commit_delta(bind_incident_state(state),
        counter_delta(state.state_version, delta_id="later-head"), receipt_id="later-head-receipt")
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(adapter.received) == 6
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM terminal_commands"))).scalar_one() == 0


async def test_dt_then_sop_keeps_actual_tools_and_does_not_rebind_stale_joint_proof(store):
    import json
    from dataclasses import replace

    from incident_platform.inference.model import ToolRequest

    producer, _owner, adapter, _value, _initial, _restart = await installed(
        store, with_dt=True, producer_type=OwnedFiveRoleProducer, profile_factory=full_profile)
    generate = adapter.generate

    async def scripted(request):
        response = reply(request)
        scope = json.loads(request.messages[1].content)["payload_scope"]["context"]
        if (request.context.role == "sop_context_retrieval"
            and not scope["dt_contexts"] and not scope["sop_evaluations"]):
            response = replace(response, tool_requests=(ToolRequest(
                name="source.dt.retrieve", version="1.0.0",
                arguments_json='{"resource_id":"synthetic-dt"}'),))
        adapter._replies.append(response)
        return await generate(request)

    adapter.generate = scripted
    history = await producer.run("execution")
    assert history.handler_calls == 2 and history.provider_calls == 7
    assert history.acceptance.context.counts.retrieval_count == 1
    assert history.acceptance.context.counts.agent_call_count == 6
    assert history.completion.final_provider_calls == 7
    # Current selected-only SOP refresh cannot pretend the older DT proof was
    # produced at this basis. The actual DT request/result remains in history.
    assert history.acceptance.context.sop_evaluations
    assert not history.acceptance.context.dt_contexts
    assert history.completion.acceptance.outcome == "human_handoff"
    assert len([e for e in history.events if e.observation.kind == "source_tool_observed"]) == 2
