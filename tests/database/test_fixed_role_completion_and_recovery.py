"""Check B3 completion and recovery in PostgreSQL using scripted replies."""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_fixed_role_execution import full_profile, reply
from test_role_tool_transactions import installed

from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.contracts.source_operations import DIGITAL_TWIN_SOURCE_TOOL
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.roles.finish_fixed_role_run import (
    FiveRoleFinishStore,
    FixedRoleFinishRequest,
)
from incident_platform.persistence.roles.five_role_producer import build_five_role_runner
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.state.binding import bind_incident_state


async def ready(store):
    producer, _role_runner, adapter, _value, _initial, restart = await installed(
        store, producer_type=build_five_role_runner, profile_factory=full_profile)
    generate = adapter.generate

    async def scripted(request):
        adapter._replies.append(reply(request))
        return await generate(request)

    adapter.generate = scripted
    history = await producer.run("execution")
    request = FixedRoleFinishRequest(schema_id=RoleRecordKind.FIXED_FINISH_REQUEST, service_id=history.execution.service_id,
        execution_id=history.execution.execution_id, completion_sequence=len(history.events) - 1,
        completion_hash=history.last_hash)
    commands = FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    return producer, commands, request, history, adapter, restart


async def test_sourceful_five_roles_finalize_original_basis_then_restart_without_calls(store):
    _producer, commands, request, history, adapter, restart = await ready(store)
    assert history.provider_calls == 6 and history.handler_calls == 1
    assert history.acceptance.context.counts.agent_call_count == 5
    assert history.completion.final_provider_calls == 6
    assert len(history.acceptance.source_receipt_ids) == 1
    outcome = await commands.submit(request)
    assert outcome.disposition == DECISION_COMMITTED
    decision_state = await commands._commands.current(history.basis.run_id, history.basis.incident_id)
    assert decision_state.active_basis == history.basis
    assert decision_state.state_version == history.basis.state_version + 1
    assert decision_state.final_decision == history.completion.decision
    restored = restart("restart-")
    structural = await restored.inspect_structure("execution")
    assert structural == history
    reopened = FiveRoleFinishStore(restored, clock=lambda: "2026-01-02T00:00:00.000000Z")
    assert await reopened.submit(request) == outcome
    assert await reopened.outcome(request) == outcome
    assert len(adapter.received) == 6
    async with store.engine.connect() as connection:
        for table in ("decision_commands", "decision_preparations", "decision_outcomes", "decision_outbox"):
            assert (await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one() == 1
        assert (await connection.execute(text("SELECT count(*) FROM role_completion_intents"))).scalar_one() == 0
    with pytest.raises(PersistenceError):
        await reopened.submit(request.model_copy(update={"completion_sequence": request.completion_sequence - 1}))
    with pytest.raises(PersistenceError):
        await restored.run("execution")
    assert len(adapter.received) == 6


@pytest.mark.parametrize("stage", ["preparation", "finishing"])
async def test_lost_commit_reply_recovers_without_another_verifier_call(store, monkeypatch, stage):
    _producer, commands, request, history, adapter, restart = await ready(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        table = "decision_preparations" if stage == "preparation" else "decision_outcomes"
        saved = (await transaction.connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()
        await original(transaction)
        if saved == 1 and not lost:
            lost = True
            raise TimeoutError("synthetic lost acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    reopened = FiveRoleFinishStore(restart("recovery-"), clock=lambda: "2026-01-02T00:00:00.000000Z")
    assert (await reopened.submit(request)).disposition == DECISION_COMMITTED
    decision_state = await reopened._commands.current(history.basis.run_id, history.basis.incident_id)
    assert decision_state.state_version == history.basis.state_version + 1 and len(adapter.received) == 6


async def test_newer_state_cannot_turn_old_acceptance_into_current_acceptance(store):
    from state_storage_test_data import counter_delta

    _producer, commands, request, history, adapter, _restart = await ready(store)
    state = await commands._commands.current(history.basis.run_id, history.basis.incident_id)
    await store.commit_delta(bind_incident_state(state),
        counter_delta(state.state_version, delta_id="later-head"), receipt_id="later-head-receipt")
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(adapter.received) == 6
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM decision_commands"))).scalar_one() == 0


async def test_map_then_procedure_run_keeps_calls_and_rejects_older_source_proof(store):
    import json
    from dataclasses import replace

    from incident_platform.inference.model import SourceToolKind, ToolRequest

    producer, _role_runner, adapter, _value, _initial, _restart = await installed(
        store, with_dt=True, producer_type=build_five_role_runner, profile_factory=full_profile)
    generate = adapter.generate

    async def scripted(request):
        response = reply(request)
        scope = json.loads(request.messages[1].content)["payload_scope"]["context"]
        if (request.context.role == ROLE_SOP_CONTEXT_RETRIEVAL
            and not scope["dt_contexts"] and not scope["sop_evaluations"]):
            response = replace(response, tool_requests=(ToolRequest(
                name=DIGITAL_TWIN_SOURCE_TOOL, source_kind=SourceToolKind.INCIDENT,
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
    assert history.completion.acceptance.outcome == HUMAN_HANDOFF
    assert len([e for e in history.events if e.observation.kind == "source_tool_observed"]) == 2
