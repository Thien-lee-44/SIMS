"""ADR0047 real-PG definitions, scripted ports only; local collection is not execution."""

import pytest
from incident_platform.persistence.adaptive_workflow import (
    OwnedAdaptiveWorkflow,
    OwnedAdaptiveWorkflowProfile,
    source_binding,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_owned_adaptive_postgresql import installed_adaptive
from test_policy_handoff import profile as policy_profile


async def ready(database, *, unknown=False):
    adaptive, state, adapter, restart, selected = await installed_adaptive(database)
    if unknown:
        from test_adaptive_router import facts
        adaptive.deriver.derive = lambda state: facts(state, handoff_required="unknown")
    else:
        generate = adapter.generate
        async def progress(request):
            response = await generate(request)
            if request.context.role == "sop_context_retrieval" and not response.tool_requests:
                selected["action"] = "plan"
            elif request.context.role == "planning":
                selected["action"] = "verify"
            elif request.context.role == "verification":
                selected["action"] = "finish"
            return response
        adapter.generate = progress
    profile = OwnedAdaptiveWorkflowProfile(schema_id="owned_adaptive_workflow_profile", schema_version="1.0.0",
        capability="owned-adaptive-assessed-and-policy-terminal-r1", adaptive=adaptive.profile,
        sources=source_binding(adaptive), assessed_terminal="original-output3-state2-r1", policy_terminal=policy_profile())
    workflow = OwnedAdaptiveWorkflow(adaptive, profile)
    await workflow.create("workflow", state.run_id, state.incident_id, "adaptive-trace")
    return workflow, adapter, lambda: OwnedAdaptiveWorkflow(restart(), profile)


@pytest.mark.parametrize("unknown", [False, True])
async def test_actual_workflow_single_entry_and_fresh_owner_recovery(store, unknown):
    workflow, adapter, restart = await ready(store, unknown=unknown)
    result = await workflow.run("workflow")
    assert result.disposition == ("policy_terminal" if unknown else "assessed_terminal")
    outcome = result.policy if unknown else result.assessed
    assert outcome.state.active_basis == result.snapshot.history.basis
    assert outcome.state.state_version == result.snapshot.history.basis.state_version + 1
    assert len(adapter.received) == (0 if unknown else 4)
    assert await restart().recover("workflow") == result
    assert await restart().run("workflow") == result
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM terminal_outbox"))).scalar_one() == 1


async def test_actual_workflow_pending_admission_never_redispatches(store):
    workflow, adapter, restart = await ready(store)
    initial = await workflow.inspect("workflow")
    await workflow.adaptive.route(initial.execution.adaptive_execution_id)
    with pytest.raises(CommitOutcomeUnknown):
        await restart().run("workflow")
    assert not adapter.received


async def test_actual_workflow_lost_terminal_ack_recovers_original_once(store, monkeypatch):
    workflow, adapter, restart = await ready(store)
    commit = AsyncTransaction.commit
    lost = False
    async def unknown(transaction):
        nonlocal lost
        outcomes = (await transaction.connection.execute(text("SELECT count(*) FROM terminal_outcomes"))).scalar_one()
        await commit(transaction)
        if outcomes and not lost:
            lost = True
            raise TimeoutError("synthetic workflow terminal acknowledgement loss")
    monkeypatch.setattr(AsyncTransaction, "commit", unknown)
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.run("workflow")
    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    recovered = await restart().recover("workflow")
    assert recovered.disposition == "assessed_terminal" and len(adapter.received) == 4
    assert await restart().run("workflow") == recovered
