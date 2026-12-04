"""Check that PostgreSQL lets B4 recover without running a completed role again."""

import pytest
from adaptive_workflow_test_setup import build_adaptive_workflow
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_policy_handoff import profile as policy_profile
from test_save_adaptive_decision import installed_adaptive

from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
)
from incident_platform.agents.router import ROUTE_FACT_UNKNOWN
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    AdaptiveRunSettings,
)
from incident_platform.persistence.adaptive.adaptive_workflow_store import workflow_source_binding
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind


async def ready(database, *, unknown=False):
    adaptive, state, adapter, restart, selected = await installed_adaptive(database)
    if unknown:
        from test_adaptive_router import facts
        adaptive.routing_rules.facts_from_state = lambda state: facts(state, handoff_required=ROUTE_FACT_UNKNOWN)
    else:
        generate = adapter.generate
        async def progress(request):
            response = await generate(request)
            if request.context.role == ROLE_SOP_CONTEXT_RETRIEVAL and not response.tool_requests:
                selected["action"] = "plan"
            elif request.context.role == ROLE_PLANNING:
                selected["action"] = "verify"
            elif request.context.role == ROLE_VERIFICATION:
                selected["action"] = "finish"
            return response
        adapter.generate = progress
    profile = AdaptiveRunSettings(schema_id=RoleRecordKind.WORKFLOW_SETTINGS, adaptive=adaptive.profile,
        sources=workflow_source_binding(adaptive), policy_handoff=policy_profile())
    workflow = build_adaptive_workflow(adaptive, profile)
    await workflow.create("workflow", state.run_id, state.incident_id, "adaptive-trace")
    return workflow, adapter, lambda: build_adaptive_workflow(restart(), profile)


@pytest.mark.parametrize("unknown", [False, True])
async def test_adaptive_run_finishes_once_and_recovers_in_a_new_runtime(store, unknown):
    workflow, adapter, restart = await ready(store, unknown=unknown)
    result = await workflow.run("workflow")
    assert result.disposition == ("policy_handoff" if unknown else "finished_after_review")
    outcome = result.policy if unknown else result.assessed
    assert outcome.state.active_basis == result.run_status.history.basis
    assert outcome.state.state_version == result.run_status.history.basis.state_version + 1
    assert len(adapter.received) == (0 if unknown else 4)
    assert await restart().recover("workflow") == result
    assert await restart().run("workflow") == result
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM decision_outbox"))).scalar_one() == 1


async def test_workflow_recovery_does_not_repeat_an_admitted_call(store):
    workflow, adapter, restart = await ready(store)
    initial = await workflow.inspect("workflow")
    await workflow.roles.route(initial.execution.adaptive_execution_id)
    with pytest.raises(CommitOutcomeUnknown):
        await restart().run("workflow")
    assert not adapter.received


async def test_actual_workflow_lost_finish_ack_recovers_original_once(store, monkeypatch):
    workflow, adapter, restart = await ready(store)
    commit = AsyncTransaction.commit
    lost = False
    async def unknown(transaction):
        nonlocal lost
        outcomes = (await transaction.connection.execute(text("SELECT count(*) FROM decision_outcomes"))).scalar_one()
        await commit(transaction)
        if outcomes and not lost:
            lost = True
            raise TimeoutError("synthetic workflow final acknowledgement loss")
    monkeypatch.setattr(AsyncTransaction, "commit", unknown)
    with pytest.raises(CommitOutcomeUnknown):
        await workflow.run("workflow")
    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    recovered = await restart().recover("workflow")
    assert recovered.disposition == "finished_after_review" and len(adapter.received) == 4
    assert await restart().run("workflow") == recovered
