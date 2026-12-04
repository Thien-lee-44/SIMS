"""Real-PostgreSQL definitions for; scripted ports, no model calls."""

from itertools import count
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_action_trace_runtime import new_session
from test_adaptive_router import facts, policy
from test_role_archive_import import (
    model_settings_with_test_setup as neutral_profile_factory,
)
from test_role_archive_import import neutral_reply
from test_role_tool_transactions import installed
from trace_test_data import trace_doc

from incident_platform.agents.router import ROUTE_FACT_FALSE, ROUTE_FACT_TRUE
from incident_platform.common.json_bytes import write_model_json
from incident_platform.persistence.adaptive.adaptive_role_call import build_single_role_runner
from incident_platform.persistence.adaptive.adaptive_role_records import SingleRoleProfile
from incident_platform.persistence.adaptive.adaptive_run_finish import (
    AdaptiveFinishStore,
)
from incident_platform.persistence.adaptive.adaptive_run_records import AdaptiveAdmissionProfile
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.adaptive.adaptive_workflow_records import AdaptiveFinishRequest
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.roles.fixed_roles_shared_verifier import (
    build_neutral_role_runner,
)
from incident_platform.persistence.roles.role_execution_records import digest, role_record_id
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_producer import RoleEpisodeRunner


async def installed_adaptive(database):
    original, sources, adapter, _value, state, _restart = await installed(
        database, producer_type=build_neutral_role_runner, profile_factory=neutral_profile_factory)
    template = original._store.profile
    profile = AdaptiveAdmissionProfile(schema_id=RoleRecordKind.ADAPTIVE_PROFILE,
        episode=template, max_handler_calls=6,
        policy=policy(max_agent_calls=template.run_limits.max_agent_calls,
            max_retrievals=template.run_limits.max_retrievals, max_replans=template.run_limits.max_replans,
            **template.role_execution.model_dump()))
    selected = {"action": "retrieve"}
    def facts_from_state(state):
        action = selected["action"]
        return facts(state, retrieval_needed=ROUTE_FACT_TRUE if action == "retrieve" else ROUTE_FACT_FALSE,
            plan_current=ROUTE_FACT_FALSE if action == "plan" else ROUTE_FACT_TRUE, waiting_for_verification=ROUTE_FACT_TRUE if action == "verify" else ROUTE_FACT_FALSE)
    def trace(trace_id):
        document = trace_doc(sealed=False)
        document.update(run_id=state.run_id, incident_id=state.incident_id, trace_id=trace_id,
            limits=template.trace_limits.model_dump(mode="json"))
        return new_session(document)
    children = {}
    calls = count()
    def child(child_profile: SingleRoleProfile) -> RoleEpisodeRunner:
        key = digest(write_model_json(child_profile)).value
        if key not in children:
            children[key] = build_single_role_runner(sources, service_id=original._store.service_id,
                profile=child_profile, adapter=adapter, new_call_id=lambda: f"adaptive-call-{next(calls)}",
                clock=original._store.clock, source_factory=original._source_factory,
                trace=trace(role_record_id("adaptive-trace", child_profile.parent_decision_id, 0)))
        return children[key]
    def build_adaptive_run():
        return AdaptiveAdmissionStore(sources, service_id=original._store.service_id, profile=profile,
            routing_rules=SimpleNamespace(facts_from_state=facts_from_state), children=child, verifier_adapter=adapter,
            verifier_trace=trace("adaptive-trace"), clock=original._store.clock)
    generate = adapter.generate
    async def scripted(request):
        adapter._replies.append(neutral_reply(request))
        return await generate(request)
    adapter.generate = scripted
    return build_adaptive_run(), state, adapter, build_adaptive_run, selected


async def ready(database):
    service, state, adapter, adaptive_run, selected = await installed_adaptive(database)
    await service.start("adaptive", state.run_id, state.incident_id, "adaptive-trace")
    await service.route("adaptive")
    await service.run_reserved_step("adaptive")
    selected["action"] = "plan"
    await service.route("adaptive")
    await service.run_reserved_step("adaptive")
    selected["action"] = "verify"
    await service.route("adaptive")
    verified = await service.run_reserved_step("adaptive")
    assert verified.provider_calls == 4 and verified.handler_calls == 1
    selected["action"] = "finish"
    history = await service.route("adaptive")
    request = AdaptiveFinishRequest(schema_id="adaptive_finish_request",
        service_id=service.service_id, execution_id="adaptive", completion_sequence=len(history.events)-1,
        completion_hash=history.last_hash)
    return service, request, history, adapter, adaptive_run


async def test_adaptive_handoff_recovers_on_a_new_runtime_with_its_source_proof(store):
    service, request, history, adapter, restart = await ready(store)
    commands = AdaptiveFinishStore(service, clock=service.clock)
    outcome = await commands.submit(request)
    assert outcome.disposition == DECISION_COMMITTED
    decision_state = await commands.commands.current(history.basis.run_id, history.basis.incident_id)
    assert decision_state.active_basis == history.basis and decision_state.state_version == history.basis.state_version + 1
    restored = restart()
    assert await restored.inspect("adaptive") == history
    reopened = AdaptiveFinishStore(restored, clock=service.clock)
    assert await reopened.submit(request) == outcome
    assert await reopened.outcome(request) == outcome
    assert len(adapter.received) == 4
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM decision_outbox"))).scalar_one() == 1


@pytest.mark.parametrize("stage", ["preparation", "finishing"])
async def test_adaptive_unknown_commit_keeps_original_completion(store, monkeypatch, stage):
    service, request, history, adapter, restart = await ready(store)
    commands = AdaptiveFinishStore(service, clock=service.clock)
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
    reopened = AdaptiveFinishStore(restart(), clock=service.clock)
    assert (await reopened.submit(request)).disposition == DECISION_COMMITTED
    decision_state = await reopened.commands.current(history.basis.run_id, history.basis.incident_id)
    assert decision_state.state_version == history.basis.state_version + 1 and len(adapter.received) == 4


async def test_later_state_rejects_adaptive_original_finish_candidate(store):
    from state_storage_test_data import counter_delta

    service, request, history, adapter, _restart = await ready(store)
    await store.commit_delta(history.basis, counter_delta(history.basis.state_version,
        delta_id="later-adaptive-head"), receipt_id="later-adaptive-head")
    commands = AdaptiveFinishStore(service, clock=service.clock)
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(adapter.received) == 4
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM decision_commands"))).scalar_one() == 0
