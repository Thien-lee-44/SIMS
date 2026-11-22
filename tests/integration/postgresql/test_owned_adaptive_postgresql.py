"""Real-PostgreSQL definitions for ADR0044; scripted ports, no model calls."""

from itertools import count
from types import SimpleNamespace

import pytest
from incident_platform.persistence.adaptive_child import OwnedSingleRoleProducer
from incident_platform.persistence.adaptive_records import AdaptiveAdmissionProfile
from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore
from incident_platform.persistence.adaptive_terminal import (
    AdaptiveTerminalRequest,
    AdaptiveTerminalStore,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.neutral_role_producer import OwnedNeutralRoleProducer
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_action_trace_runtime import new_session
from test_adaptive_router import facts, policy
from test_neutral_role_adoption import neutral_reply
from test_neutral_role_adoption import profile_with_fixture as neutral_profile_factory
from test_owned_role_tools_postgresql import installed
from trace_fixtures import trace_doc


async def installed_adaptive(database):
    original, sources, adapter, _value, state, _restart = await installed(
        database, producer_type=OwnedNeutralRoleProducer, profile_factory=neutral_profile_factory)
    template = original._store.profile
    profile = AdaptiveAdmissionProfile(schema_id="adaptive_admission_profile", schema_version="1.0.0",
        capability="owned-adaptive-nonterminal-episodes-r1", episode=template, max_handler_calls=6,
        policy=policy(max_agent_calls=template.bounds.max_agent_calls,
            max_retrievals=template.bounds.max_retrievals, max_replans=template.bounds.max_replans,
            **template.role_execution.model_dump()))
    selected = {"action": "retrieve"}
    def derive(state):
        action = selected["action"]
        return facts(state, retrieval_needed="true" if action == "retrieve" else "false",
            plan_current="false" if action == "plan" else "true", verification_pending="true" if action == "verify" else "false")
    def trace(trace_id):
        document = trace_doc(sealed=False)
        document.update(run_id=state.run_id, incident_id=state.incident_id, trace_id=trace_id,
            limits=template.trace_limits.model_dump(mode="json"))
        return new_session(document)
    children = {}
    calls = count()
    def child(child_profile):
        key = digest(exact_bytes(child_profile)).value
        if key not in children:
            children[key] = OwnedSingleRoleProducer(sources, owner_id=original._store.owner_id,
                profile=child_profile, adapter=adapter, new_call_id=lambda: f"adaptive-call-{next(calls)}",
                clock=original._store.clock, source_factory=original._source_factory,
                trace=trace(identity("adaptive-trace", child_profile.parent_decision_id, 0)))
        return children[key]
    def owner():
        return AdaptiveAdmissionStore(sources, owner_id=original._store.owner_id, profile=profile,
            deriver=SimpleNamespace(derive=derive), children=child, verifier_adapter=adapter,
            verifier_trace=trace("adaptive-trace"), clock=original._store.clock)
    generate = adapter.generate
    async def scripted(request):
        adapter._replies.append(neutral_reply(request))
        return await generate(request)
    adapter.generate = scripted
    return owner(), state, adapter, owner, selected


async def ready(database):
    service, state, adapter, owner, selected = await installed_adaptive(database)
    await service.start("adaptive", state.run_id, state.incident_id, "adaptive-trace")
    await service.route("adaptive")
    await service.run_pending("adaptive")
    selected["action"] = "plan"
    await service.route("adaptive")
    await service.run_pending("adaptive")
    selected["action"] = "verify"
    await service.route("adaptive")
    verified = await service.run_pending("adaptive")
    assert verified.provider_calls == 4 and verified.handler_calls == 1
    selected["action"] = "finish"
    history = await service.route("adaptive")
    request = AdaptiveTerminalRequest(schema_id="adaptive_terminal_request", schema_version="1.0.0",
        owner_id=service.owner_id, execution_id="adaptive", completion_sequence=len(history.events)-1,
        completion_hash=history.last_hash)
    return service, request, history, adapter, owner


async def test_adaptive_sourceful_terminal_and_fresh_owner_recovery(store):
    service, request, history, adapter, restart = await ready(store)
    commands = AdaptiveTerminalStore(service, clock=service.clock)
    outcome = await commands.submit(request)
    assert outcome.disposition == "committed"
    terminal = await commands.commands.current(history.basis.run_id, history.basis.incident_id)
    assert terminal.active_basis == history.basis and terminal.state_version == history.basis.state_version + 1
    restored = restart()
    assert await restored.inspect("adaptive") == history
    reopened = AdaptiveTerminalStore(restored, clock=service.clock)
    assert await reopened.submit(request) == outcome
    assert await reopened.outcome(request) == outcome
    assert len(adapter.received) == 4
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM terminal_outbox"))).scalar_one() == 1


@pytest.mark.parametrize("stage", ["preparation", "terminal"])
async def test_adaptive_unknown_commit_preserves_original_completion(store, monkeypatch, stage):
    service, request, history, adapter, restart = await ready(store)
    commands = AdaptiveTerminalStore(service, clock=service.clock)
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
    reopened = AdaptiveTerminalStore(restart(), clock=service.clock)
    assert (await reopened.submit(request)).disposition == "committed"
    terminal = await reopened.commands.current(history.basis.run_id, history.basis.incident_id)
    assert terminal.state_version == history.basis.state_version + 1 and len(adapter.received) == 4


async def test_later_state_rejects_adaptive_original_terminal_candidate(store):
    from persistence_fixtures import counter_delta

    service, request, history, adapter, _restart = await ready(store)
    await store.commit_delta(history.basis, counter_delta(history.basis.state_version,
        delta_id="later-adaptive-head"), receipt_id="later-adaptive-head")
    commands = AdaptiveTerminalStore(service, clock=service.clock)
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(adapter.received) == 4
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM terminal_commands"))).scalar_one() == 0
