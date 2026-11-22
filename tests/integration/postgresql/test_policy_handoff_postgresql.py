"""Real PostgreSQL policy-stop definitions; no model calls, not locally executed."""

from itertools import count
from types import SimpleNamespace

import pytest
from incident_platform.output.policy_handoff import StopExecutionReference
from incident_platform.persistence.adaptive_child import OwnedSingleRoleProducer
from incident_platform.persistence.adaptive_records import AdaptiveAdmissionProfile
from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.persistence.neutral_role_producer import OwnedNeutralRoleProducer
from incident_platform.persistence.policy_handoff_commands import PolicyHandoffStore
from incident_platform.persistence.policy_handoff_owner import AdaptivePolicyStopOwner
from incident_platform.persistence.policy_handoff_records import PolicyHandoffOutcome
from incident_platform.persistence.role_episode_store import identity
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_action_trace_runtime import new_session
from test_adaptive_router import facts, policy
from test_neutral_role_adoption import profile_with_fixture
from test_owned_role_tools_postgresql import installed
from test_policy_handoff import profile
from trace_fixtures import trace_doc


async def ready(store):
    value, template = profile_with_fixture()
    prior, sources, adapter, _, initial, _ = await installed(
        store,
        producer_type=OwnedNeutralRoleProducer,
        profile_factory=lambda: (value, template),
    )
    selected = AdaptiveAdmissionProfile(
        schema_id="adaptive_admission_profile",
        schema_version="1.0.0",
        capability="owned-adaptive-nonterminal-episodes-r1",
        policy=policy(max_agent_calls=8, **template.role_execution.model_dump()),
        episode=template,
        max_handler_calls=4,
    )
    calls = count()

    def children(child_profile):
        document = trace_doc(sealed=False)
        document.update(
            run_id=initial.run_id,
            incident_id=initial.incident_id,
            trace_id=identity("adaptive-trace", child_profile.parent_decision_id, 0),
            limits=child_profile.trace_limits.model_dump(mode="json"),
        )
        return OwnedSingleRoleProducer(
            sources,
            owner_id="role-tool-owner",
            profile=child_profile,
            adapter=adapter,
            new_call_id=lambda: f"unused-{next(calls)}",
            clock=prior._store.clock,
            source_factory=prior._source_factory,
            trace=new_session(document),
        )

    document = trace_doc(sealed=False)
    document.update(
        run_id=initial.run_id,
        incident_id=initial.incident_id,
        trace_id="adaptive-parent",
        limits=template.trace_limits.model_dump(mode="json"),
    )
    parent = AdaptiveAdmissionStore(
        sources,
        owner_id="role-tool-owner",
        profile=selected,
        deriver=SimpleNamespace(
            derive=lambda state: facts(state, handoff_required="unknown")
        ),
        children=children,
        verifier_adapter=adapter,
        verifier_trace=new_session(document),
        clock=prior._store.clock,
    )
    await parent.start(
        "adaptive-policy", initial.run_id, initial.incident_id, "adaptive-parent"
    )
    history = await parent.route("adaptive-policy")
    selector = StopExecutionReference(
        owner_id=parent.owner_id,
        execution_id="adaptive-policy",
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    owner = AdaptivePolicyStopOwner(parent, profile())
    commands = PolicyHandoffStore(owner, clock=prior._store.clock)
    return commands, selector, owner, adapter


async def test_policy_stop_atomic_original_state_delta_and_pending_outbox(store):
    commands, selector, owner, adapter = await ready(store)
    result = await commands.submit(selector)
    assert result.disposition == "committed"
    assert result.state.observation.accepted_content is None
    assert result.state.state_version == result.state.active_basis.state_version + 1
    restarted = PolicyHandoffStore(owner, clock=lambda: "2026-01-02T00:00:00.000000Z")
    assert await restarted.recover(selector) == result
    assert await restarted.submit(selector) == result
    assert not adapter.received
    async with store.engine.connect() as connection:
        for table in (
            "terminal_commands",
            "terminal_preparations",
            "terminal_outcomes",
            "terminal_outbox",
        ):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 1
        assert (
            await connection.execute(text("SELECT count(*) FROM state_deltas"))
        ).scalar_one() == 1
        raw = (
            await connection.execute(text("SELECT document FROM terminal_outcomes"))
        ).scalar_one()
        assert PolicyHandoffOutcome.model_validate_json(raw) == result


@pytest.mark.parametrize("phase", ["reservation", "terminal"])
async def test_uncertain_policy_commit_never_reroutes_or_dispatches(
    store, monkeypatch, phase
):
    commands, selector, owner, adapter = await ready(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        table = (
            "terminal_preparations" if phase == "reservation" else "terminal_outcomes"
        )
        retained = (
            await transaction.connection.execute(text(f"SELECT count(*) FROM {table}"))
        ).scalar_one()
        await original(transaction)
        if retained == 1 and not lost:
            lost = True
            raise TimeoutError("synthetic lost acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(selector)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    owner.adaptive.deriver.derive = lambda _: pytest.fail(
        "historical recovery rederived policy"
    )
    if phase == "terminal":
        assert (await commands.recover(selector)).disposition == "committed"
    else:
        with pytest.raises(CommitOutcomeUnknown):
            await commands.recover(selector)
        with pytest.raises(CommitOutcomeUnknown):
            await commands.submit(selector)
    assert not adapter.received


async def test_concurrent_policy_admission_has_one_original_commit_and_outbox(store):
    import asyncio

    commands, selector, owner, adapter = await ready(store)
    other = PolicyHandoffStore(owner, clock=commands._clock)
    results = await asyncio.gather(
        commands.submit(selector), other.submit(selector), return_exceptions=True
    )
    assert any(isinstance(result, PolicyHandoffOutcome) for result in results)
    assert all(
        isinstance(result, (PolicyHandoffOutcome, CommitOutcomeUnknown))
        for result in results
    )
    retained = await commands.recover(selector)
    assert retained.disposition == "committed"
    for result in results:
        if isinstance(result, PolicyHandoffOutcome):
            assert result == retained
    async with store.engine.connect() as connection:
        for table in (
            "terminal_commands",
            "terminal_outcomes",
            "terminal_outbox",
            "state_deltas",
        ):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 1
    assert not adapter.received


async def test_distinct_policy_execution_cannot_finalize_an_already_terminal_head(
    store,
):
    from incident_platform.persistence.errors import PersistenceError

    commands, selector, owner, adapter = await ready(store)
    original = await owner.adaptive.inspect(selector.execution_id)
    await owner.adaptive.start(
        "other-policy",
        original.basis.run_id,
        original.basis.incident_id,
        original.execution.trace_id,
    )
    history = await owner.adaptive.route("other-policy")
    other = StopExecutionReference(
        owner_id=owner.adaptive.owner_id,
        execution_id="other-policy",
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    winner = await commands.submit(selector)
    with pytest.raises(PersistenceError, match="active head changed"):
        await commands.submit(other)
    assert await commands.recover(selector) == winner
    async with store.engine.connect() as connection:
        for table in ("terminal_commands", "terminal_outbox", "state_deltas"):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 1
    assert not adapter.received
