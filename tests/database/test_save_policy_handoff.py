"""Check that a policy stop saves a staff handoff in PostgreSQL."""

import json
from itertools import count
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_action_trace_runtime import new_session
from test_adaptive_router import facts, policy
from test_policy_handoff import profile
from test_role_archive_import import model_settings_with_test_setup
from test_role_tool_transactions import installed
from trace_test_data import trace_doc

from incident_platform.agents.router import ROUTE_FACT_UNKNOWN
from incident_platform.common.content_hash import hash_bytes
from incident_platform.output.policy_handoff import StopExecutionReference
from incident_platform.persistence.adaptive.adaptive_role_call import build_single_role_runner
from incident_platform.persistence.adaptive.adaptive_run_records import AdaptiveAdmissionProfile
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.decisions.policy_handoff_access import PolicyStopCheck
from incident_platform.persistence.decisions.policy_handoff_commands import PolicyHandoffStore
from incident_platform.persistence.decisions.policy_handoff_records import PolicyHandoffOutcome
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.persistence.roles.fixed_roles_shared_verifier import (
    build_neutral_role_runner,
)
from incident_platform.persistence.roles.role_execution_records import role_record_id
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind


async def ready(store):
    value, template = model_settings_with_test_setup()
    prior, sources, adapter, _, initial, _ = await installed(
        store,
        producer_type=build_neutral_role_runner,
        profile_factory=lambda: (value, template),
    )
    selected = AdaptiveAdmissionProfile(
        schema_id=RoleRecordKind.ADAPTIVE_PROFILE,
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
            trace_id=role_record_id("adaptive-trace", child_profile.parent_decision_id, 0),
            limits=child_profile.trace_limits.model_dump(mode="json"),
        )
        return build_single_role_runner(
            sources,
            service_id="role-tool-store",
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
        service_id="role-tool-store",
        profile=selected,
        routing_rules=SimpleNamespace(
            facts_from_state=lambda state: facts(state, handoff_required=ROUTE_FACT_UNKNOWN)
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
        service_id=parent.service_id,
        execution_id="adaptive-policy",
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    handoff_check = PolicyStopCheck(parent, profile())
    commands = PolicyHandoffStore(handoff_check, clock=prior._store.clock)
    return commands, selector, handoff_check, adapter


async def test_policy_stop_saves_state_change_and_event_to_send_in_one_commit(store):
    commands, selector, handoff_check, adapter = await ready(store)
    result = await commands.submit(selector)
    assert result.disposition == DECISION_COMMITTED
    assert result.state.observation.accepted_content is None
    assert result.state.state_version == result.state.active_basis.state_version + 1
    restarted = PolicyHandoffStore(handoff_check, clock=lambda: "2026-01-02T00:00:00.000000Z")
    assert await restarted.recover(selector) == result
    assert await restarted.submit(selector) == result
    assert not adapter.received
    async with store.engine.connect() as connection:
        for table in (
            "decision_commands",
            "decision_preparations",
            "decision_outcomes",
            "decision_outbox",
        ):
            raw, digest = (
                await connection.execute(text(f"SELECT document, storage_sha256 FROM {table}"))
            ).one()
            assert "schema_version" not in json.loads(raw)
            assert hash_bytes(raw) == digest
        assert (
            await connection.execute(text("SELECT count(*) FROM state_deltas"))
        ).scalar_one() == 1
        raw = (
            await connection.execute(text("SELECT document FROM decision_outcomes"))
        ).scalar_one()
        assert PolicyHandoffOutcome.model_validate_json(raw) == result


@pytest.mark.parametrize("phase", ["reservation", "finishing"])
async def test_uncertain_policy_commit_never_reroutes_or_dispatches(
    store, monkeypatch, phase
):
    commands, selector, handoff_check, adapter = await ready(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        table = (
            "decision_preparations" if phase == "reservation" else "decision_outcomes"
        )
        saved = (
            await transaction.connection.execute(text(f"SELECT count(*) FROM {table}"))
        ).scalar_one()
        await original(transaction)
        if saved == 1 and not lost:
            lost = True
            raise TimeoutError("synthetic lost acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(selector)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    handoff_check.adaptive.routing_rules.facts_from_state = lambda _: pytest.fail(
        "reading saved history ran the policy rules again"
    )
    if phase == "finishing":
        assert (await commands.recover(selector)).disposition == DECISION_COMMITTED
    else:
        with pytest.raises(CommitOutcomeUnknown):
            await commands.recover(selector)
        with pytest.raises(CommitOutcomeUnknown):
            await commands.submit(selector)
    assert not adapter.received


async def test_concurrent_policy_admission_has_one_original_commit_and_outbox(store):
    import asyncio

    commands, selector, handoff_check, adapter = await ready(store)
    other = PolicyHandoffStore(handoff_check, clock=commands._clock)
    results = await asyncio.gather(
        commands.submit(selector), other.submit(selector), return_exceptions=True
    )
    assert any(isinstance(result, PolicyHandoffOutcome) for result in results)
    assert all(
        isinstance(result, (PolicyHandoffOutcome, CommitOutcomeUnknown))
        for result in results
    )
    saved = await commands.recover(selector)
    assert saved.disposition == DECISION_COMMITTED
    for result in results:
        if isinstance(result, PolicyHandoffOutcome):
            assert result == saved
    async with store.engine.connect() as connection:
        for table in (
            "decision_commands",
            "decision_outcomes",
            "decision_outbox",
            "state_deltas",
        ):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 1
    assert not adapter.received


async def test_distinct_policy_execution_cannot_finalize_an_already_finish_head(
    store,
):
    from incident_platform.persistence.errors import PersistenceError

    commands, selector, handoff_check, adapter = await ready(store)
    original = await handoff_check.adaptive.inspect(selector.execution_id)
    await handoff_check.adaptive.start(
        "other-policy",
        original.basis.run_id,
        original.basis.incident_id,
        original.execution.trace_id,
    )
    history = await handoff_check.adaptive.route("other-policy")
    other = StopExecutionReference(
        service_id=handoff_check.adaptive.service_id,
        execution_id="other-policy",
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    winner = await commands.submit(selector)
    with pytest.raises(PersistenceError, match="active head changed"):
        await commands.submit(other)
    assert await commands.recover(selector) == winner
    async with store.engine.connect() as connection:
        for table in ("decision_commands", "decision_outbox", "state_deltas"):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 1
    assert not adapter.received
