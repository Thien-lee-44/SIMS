"""Real database definitions; synthetic audit grants only, not locally executed."""

import asyncio

import pytest
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.policy_operator_commands import PolicyOperatorStore
from incident_platform.persistence.policy_operator_records import PolicyOperatorRequest
from incident_platform.persistence.terminal_records import OperatorAuthorization
from incident_platform.state.policy_terminal import bind_policy_terminal, policy_hash
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_policy_handoff_postgresql import ready


class DatabaseAuthority:
    """Locks a real synthetic grant row, never a production identity or physical grant."""

    def authorize(self, request):
        return OperatorAuthorization(
            authorization_id="synthetic-auth",
            actor_id="synthetic-operator",
            source_id="synthetic-db",
            policy_version="r1",
            request_hash=policy_hash(request),
        )

    def verify_on(self, connection, authorization, request):
        row = (
            connection.execute(
                text(
                    "SELECT actor_id, allowed_decision FROM synthetic_policy_authority WHERE authorization_id=:id FOR UPDATE"
                ),
                {"id": authorization.authorization_id},
            )
            .mappings()
            .one_or_none()
        )
        if row is None or (row["actor_id"], row["allowed_decision"]) != (
            authorization.actor_id,
            request.decision,
        ):
            raise PersistenceError("OPERATOR_DENIED", "synthetic DB audit grant absent")


async def operator_case(store):
    policy, selector, _, adapter = await ready(store)
    state = (await policy.submit(selector)).state
    async with store.engine.begin() as connection:
        await connection.execute(
            text(
                "CREATE TABLE synthetic_policy_authority (authorization_id text PRIMARY KEY, actor_id text NOT NULL, allowed_decision text NOT NULL)"
            )
        )
        await connection.execute(
            text(
                "INSERT INTO synthetic_policy_authority VALUES ('synthetic-auth','synthetic-operator','accept')"
            )
        )
    commands = PolicyOperatorStore(
        policy,
        operators=DatabaseAuthority(),
        clock=lambda: "2026-01-01T00:00:01.000000Z",
    )
    request = PolicyOperatorRequest(
        schema_id="policy_operator_request",
        schema_version="1.0.0",
        command_id="operator-audit",
        before=bind_policy_terminal(state),
        decision="accept",
        reason="Synthetic audit acknowledgement.",
        proposed_revision=None,
    )
    return commands, request, state, adapter


async def test_real_policy_operator_append_and_revoked_historical_recovery(store):
    commands, request, original, adapter = await operator_case(store)
    result = await commands.submit(request)
    assert (
        result.disposition == "committed"
        and result.state.observation == original.observation
    )
    assert result.state.observation.accepted_content is None
    async with store.engine.begin() as connection:
        await connection.execute(text("DELETE FROM synthetic_policy_authority"))
    assert await commands.recover(request) == result
    assert await commands.submit(request) == result
    denied = request.model_copy(
        update={"command_id": "denied", "before": bind_policy_terminal(result.state)}
    )
    with pytest.raises(PersistenceError, match="grant absent"):
        await commands.submit(denied)
    async with store.engine.connect() as connection:
        assert (
            await connection.execute(text("SELECT count(*) FROM state_deltas"))
        ).scalar_one() == 2
        assert (
            await connection.execute(text("SELECT count(*) FROM terminal_outbox"))
        ).scalar_one() == 2
    assert not adapter.received


async def test_real_concurrent_policy_operator_intent_has_single_audit(store):
    commands, request, _, adapter = await operator_case(store)
    results = await asyncio.gather(
        commands.submit(request), commands.submit(request), return_exceptions=True
    )
    result = await commands.recover(request)
    assert result.disposition == "committed"
    assert all(
        item == result or isinstance(item, CommitOutcomeUnknown) for item in results
    )
    async with store.engine.connect() as connection:
        assert (
            await connection.execute(text("SELECT count(*) FROM state_deltas"))
        ).scalar_one() == 2
    assert not adapter.received


@pytest.mark.parametrize("phase", ["reservation", "publication"])
async def test_real_unknown_policy_operator_commit_retains_original_owner_outcome(
    store, monkeypatch, phase
):
    commands, request, _, adapter = await operator_case(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        table = (
            "terminal_preparations" if phase == "reservation" else "terminal_outcomes"
        )
        count = (
            await transaction.connection.execute(
                text(f"SELECT count(*) FROM {table} WHERE command_id='operator-audit'")
            )
        ).scalar_one()
        await original(transaction)
        if count and not lost:
            lost = True
            raise TimeoutError("synthetic lost acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    if phase == "publication":
        assert (await commands.recover(request)).disposition == "committed"
    else:
        with pytest.raises(CommitOutcomeUnknown):
            await commands.recover(request)
        with pytest.raises(CommitOutcomeUnknown):
            await commands.submit(request)
    assert not adapter.received
