"""Real PostgreSQL terminal command definitions; synthetic assessors, no physical grant.

This explicit suite requires TEST_DATABASE_URL. Unit probes are not a substitute
for executing these transactional/locking/restart checks on PostgreSQL.
"""

import asyncio
from dataclasses import replace

import pytest
from full_output_fixtures import fixture, handoff
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_validator import CommonSources
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    SopResolverIdentity,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.terminal_commands import (
    TerminalCommandStore,
    _digest,
    _wire,
)
from incident_platform.persistence.terminal_history import (
    inspect_terminal_history,
    read_terminal_history,
)
from incident_platform.persistence.terminal_records import (
    OperatorAuthorization,
    TerminalCommandRequest,
)
from incident_platform.sop.evaluation import load_sop_evaluation_json
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.terminal import TerminalState, bind_terminal_state
from incident_platform.state.terminal_transition import apply_terminal_delta
from persistence_fixtures import counter_delta, snapshot_bytes
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_associations import register_record
from test_common_output3 import Assessor, policy
from test_terminal_command_boundaries import (
    execution_reference,
)
from test_terminal_state import full_binding


class SyntheticDatabaseExecutionOwner:
    """Test-only independently retained completed execution, never a real runner."""

    def verify_on(self, connection, request):
        row = (
            connection.execute(
                text(
                    "SELECT intent, completed FROM synthetic_execution_authority WHERE execution_id=:id FOR SHARE"
                ),
                {"id": request.intent.execution.execution_id},
            )
            .mappings()
            .one_or_none()
        )
        if (
            row is None
            or row["completed"] is not True
            or row["intent"] != _wire(request.intent).decode()
        ):
            raise PersistenceError(
                "TERMINAL_EXECUTION_MISMATCH",
                "owned execution is incomplete or differs from context",
            )


async def installed_case(store, version=2, assessor=None, operators=None, no_sop=False, value=None):
    value = fixture() if value is None else value
    for raw in value.sources.records.values():
        await register_record(store, strict_json_loads(raw))
    await store.retain_source("terminal-sop", next(iter(value.sources.sops.values())))
    state = parse_incident_state(value.state)
    await store.register_incident(snapshot_bytes(state, "initial", None))
    ledger = SourceObservationStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            value.sources.resolver_id, value.sources.resolver_rules_version
        ),
        dt_verification=None,
    )
    receipt_ids = []
    if no_sop:
        handoff(value)
        value.context_update(sop_evaluations=[])
    else:
        original = load_sop_evaluation_json(
            next(iter(value.sources.history.evaluations.values()))
        )
        receipt = await ledger.observe_sop(
            "terminal-owned-source", "terminal-evaluation", original.input
        )
        for claim in (
            *value.output["assessment"]["claims"],
            *value.output["proposed_actions"],
        ):
            for citation in claim["sop_refs"]:
                citation["evaluation"] = receipt.reference.model_dump(mode="json")
        value.context_update(sop_evaluations=[receipt.reference])
        receipt_ids = [receipt.receipt_id]
    judge = assessor or Assessor()
    execution_owner = SyntheticDatabaseExecutionOwner()
    if version == 2:
        binding = full_binding(value, judge)
        commands = TerminalCommandStore(
            ledger,
            service_id="synthetic-terminal-service",
            clock=lambda: "2026-10-25T07:00:00.000Z",
            execution_owner=execution_owner,
            full_output_analysis=binding,
            operators=operators,
        )
        intent = {
            "kind": "output2",
            "execution": execution_reference(),
            "candidate": value.output,
            "context": value.context,
            "policy": binding.bundle,
            "source_receipt_ids": receipt_ids,
        }
    else:
        value.output.update(schema_version="3.0.0", raw_source_findings=[])
        bundle = policy()
        context = CommonOutputContext(
            schema_id="output_acceptance_context",
            schema_version="1.0.0",
            **value.context.model_dump(
                exclude={"policy", "handoff_decision_requested"}
            ),
            bundle=bundle,
        )
        commands = TerminalCommandStore(
            ledger,
            service_id="synthetic-terminal-service",
            clock=lambda: "2026-10-25T07:00:00.000Z",
            execution_owner=execution_owner,
            output3=CommonAcceptanceBinding(
                bundle, bundle.assessor, judge, CommonSources()
            ),
            operators=operators,
        )
        intent = {
            "kind": "output3",
            "execution": execution_reference(),
            "candidate": value.output,
            "context": context,
            "source_receipt_ids": receipt_ids,
        }
    request = TerminalCommandRequest.model_validate(
        {
            "schema_id": "terminal_command_request",
            "schema_version": "1.0.0",
            "command_id": "terminal-command",
            "delta_id": "terminal-delta",
            "event_id": "terminal-event",
            "service_id": "synthetic-terminal-service",
            "reason": "Synthetic backend integration only.",
            "intent": intent,
        }
    )
    async with store.engine.begin() as connection:
        await connection.execute(
            text(
                "CREATE TABLE synthetic_execution_authority (execution_id TEXT PRIMARY KEY, intent TEXT NOT NULL, completed BOOLEAN NOT NULL)"
            )
        )
        await connection.execute(
            text("INSERT INTO synthetic_execution_authority VALUES (:id,:intent,true)"),
            {
                "id": request.intent.execution.execution_id,
                "intent": _wire(request.intent).decode(),
            },
        )
    return commands, request, ledger, judge, state


@pytest.mark.parametrize("version", [2, 3])
async def test_real_owned_acceptance_atomically_commits_terminal_and_pending_outbox(
    store, version
):
    commands, request, ledger, judge, state = await installed_case(store, version)
    result = await commands.submit(request)
    assert result.disposition == "committed" and isinstance(result.state, TerminalState)
    assert result.state.active_basis == bind_incident_state(state)
    assert result.state.state_version == state.state_version + 1
    assert await commands.current(state.run_id, state.incident_id) == result.state
    event = await commands.pending_event(request.event_id)
    assert event.delivery_status == "pending" and event.state == bind_terminal_state(
        result.state
    )
    assert await commands.submit(request) == result and judge.calls == 1
    assert await commands.resume_prepared(request) == result and judge.calls == 1
    with pytest.raises(EnvelopeError):
        await store.current_state(state.run_id, state.incident_id)
    # Original State n remains legitimate historical evidence, never current n+1.
    view = await ledger.load_verified_view(
        request.intent.source_receipt_ids, request.before, position="historical"
    )
    assert view.basis == request.before and view.position_at_read == "historical"
    with pytest.raises(PersistenceError, match="current State"):
        await ledger.load_verified_view(
            request.intent.source_receipt_ids, request.before, position="current"
        )
    with pytest.raises(PersistenceError, match="different intent"):
        await commands.submit(
            request.model_copy(update={"reason": "Changed caller intent."})
        )


async def test_unresolved_reservation_never_redispatches_or_becomes_a_receipt(store):
    commands, request, _, judge, state = await installed_case(store)
    await commands._reserve(
        request
    )  # Explicit process-loss boundary, before inference.
    with pytest.raises(PersistenceError, match="never redispatch"):
        await commands.submit(request)
    with pytest.raises(PersistenceError, match="never redispatch"):
        await commands.resume_prepared(request)
    assert await commands.outcome(request.command_id) is None
    assert await commands.pending_event(request.event_id) is None
    assert (
        await commands.current(state.run_id, state.incident_id) == state
        and judge.calls == 0
    )


async def test_owned_preparation_restart_finishes_without_second_semantic_call(store):
    commands, request, _, judge, state = await installed_case(store)
    _, created = await commands._reserve(request)
    preparation = await commands._prepare(request, created)
    await commands._retain_preparation(request, preparation)
    restarted = TerminalCommandStore(
        commands._sources,
        service_id=request.service_id,
        clock=lambda: "2099-01-01T00:00:00.000Z",
        full_output_analysis=commands._output2,
        execution_owner=commands._execution_owner,
    )
    result = await restarted.resume_prepared(request)
    assert result.disposition == "committed" and judge.calls == 1
    assert result.state.active_basis == bind_incident_state(state)


async def test_concurrent_head_change_cannot_be_rebased_after_assessment(store):
    entered, release = asyncio.Event(), asyncio.Event()

    class Paused(Assessor):
        async def assess(self, claims):
            entered.set()
            await release.wait()
            return await super().assess(claims)

    commands, request, _, judge, state = await installed_case(store, assessor=Paused())
    task = asyncio.create_task(commands.submit(request))
    await entered.wait()
    await store.commit_delta(
        request.before,
        counter_delta(state.state_version, delta_id="concurrent-delta"),
        receipt_id="concurrent",
    )
    release.set()
    with pytest.raises(PersistenceError, match="head changed"):
        await task
    outcome = await commands.outcome(request.command_id)
    assert outcome.disposition == "failed" and outcome.state is None
    assert await commands.pending_event(request.event_id) is None and judge.calls == 1


async def test_failed_outbox_insert_rolls_back_every_terminal_publication_row(
    store, monkeypatch
):
    commands, request, _, judge, state = await installed_case(store)
    from sqlalchemy.ext.asyncio import AsyncConnection

    original = AsyncConnection.execute

    async def broken(connection, statement, *args, **kwargs):
        if (
            getattr(statement, "table", None) is not None
            and statement.table.name == "terminal_outbox"
            and statement.is_insert
        ):
            raise PersistenceError(
                "SYNTHETIC_OUTBOX_FAILURE", "Test-only insertion failure"
            )
        return await original(connection, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncConnection, "execute", broken)
    with pytest.raises(PersistenceError, match="insertion failure"):
        await commands.submit(request)
    assert await commands.current(state.run_id, state.incident_id) == state
    assert await commands.outcome(request.command_id) is None
    assert await commands.pending_event(request.event_id) is None
    async with store.engine.connect() as connection:
        assert (
            await connection.execute(
                text(
                    "SELECT count(*) FROM state_deltas WHERE delta_id='terminal-delta'"
                )
            )
        ).scalar_one() == 0
    monkeypatch.setattr(AsyncConnection, "execute", original)
    assert (
        await commands.resume_prepared(request)
    ).disposition == "committed" and judge.calls == 1


async def test_lost_terminal_commit_ack_is_reconciled_without_redispatch(
    store, monkeypatch
):
    commands, request, _, judge, _ = await installed_case(store)
    original, injected = AsyncTransaction.commit, False

    async def lost(transaction):
        nonlocal injected
        terminal = (
            await transaction.connection.execute(
                text(
                    "SELECT count(*) FROM terminal_outcomes WHERE command_id='terminal-command' AND disposition='committed'"
                )
            )
        ).scalar_one()
        await original(transaction)
        if terminal and not injected:
            injected = True
            raise TimeoutError("Synthetic lost COMMIT acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", lost)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    retained = await commands.outcome(request.command_id)
    assert retained.disposition == "committed"
    assert await commands.submit(request) == retained and judge.calls == 1
    assert (await commands.pending_event(request.event_id)).delivery_status == "pending"


class SyntheticDatabaseAuditAuthority:
    """Test-only audit authorization; supplies no SOP/physical operational grant."""

    def authorize(self, request):
        return OperatorAuthorization(
            authorization_id="synthetic-auth",
            actor_id="synthetic-operator",
            source_id="synthetic-test-db",
            policy_version="r1",
            request_hash=_digest(_wire(request)),
        )

    def verify_on(self, connection, authorization, request):
        row = (
            connection.execute(
                text(
                    "SELECT actor_id, allowed_decision FROM synthetic_audit_authority WHERE authorization_id=:id FOR UPDATE"
                ),
                {"id": authorization.authorization_id},
            )
            .mappings()
            .one_or_none()
        )
        if row is None or (row["actor_id"], row["allowed_decision"]) != (
            authorization.actor_id,
            request.intent.decision,
        ):
            raise PersistenceError(
                "OPERATOR_DENIED", "Synthetic audit authorization absent"
            )


@pytest.mark.parametrize("decision", ["accept", "reject", "revise"])
async def test_operator_audit_uses_independent_transaction_owner_and_preserves_original(
    store, decision
):
    owner = SyntheticDatabaseAuditAuthority()
    commands, original, _, _, _ = await installed_case(store, operators=owner)
    terminal = (await commands.submit(original)).state
    async with store.engine.begin() as connection:
        await connection.execute(
            text(
                "CREATE TABLE synthetic_audit_authority (authorization_id TEXT PRIMARY KEY, actor_id TEXT NOT NULL, allowed_decision TEXT NOT NULL)"
            )
        )
        await connection.execute(
            text(
                "INSERT INTO synthetic_audit_authority VALUES ('synthetic-auth','synthetic-operator',:decision)"
            ),
            {"decision": decision},
        )
    operator = TerminalCommandRequest.model_validate(
        {
            "schema_id": "terminal_command_request",
            "schema_version": "1.0.0",
            "command_id": "operator-command",
            "delta_id": "operator-delta",
            "event_id": "operator-event",
            "service_id": original.service_id,
            "reason": "Synthetic operator audit only.",
            "intent": {
                "kind": "operator",
                "before": bind_terminal_state(terminal),
                "decision": decision,
                "proposed_revision": original.intent.candidate
                if decision == "revise"
                else None,
            },
        }
    )
    result = await commands.submit(operator)
    assert (
        result.state.terminal == terminal.terminal
        and result.state.active_basis == terminal.active_basis
    )
    assert result.state.state_version == terminal.state_version + 1
    event = await commands.pending_event(operator.event_id)
    assert (
        event.operator_audit.actor_id == "synthetic-operator"
        and event.delivery_status == "pending"
    )
    assert await commands.outcome(original.command_id) == await commands.submit(
        original
    )
    history = await read_terminal_history(commands, terminal.run_id, terminal.incident_id)
    assert history.states[-1] == result.state and len(history.commands) == 2
    assert history.commands[0].pending_event.operator_audit == event.operator_audit
    retained = history.commands[0]
    delta = history.deltas[-1]
    altered_audit = delta.change.audit.model_copy(update={"reason": "Changed historical reason"})
    altered_delta = delta.model_copy(update={
        "change": delta.change.model_copy(update={"audit": altered_audit}),
    })
    altered_state = apply_terminal_delta(history.states[-2], altered_delta)
    altered = replace(retained,
        preparation=retained.preparation.model_copy(update={"delta": altered_delta}),
        outcome=retained.outcome.model_copy(update={"state": altered_state}),
        pending_event=retained.pending_event.model_copy(update={
            "state": bind_terminal_state(altered_state), "operator_audit": altered_audit,
        }),
    )
    with pytest.raises(PersistenceError, match="audit differs"):
        inspect_terminal_history(replace(history,
            states=(*history.states[:-1], altered_state),
            deltas=(*history.deltas[:-1], altered_delta),
            commands=(altered, *history.commands[1:]),
        ))
    assert await read_terminal_history(commands, terminal.run_id, terminal.incident_id) == history


async def test_operator_denial_rolls_back_terminal_audit_and_event(store):
    commands, original, _, _, _ = await installed_case(
        store, operators=SyntheticDatabaseAuditAuthority()
    )
    terminal = (await commands.submit(original)).state
    async with store.engine.begin() as connection:
        await connection.execute(
            text(
                "CREATE TABLE synthetic_audit_authority (authorization_id TEXT PRIMARY KEY, actor_id TEXT NOT NULL, allowed_decision TEXT NOT NULL)"
            )
        )
    request = TerminalCommandRequest.model_validate(
        {
            "schema_id": "terminal_command_request",
            "schema_version": "1.0.0",
            "command_id": "denied-command",
            "delta_id": "denied-delta",
            "event_id": "denied-event",
            "service_id": original.service_id,
            "reason": "Synthetic denial only.",
            "intent": {
                "kind": "operator",
                "before": bind_terminal_state(terminal),
                "decision": "accept",
                "proposed_revision": None,
            },
        }
    )
    with pytest.raises(PersistenceError, match="authorization absent"):
        await commands.submit(request)
    assert await commands.current(terminal.run_id, terminal.incident_id) == terminal
    assert (await commands.outcome(request.command_id)).disposition == "failed"
    assert await commands.pending_event(request.event_id) is None


async def test_cancellation_preserves_failure_observation_without_terminal_or_delivery(
    store,
):
    entered = asyncio.Event()

    class Paused(Assessor):
        async def assess(self, claims):
            entered.set()
            await asyncio.Event().wait()

    commands, request, _, _, state = await installed_case(store, assessor=Paused())
    task = asyncio.create_task(commands.submit(request))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    outcome = await commands.outcome(request.command_id)
    assert (
        outcome.disposition == "cancelled"
        and outcome.failure_code == "TERMINAL_CANCELLED"
    )
    assert (
        outcome.state is None and await commands.pending_event(request.event_id) is None
    )
    assert await commands.current(state.run_id, state.incident_id) == state
    history = await read_terminal_history(commands, state.run_id, state.incident_id)
    assert history.commands[0].outcome == outcome and history.receipts == ()


async def test_execution_drift_after_acceptance_rolls_back_terminal_publication(store):
    commands, request, _, judge, state = await installed_case(store)
    _, created = await commands._reserve(request)
    prepared = await commands._prepare(request, created)
    await commands._retain_preparation(request, prepared)
    async with store.engine.begin() as connection:
        await connection.execute(
            text("UPDATE synthetic_execution_authority SET completed=false")
        )
    with pytest.raises(PersistenceError, match="incomplete"):
        await commands.resume_prepared(request)
    assert (
        await commands.outcome(request.command_id)
    ).failure_code == "TERMINAL_EXECUTION_MISMATCH"
    assert await commands.current(state.run_id, state.incident_id) == state
    assert await commands.pending_event(request.event_id) is None
    assert judge.calls == 1


async def test_evidence_only_handoff_needs_no_fabricated_sop_evaluation(store):
    commands, request, _, _judge, state = await installed_case(store, no_sop=True)
    assert (
        request.intent.source_receipt_ids == ()
        and request.intent.context.sop_evaluations == ()
    )
    outcome = await commands.submit(request)
    assert (
        outcome.disposition == "committed"
        and outcome.state.terminal.outcome == "human_handoff"
    )
    assert outcome.state.active_basis == bind_incident_state(state)
    assert (await commands.pending_event(request.event_id)).delivery_status == "pending"


@pytest.mark.parametrize("mode", ["raise", "timeout"])
@pytest.mark.parametrize("recovery", [False, True])
async def test_failed_shared_acceptance_is_retained_as_failed_command(
    store, mode, recovery
):
    class Failing(Assessor):
        async def assess(self, claims):
            self.calls += 1
            if mode == "raise":
                raise RuntimeError("PRIVATE transport diagnostic")
            await asyncio.Event().wait()

    commands, request, _, judge, state = await installed_case(store, assessor=Failing())
    if recovery:
        _, created = await commands._reserve(request)
        preparation = await commands._prepare(request, created)
        assert preparation.acceptance.outcome == "failed"
        await commands._retain_preparation(request, preparation)
        outcome = await commands.resume_prepared(request)
    else:
        outcome = await commands.submit(request)
    assert outcome.disposition == "failed"
    assert outcome.failure_code == "TERMINAL_ACCEPTANCE_FAILED"
    assert outcome.state is None and judge.calls == 1
    history = await read_terminal_history(commands, state.run_id, state.incident_id)
    assert history.commands[0].outcome == outcome and history.receipts == ()
    assert await commands.submit(request) == outcome and judge.calls == 1
    assert await commands.pending_event(request.event_id) is None
    assert await commands.current(state.run_id, state.incident_id) == state
    async with store.engine.connect() as connection:
        raw = (
            await connection.execute(
                text("SELECT document FROM terminal_preparations WHERE command_id=:id"),
                {"id": request.command_id},
            )
        ).scalar_one()
    observed = strict_json_loads(bytes(raw))
    assert observed["acceptance"]["outcome"] == "failed"
    assert observed["assessment"] is None and observed["delta"] is None
    assert b"PRIVATE" not in bytes(raw) and b"PRIVATE" not in _wire(outcome)
