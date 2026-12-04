"""Check how PostgreSQL saves a decision or staff handoff."""

import asyncio
from dataclasses import replace

import pytest
from output_test_data import handoff, make_test_output
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_storage_test_data import counter_delta, saved_state_bytes
from test_associations import register_record
from test_final_decision_checks import (
    execution_reference,
)
from test_final_incident_state import full_binding
from test_shared_output_acceptance import Assessor, policy

from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.acceptance import ACCEPTANCE_FAILED
from incident_platform.output.check_output_references import CommonSources
from incident_platform.output.model import OutputKind
from incident_platform.output.reference_acceptance import CommonAcceptanceBinding
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    SopResolverIdentity,
)
from incident_platform.persistence.decisions.final_decision_commands import (
    DecisionCommandStore,
    _digest,
    _wire,
)
from incident_platform.persistence.decisions.final_decision_history import (
    inspect_decision_history,
    read_decision_history,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_REQUEST,
    DECISION_REVIEW_CANCELLED,
    DECISION_REVIEW_FAILED,
    DecisionCommandRequest,
    OperatorAuthorization,
)
from incident_platform.persistence.errors import DECISION_EXECUTION_MISMATCH
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.sop.evaluation import load_sop_evaluation_json
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.final_state import (
    IncidentDecisionState,
    bind_incident_decision_state,
)
from incident_platform.state.finish_incident import apply_incident_decision_change
from incident_platform.state.loader import (
    IncidentStateValidationError,
    parse_incident_state,
)


class SyntheticDatabaseExecutionCheck:
    """A completed run record supplied by the test."""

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
                DECISION_EXECUTION_MISMATCH,
                "the saved run is incomplete or differs from the supplied context",
            )


async def installed_case(store, output_kind=OutputKind.STATE, assessor=None, operators=None, no_sop=False, value=None):
    value = make_test_output() if value is None else value
    for raw in value.sources.records.values():
        await register_record(store, strict_json_loads(raw))
    await store.register_source("final-sop", next(iter(value.sources.sops.values())))
    state = parse_incident_state(value.state)
    await store.register_incident(saved_state_bytes(state, "initial", None))
    ledger = SourceObservationStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            value.sources.resolver_id, value.sources.source_rules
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
            "final-source-read", "final-evaluation", original.input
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
    execution_check = SyntheticDatabaseExecutionCheck()
    if output_kind == OutputKind.STATE:
        binding = full_binding(value, judge)
        commands = DecisionCommandStore(
            ledger,
            service_id="synthetic-final-service",
            clock=lambda: "2026-10-25T07:00:00.000Z",
            completion_check=execution_check,
            state_review=binding,
            operators=operators,
        )
        intent = {
            "kind": OutputKind.STATE,
            "execution": execution_reference(),
            "candidate": value.output,
            "context": value.context,
            "policy": binding.bundle,
            "source_receipt_ids": receipt_ids,
        }
    else:
        value.output.update(schema_id=OutputKind.WITH_CONTEXT, raw_source_findings=[])
        bundle = policy()
        context = CommonOutputContext(
            schema_id="output_context",
            **value.context.model_dump(
                exclude={"policy", "handoff_decision_requested"}
            ),
            bundle=bundle,
        )
        commands = DecisionCommandStore(
            ledger,
            service_id="synthetic-final-service",
            clock=lambda: "2026-10-25T07:00:00.000Z",
            completion_check=execution_check,
            shared_review=CommonAcceptanceBinding(
                bundle, bundle.assessor, judge, CommonSources()
            ),
            operators=operators,
        )
        intent = {
            "kind": OutputKind.WITH_CONTEXT,
            "execution": execution_reference(),
            "candidate": value.output,
            "context": context,
            "source_receipt_ids": receipt_ids,
        }
    request = DecisionCommandRequest.model_validate(
        {
            "schema_id": DECISION_REQUEST,
            "command_id": "final-command",
            "delta_id": "final-delta",
            "event_id": "final-event",
            "service_id": "synthetic-final-service",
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


@pytest.mark.parametrize("output_kind", [OutputKind.STATE, OutputKind.WITH_CONTEXT])
async def test_accepted_decision_saves_an_event_to_send(
    store, output_kind
):
    commands, request, ledger, judge, state = await installed_case(store, output_kind)
    result = await commands.submit(request)
    assert result.disposition == DECISION_COMMITTED and isinstance(result.state, IncidentDecisionState)
    assert result.state.active_basis == bind_incident_state(state)
    assert result.state.state_version == state.state_version + 1
    assert await commands.current(state.run_id, state.incident_id) == result.state
    event = await commands.find_decision_to_send(request.event_id)
    assert event.delivery_status == "waiting_for_delivery" and event.state == bind_incident_decision_state(
        result.state
    )
    assert await commands.submit(request) == result and judge.calls == 1
    assert await commands.resume_prepared(request) == result and judge.calls == 1
    with pytest.raises(IncidentStateValidationError) as refused:
        await store.current_state(state.run_id, state.incident_id)
    assert any(item.loc == ("schema_id",) for item in refused.value.violations)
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


async def test_unfinished_decision_request_does_not_restart_or_send_an_event(store):
    commands, request, _, judge, state = await installed_case(store)
    await commands._reserve(
        request
    )  # Simulate the process stopping before it calls the model.
    with pytest.raises(PersistenceError) as repeated:
        await commands.submit(request)
    assert repeated.value.code == "DECISION_RESULT_UNKNOWN"
    with pytest.raises(PersistenceError) as recovery:
        await commands.resume_prepared(request)
    assert recovery.value.code == "DECISION_PREPARATION_UNAVAILABLE"
    assert await commands.outcome(request.command_id) is None
    assert await commands.find_decision_to_send(request.event_id) is None
    assert (
        await commands.current(state.run_id, state.incident_id) == state
        and judge.calls == 0
    )


async def test_restart_finishes_decision_preparation_without_calling_the_judge_again(store):
    commands, request, _, judge, state = await installed_case(store)
    _, created = await commands._reserve(request)
    preparation = await commands._prepare(request, created)
    await commands._save_preparation(request, preparation)
    restarted = DecisionCommandStore(
        commands._sources,
        service_id=request.service_id,
        clock=lambda: "2099-01-01T00:00:00.000Z",
        state_review=commands._state_review,
        completion_check=commands._completion_check,
    )
    result = await restarted.resume_prepared(request)
    assert result.disposition == DECISION_COMMITTED and judge.calls == 1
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
    with pytest.raises(PersistenceError, match="The latest incident state changed"):
        await task
    outcome = await commands.outcome(request.command_id)
    assert outcome.disposition == DECISION_REVIEW_FAILED and outcome.state is None
    assert await commands.find_decision_to_send(request.event_id) is None and judge.calls == 1


async def test_failed_outbox_insert_rolls_back_every_decision_publication_row(
    store, monkeypatch
):
    commands, request, _, judge, state = await installed_case(store)
    from sqlalchemy.ext.asyncio import AsyncConnection

    original = AsyncConnection.execute

    async def broken(connection, statement, *args, **kwargs):
        if (
            getattr(statement, "table", None) is not None
            and statement.table.name == "decision_outbox"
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
    assert await commands.find_decision_to_send(request.event_id) is None
    async with store.engine.connect() as connection:
        assert (
            await connection.execute(
                text(
                    "SELECT count(*) FROM state_deltas WHERE delta_id='final-delta'"
                )
            )
        ).scalar_one() == 0
    monkeypatch.setattr(AsyncConnection, "execute", original)
    assert (
        await commands.resume_prepared(request)
    ).disposition == DECISION_COMMITTED and judge.calls == 1


async def test_lost_decision_commit_reply_recovers_without_another_judge_call(
    store, monkeypatch
):
    commands, request, _, judge, _ = await installed_case(store)
    original, injected = AsyncTransaction.commit, False

    async def lost(transaction):
        nonlocal injected
        decision_state = (
            await transaction.connection.execute(
                text(
                    "SELECT count(*) FROM decision_outcomes WHERE command_id='final-command' AND disposition='committed'"
                )
            )
        ).scalar_one()
        await original(transaction)
        if decision_state and not injected:
            injected = True
            raise TimeoutError("Synthetic lost COMMIT acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", lost)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    saved = await commands.outcome(request.command_id)
    assert saved.disposition == DECISION_COMMITTED
    assert await commands.submit(request) == saved and judge.calls == 1
    assert (await commands.find_decision_to_send(request.event_id)).delivery_status == "waiting_for_delivery"


class SyntheticDatabaseAuditAuthority:
    """Test-only audit authorization; supplies no SOP/physical operational grant."""

    def authorize(self, request):
        return OperatorAuthorization(
            authorization_id="synthetic-auth",
            actor_id="synthetic-operator",
            source_id="synthetic-test-db",
            policy_version="allow_operator_review",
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
async def test_operator_audit_checks_grant_in_transaction_and_keeps_original_decision(
    store, decision
):
    authorization_check = SyntheticDatabaseAuditAuthority()
    commands, original, _, _, _ = await installed_case(store, operators=authorization_check)
    decision_state = (await commands.submit(original)).state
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
    operator = DecisionCommandRequest.model_validate(
        {
            "schema_id": DECISION_REQUEST,
            "command_id": "operator-command",
            "delta_id": "operator-delta",
            "event_id": "operator-event",
            "service_id": original.service_id,
            "reason": "Synthetic operator audit only.",
            "intent": {
                "kind": "operator",
                "before": bind_incident_decision_state(decision_state),
                "decision": decision,
                "proposed_revision": original.intent.candidate
                if decision == "revise"
                else None,
            },
        }
    )
    result = await commands.submit(operator)
    assert (
        result.state.final_decision == decision_state.final_decision
        and result.state.active_basis == decision_state.active_basis
    )
    assert result.state.state_version == decision_state.state_version + 1
    event = await commands.find_decision_to_send(operator.event_id)
    assert (
        event.operator_audit.actor_id == "synthetic-operator"
        and event.delivery_status == "waiting_for_delivery"
    )
    assert await commands.outcome(original.command_id) == await commands.submit(
        original
    )
    history = await read_decision_history(commands, decision_state.run_id, decision_state.incident_id)
    assert history.states[-1] == result.state and len(history.commands) == 2
    saved = next(item for item in history.commands if item.request.command_id == operator.command_id)
    assert saved.event_to_send.operator_audit == event.operator_audit
    delta = history.deltas[-1]
    altered_audit = delta.change.audit.model_copy(update={"reason": "Changed historical reason"})
    altered_delta = delta.model_copy(update={
        "change": delta.change.model_copy(update={"audit": altered_audit}),
    })
    altered_state = apply_incident_decision_change(history.states[-2], altered_delta)
    altered = replace(saved,
        preparation=saved.preparation.model_copy(update={"delta": altered_delta}),
        outcome=saved.outcome.model_copy(update={"state": altered_state}),
        event_to_send=saved.event_to_send.model_copy(update={
            "state": bind_incident_decision_state(altered_state), "operator_audit": altered_audit,
        }),
    )
    with pytest.raises(PersistenceError, match="audit differs from saved authorization"):
        inspect_decision_history(replace(history,
            states=(*history.states[:-1], altered_state),
            deltas=(*history.deltas[:-1], altered_delta),
            commands=tuple(altered if item is saved else item for item in history.commands),
        ))
    assert await read_decision_history(commands, decision_state.run_id, decision_state.incident_id) == history


async def test_operator_denial_rolls_back_finish_audit_and_event(store):
    commands, original, _, _, _ = await installed_case(
        store, operators=SyntheticDatabaseAuditAuthority()
    )
    decision_state = (await commands.submit(original)).state
    async with store.engine.begin() as connection:
        await connection.execute(
            text(
                "CREATE TABLE synthetic_audit_authority (authorization_id TEXT PRIMARY KEY, actor_id TEXT NOT NULL, allowed_decision TEXT NOT NULL)"
            )
        )
    request = DecisionCommandRequest.model_validate(
        {
            "schema_id": DECISION_REQUEST,
            "command_id": "denied-command",
            "delta_id": "denied-delta",
            "event_id": "denied-event",
            "service_id": original.service_id,
            "reason": "Synthetic denial only.",
            "intent": {
                "kind": "operator",
                "before": bind_incident_decision_state(decision_state),
                "decision": "accept",
                "proposed_revision": None,
            },
        }
    )
    with pytest.raises(PersistenceError, match="authorization absent"):
        await commands.submit(request)
    assert await commands.current(decision_state.run_id, decision_state.incident_id) == decision_state
    assert (await commands.outcome(request.command_id)).disposition == DECISION_REVIEW_FAILED
    assert await commands.find_decision_to_send(request.event_id) is None


async def test_cancellation_keeps_failure_observation_without_finish_or_delivery(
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
        outcome.disposition == DECISION_REVIEW_CANCELLED
        and outcome.failure_code == "DECISION_CANCELLED"
    )
    assert (
        outcome.state is None and await commands.find_decision_to_send(request.event_id) is None
    )
    assert await commands.current(state.run_id, state.incident_id) == state
    history = await read_decision_history(commands, state.run_id, state.incident_id)
    assert history.commands[0].outcome == outcome and history.receipts == ()


async def test_execution_drift_after_acceptance_rolls_back_decision_publication(store):
    commands, request, _, judge, state = await installed_case(store)
    _, created = await commands._reserve(request)
    prepared = await commands._prepare(request, created)
    await commands._save_preparation(request, prepared)
    async with store.engine.begin() as connection:
        await connection.execute(
            text("UPDATE synthetic_execution_authority SET completed=false")
        )
    with pytest.raises(PersistenceError, match="incomplete"):
        await commands.resume_prepared(request)
    assert (
        await commands.outcome(request.command_id)
    ).failure_code == DECISION_EXECUTION_MISMATCH
    assert await commands.current(state.run_id, state.incident_id) == state
    assert await commands.find_decision_to_send(request.event_id) is None
    assert judge.calls == 1


async def test_evidence_only_handoff_needs_no_fabricated_sop_evaluation(store):
    commands, request, _, _judge, state = await installed_case(store, no_sop=True)
    assert (
        request.intent.source_receipt_ids == ()
        and request.intent.context.sop_evaluations == ()
    )
    outcome = await commands.submit(request)
    assert (
        outcome.disposition == DECISION_COMMITTED
        and outcome.state.final_decision.outcome == HUMAN_HANDOFF
    )
    assert outcome.state.active_basis == bind_incident_state(state)
    assert (await commands.find_decision_to_send(request.event_id)).delivery_status == "waiting_for_delivery"


@pytest.mark.parametrize("mode", ["raise", "timeout"])
@pytest.mark.parametrize("recovery", [False, True])
async def test_failed_shared_acceptance_is_saved_as_failed_command(
    store, mode, recovery
):
    class Failing(Assessor):
        async def assess(self, claims):
            self.calls += 1
            if mode == "raise":
                raise RuntimeError("PRIVATE transport error detail")
            await asyncio.Event().wait()

    commands, request, _, judge, state = await installed_case(store, assessor=Failing())
    if recovery:
        _, created = await commands._reserve(request)
        preparation = await commands._prepare(request, created)
        assert preparation.acceptance.outcome == ACCEPTANCE_FAILED
        await commands._save_preparation(request, preparation)
        outcome = await commands.resume_prepared(request)
    else:
        outcome = await commands.submit(request)
    assert outcome.disposition == DECISION_REVIEW_FAILED
    assert outcome.failure_code == "DECISION_ACCEPTANCE_FAILED"
    assert outcome.state is None and judge.calls == 1
    history = await read_decision_history(commands, state.run_id, state.incident_id)
    assert history.commands[0].outcome == outcome and history.receipts == ()
    assert await commands.submit(request) == outcome and judge.calls == 1
    assert await commands.find_decision_to_send(request.event_id) is None
    assert await commands.current(state.run_id, state.incident_id) == state
    async with store.engine.connect() as connection:
        raw = (
            await connection.execute(
                text("SELECT document FROM decision_preparations WHERE command_id=:id"),
                {"id": request.command_id},
            )
        ).scalar_one()
    observed = strict_json_loads(bytes(raw))
    assert observed["acceptance"]["outcome"] == "failed"
    assert observed["assessment"] is None and observed["delta"] is None
    assert b"PRIVATE" not in bytes(raw) and b"PRIVATE" not in _wire(outcome)
