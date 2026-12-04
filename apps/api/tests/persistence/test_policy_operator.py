"""Actual callable command over transaction-shaped fixtures; no real operator/DB claim."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from sqlalchemy.sql.dml import Insert
from test_policy_handoff import setup as policy_setup

from incident_platform.output.model import OutputKind
from incident_platform.persistence.decisions import policy_operator_commands
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    OperatorAuthorization,
)
from incident_platform.persistence.decisions.policy_operator_commands import PolicyOperatorStore
from incident_platform.persistence.decisions.policy_operator_records import (
    OPERATOR_ACTION_CANCELLED,
    OPERATOR_ACTION_FAILED,
    POLICY_OPERATOR_REQUEST_KIND,
    PolicyOperatorRequest,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.state.policy_handoff_state import (
    bind_policy_handoff_state,
    policy_bytes,
    policy_hash,
)


class SyntheticAuthorizer:
    """A separate in-memory service supplies the test operator grant."""

    def __init__(self, engine):
        self.engine, self.denied, self.calls, self.verifications = engine, False, 0, 0
        self.grants = {}
        self.after = None

    def authorize(self, request):
        self.calls += 1
        if self.denied:
            raise PersistenceError("OPERATOR_DENIED", "synthetic grant revoked")
        grant = OperatorAuthorization(
            authorization_id="grant-" + request.command_id,
            actor_id="synthetic-operator",
            source_id="operator_source",
            policy_version="allow_operator_review",
            request_hash=policy_hash(request),
        )
        self.grants[grant.authorization_id] = policy_bytes(grant)
        return grant

    def verify_on(self, connection, grant, request):
        self.verifications += 1
        assert connection.engine is self.engine.sync_engine and connection.in_transaction()
        if (
            self.denied
            or self.grants.get(grant.authorization_id) != policy_bytes(grant)
            or grant.request_hash != policy_hash(request)
        ):
            raise PersistenceError("OPERATOR_DENIED", "actual synthetic grant differs or revoked")
        if self.after:
            return self.after(connection, grant, request)
        return None


async def setup(monkeypatch, *, dt=False):
    policy, selector, handoff_check, adapter, db, storage, transaction = await policy_setup(
        monkeypatch, dt=dt
    )
    root = (await policy.submit(selector)).state
    authorizer = SyntheticAuthorizer(handoff_check.engine)

    @asynccontextmanager
    async def operator_transaction(engine):
        async with transaction(engine) as connection:

            class Wrapped:
                engine = connection.engine

                def in_transaction(self):
                    return connection.in_transaction()

                async def execute(self, statement):
                    return await connection.execute(statement)

                async def run_sync(self, function, *args):
                    sync = SimpleNamespace(engine=engine.sync_engine, in_transaction=lambda: True)
                    return function(sync, *args)

            yield Wrapped()

    monkeypatch.setattr(policy_operator_commands, "write_transaction", operator_transaction)
    monkeypatch.setattr(policy_operator_commands, "read_transaction", operator_transaction)
    commands = PolicyOperatorStore(
        policy, operators=authorizer, clock=lambda: "2026-01-01T00:00:01.000000Z"
    )
    request = PolicyOperatorRequest(
        schema_id=POLICY_OPERATOR_REQUEST_KIND,
        command_id="operator-first",
        before=bind_policy_handoff_state(root),
        decision="accept",
        reason="Synthetic acknowledgement only.",
        proposed_revision=None,
    )
    return commands, request, authorizer, root, adapter, db, storage


@pytest.mark.parametrize("decision", ["accept", "reject"])
async def test_operator_audit_keeps_policy_stop_and_empty_accepted_content(
    monkeypatch, decision
):
    commands, request, authorizer, root, adapter, db, _ = await setup(monkeypatch)
    request = request.model_copy(update={"decision": decision})
    result = await commands.submit(request)
    assert result.disposition == DECISION_COMMITTED and result.state.observation == root.observation
    assert result.state.observation.accepted_content is None
    assert result.state.active_basis == root.active_basis
    assert result.state.state_version == root.state_version + 1
    assert len(result.state.operator_audits) == 1
    assert authorizer.calls == 1 and authorizer.verifications == 3
    authorizer.denied = True
    assert await commands.recover(request) == result
    assert await commands.submit(request) == result
    assert authorizer.calls == 1 and not adapter.received
    assert len(db.rows["state_deltas"]) == len(db.rows["decision_outbox"]) == 2


@pytest.mark.parametrize("phase", ["authorize", "after_reservation", "after_outbox"])
async def test_revocation_cannot_append_audit(monkeypatch, phase):
    commands, request, auth, _, adapter, db, _ = await setup(monkeypatch)
    if phase == "authorize":
        auth.denied = True
    else:

        def after(table, statement):
            target = "decision_preparations" if phase == "after_reservation" else "decision_outbox"
            if table == target and isinstance(statement, Insert):
                auth.denied = True

        db.after = after
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(db.rows["state_deltas"]) == len(db.rows["decision_outbox"]) == 1
    assert not adapter.received


@pytest.mark.parametrize("fault", ["flag", "actor", "request", "hash"])
async def test_authorization_is_installed_exact_scope_not_returned_claim(monkeypatch, fault):
    commands, request, auth, _, _, db, _ = await setup(monkeypatch)

    def changed(connection, grant, selected):
        if fault == "flag":
            return True
        if fault == "actor":
            object.__setattr__(grant, "actor_id", "different_actor")
        elif fault == "request":
            object.__setattr__(selected, "reason", "changed intent")
        else:
            object.__setattr__(
                grant, "request_hash", grant.request_hash.model_copy(update={"value": "0" * 64})
            )
        return None

    auth.after = changed
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(db.rows["state_deltas"]) == 1


async def test_new_command_requires_exact_current_head_but_acknowledges_history(monkeypatch):
    commands, request, auth, _, _, db, _ = await setup(monkeypatch)
    first = await commands.submit(request)
    with pytest.raises(PersistenceError, match="head changed"):
        await commands.submit(request.model_copy(update={"command_id": "stale"}))
    second_request = request.model_copy(
        update={
            "command_id": "second",
            "before": bind_policy_handoff_state(first.state),
            "decision": "reject",
        }
    )
    second = await commands.submit(second_request)
    assert len(second.state.operator_audits) == 2
    auth.denied = True
    assert await commands.recover(request) == first
    assert await commands.recover(second_request) == second
    assert len(db.rows["state_deltas"]) == 3


@pytest.mark.parametrize("kind", [OutputKind.STATE, OutputKind.WITH_CONTEXT])
async def test_revision_keeps_proposed_bytes_not_accepted_replacement(monkeypatch, kind):
    from output_test_data import make_test_output

    from incident_platform.output.full_model import FullStructuredOutput
    from incident_platform.output.reference_output import CommonStructuredOutput
    from incident_platform.persistence.decisions.final_decision_commands import _document
    from incident_platform.persistence.decisions.policy_operator_records import (
        PolicyOperatorPreparation,
    )

    commands, request, _, root, adapter, db, storage = await setup(monkeypatch)
    doc = make_test_output(state=storage.state.model_dump(mode="json")).output
    doc["schema_id"] = kind
    if kind == OutputKind.WITH_CONTEXT:
        doc["raw_source_findings"] = []
    model = FullStructuredOutput if kind == OutputKind.STATE else CommonStructuredOutput
    proposed = model.model_validate(doc)
    request = request.model_copy(update={"decision": "revise", "proposed_revision": proposed})
    original = policy_bytes(request)
    result = await commands.submit(request)
    assert policy_bytes(request) == original
    assert (
        result.state.observation == root.observation
        and result.state.observation.accepted_content is None
    )
    prep = _document(db.rows["decision_preparations"][-1], PolicyOperatorPreparation)
    assert prep.delta.change.audit.proposed_revision.schema_id == kind
    assert db.rows["decision_commands"][-1]["document"] == original
    assert await commands.recover(request) == result and not adapter.received


@pytest.mark.parametrize("failure", ["ack", "cancel_ack"])
async def test_unknown_operator_commit_returns_only_original_outcome_on_recovery(
    monkeypatch, failure
):
    commands, request, auth, _, adapter, db, _ = await setup(monkeypatch)
    db.commits = 0  # SQL make_test_output fault-phase ordinal, not a runtime/model budget.
    db.fail = failure
    with pytest.raises((CommitOutcomeUnknown, asyncio.CancelledError)):
        await commands.submit(request)
    auth.denied = True
    result = await commands.recover(request)
    assert result.disposition == DECISION_COMMITTED and len(result.state.operator_audits) == 1
    assert await commands.submit(request) == result
    assert auth.calls == 1 and not adapter.received


async def test_unconfirmed_operator_request_reuses_grant_and_adds_no_state_change(monkeypatch):
    commands, request, auth, _, _, db, _ = await setup(monkeypatch)

    async def uncertain(*args):
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(commands, "_finish", uncertain)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    auth.denied = True
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.recover(request)
    assert auth.calls == 1 and len(db.rows["state_deltas"]) == 1


async def test_operator_cancellation_keeps_exception_without_late_audit(monkeypatch):
    commands, request, _, _, _, db, _ = await setup(monkeypatch)
    error = asyncio.CancelledError("original cancellation")

    def after(table, statement):
        if table == "decision_outbox" and isinstance(statement, Insert):
            raise error

    db.after = after
    with pytest.raises(asyncio.CancelledError) as caught:
        await commands.submit(request)
    assert caught.value is error
    assert len(db.rows["decision_outbox"]) == len(db.rows["state_deltas"]) == 1
    result = await commands.recover(request)
    assert result.disposition == OPERATOR_ACTION_CANCELLED and result.state is None


async def test_concurrent_same_intent_serializes_one_audit(monkeypatch):
    commands, request, auth, _, _, db, _ = await setup(monkeypatch)
    original = policy_operator_commands.write_transaction
    lock = asyncio.Lock()

    @asynccontextmanager
    async def serial(engine):
        async with lock, original(engine) as connection:
            yield connection

    monkeypatch.setattr(policy_operator_commands, "write_transaction", serial)
    first, second = await asyncio.gather(commands.submit(request), commands.submit(request))
    assert first == second and first.disposition == DECISION_COMMITTED
    assert auth.calls == 1 and len(db.rows["state_deltas"]) == 2


@pytest.mark.parametrize(
    "table,field",
    [
        ("decision_outcomes", "receipt_id"),
        ("state_versions", "producing_delta_id"),
        ("state_deltas", "from_state_version"),
        ("decision_outbox", "event_id"),
        ("decision_commands", "state_version"),
        ("commit_receipts", "delta_id"),
    ],
)
async def test_operator_recovery_checks_original_atomic_joins(monkeypatch, table, field):
    commands, request, _, _, _, db, _ = await setup(monkeypatch)
    await commands.submit(request)
    row = db.rows[table][-1]
    row[field] = 999 if field.endswith("version") else "wrong"
    with pytest.raises((PersistenceError, ValueError)):
        await commands.recover(request)


async def test_authorizer_changed_during_the_first_check_is_never_called(monkeypatch):
    commands, request, _, _, _, db, _ = await setup(monkeypatch)
    replacement = SyntheticAuthorizer(commands._engine)
    original = commands._current

    async def changed(*args):
        state = await original(*args)
        commands._operators = replacement
        return state

    monkeypatch.setattr(commands, "_current", changed)
    with pytest.raises(PersistenceError, match="command services changed"):
        await commands.submit(request)
    assert replacement.calls == 0 and len(db.rows["state_deltas"]) == 1


@pytest.mark.parametrize(
    "field,value",
    [("actor_id", "claimed"), ("authorization_id", "claimed"), ("schema_version", "unexpected_format")],
)
async def test_request_cannot_supply_actor_or_grant(monkeypatch, field, value):
    _, request, _, _, _, _, _ = await setup(monkeypatch)
    with pytest.raises(ValueError):
        PolicyOperatorRequest.model_validate({**request.model_dump(mode="json"), field: value})


async def test_changed_request_identity_and_foreign_revision_basis_rejected(monkeypatch):
    from output_test_data import make_test_output

    from incident_platform.output.full_model import FullStructuredOutput

    commands, request, _, _, _, db, storage = await setup(monkeypatch)
    result = await commands.submit(request)
    with pytest.raises(PersistenceError, match="another intent"):
        await commands.submit(request.model_copy(update={"reason": "changed"}))
    doc = make_test_output(state=storage.state.model_dump(mode="json")).output
    doc["basis"]["state"]["state_version"] += 1
    revision = FullStructuredOutput.model_validate(doc)
    other = request.model_copy(
        update={
            "command_id": "foreign-revision",
            "before": bind_policy_handoff_state(result.state),
            "decision": "revise",
            "proposed_revision": revision,
        }
    )
    with pytest.raises(PersistenceError, match="original incident state") as rejected:
        await commands.submit(other)
    assert rejected.value.code == "POLICY_OPERATOR_REVISION"
    assert len(db.rows["state_deltas"]) == 2


@pytest.mark.parametrize(
    "fault", ["async_authorize", "async_verify", "wrong_hash", "mutated_request"]
)
async def test_operator_admission_rejects_async_or_mismatched_permission(monkeypatch, fault):
    commands, request, auth, _, _, db, _ = await setup(monkeypatch)
    original = auth.authorize
    if fault == "async_authorize":

        async def asynchronous(request):
            pytest.fail("async authorization must not execute")

        auth.authorize = asynchronous
    elif fault == "async_verify":

        async def asynchronous(*args):
            pytest.fail("async authorization check must not execute")

        auth.verify_on = asynchronous
    else:

        def changed(selected):
            grant = original(selected)
            if fault == "wrong_hash":
                return grant.model_copy(
                    update={
                        "request_hash": grant.request_hash.model_copy(update={"value": "0" * 64})
                    }
                )
            object.__setattr__(selected, "reason", "reader changed the request")
            return grant

        auth.authorize = changed
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(db.rows["state_deltas"]) == 1


async def test_authorization_transaction_and_hash_are_actual_not_caller_flags(monkeypatch):
    commands, request, auth, _, _, _, _ = await setup(monkeypatch)
    grant = auth.authorize(request)
    with pytest.raises(PersistenceError, match="transaction"):
        commands._verify(SimpleNamespace(engine=object()), request, grant)
    connection = SimpleNamespace(engine=commands._engine.sync_engine, in_transaction=lambda: True)
    wrong = grant.model_copy(
        update={"request_hash": grant.request_hash.model_copy(update={"value": "0" * 64})}
    )
    with pytest.raises(PersistenceError, match="exact request"):
        commands._verify(connection, request, wrong)


async def test_operator_request_requires_a_matching_reader_and_result(monkeypatch):
    from incident_platform.persistence.decisions.final_decision_records import (
        DecisionCommandRequest,
    )
    from incident_platform.persistence.decisions.policy_handoff_records import PolicyHandoffRequest
    from incident_platform.persistence.decisions.policy_operator_records import (
        PolicyOperatorOutcome,
    )

    commands, request, _, _, _, _, _ = await setup(monkeypatch)
    for old in (DecisionCommandRequest, PolicyHandoffRequest):
        with pytest.raises(ValueError):
            old.model_validate(request.model_dump(mode="json"))
    with pytest.raises(ValueError):
        PolicyOperatorRequest.model_validate({**request.model_dump(mode="json"), "schema_version": "unexpected_format"})
    with pytest.raises(ValueError):
        PolicyOperatorRequest.model_validate(
            {**request.model_dump(mode="json"), "decision": "revise"}
        )
    result = await commands.submit(request)
    with pytest.raises(ValueError):
        PolicyOperatorOutcome.model_validate({**result.model_dump(mode="json"), "state": None})


@pytest.mark.parametrize("fault", ["missing_root", "state_hash", "missing_head"])
async def test_new_audit_requires_real_root_and_state(monkeypatch, fault):
    commands, request, auth, _, _, db, _ = await setup(monkeypatch)
    if fault == "missing_root":
        db.rows["decision_commands"].clear()
    elif fault == "missing_head":
        db.rows["incident_heads"].clear()
    else:
        db.rows["state_versions"][-1]["state_hash"] = "0" * 64
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert auth.calls == 0 and len(db.rows["state_deltas"]) == 1


async def test_same_intent_winner_is_returned_after_acquiring_head_lock(monkeypatch):
    commands, request, auth, _, _, db, _ = await setup(monkeypatch)
    result = await commands.submit(request)
    original = commands._known
    reads = 0

    async def first_miss(*args):
        nonlocal reads
        reads += 1
        return None if reads == 1 else await original(*args)

    monkeypatch.setattr(commands, "_known", first_miss)
    assert await commands.submit(request) == result
    assert reads == 2 and auth.calls == 1 and len(db.rows["state_deltas"]) == 2


async def test_operator_state_conflict_saves_no_audit_or_outbox_record(monkeypatch):
    commands, request, _, _, _, db, _ = await setup(monkeypatch)

    def after(table, statement):
        if table == "state_versions" and isinstance(statement, Insert):
            db.rows["incident_heads"][0]["state_version"] += 1

    db.after = after
    with pytest.raises(PersistenceError, match="CAS failed"):
        await commands.submit(request)
    assert len(db.rows["state_deltas"]) == len(db.rows["decision_outbox"]) == 1
    assert (await commands.recover(request)).disposition == OPERATOR_ACTION_FAILED


async def test_saving_a_failure_keeps_the_original_error(monkeypatch):
    commands, request, _, _, _, db, _ = await setup(monkeypatch)
    error = PersistenceError("ORIGINAL_FAILURE", "original")

    async def fail(*args):
        raise error

    async def retention(*args):
        raise PersistenceError("RETENTION_FAILURE", "unavailable")

    monkeypatch.setattr(commands, "_finish", fail)
    monkeypatch.setattr(commands, "_append_outcome", retention)
    with pytest.raises(PersistenceError) as caught:
        await commands.submit(request)
    assert caught.value is error
    assert "POLICY_OPERATOR_FAILURE_RETENTION_UNCERTAIN" in error.__notes__
    with pytest.raises(CommitOutcomeUnknown):
        await commands.recover(request)
    assert len(db.rows["state_deltas"]) == 1


def rewrite(row, model, transform):
    import json

    from incident_platform.common.content_hash import hash_bytes

    doc = json.loads(row["document"])
    transform(doc)
    row["document"] = policy_bytes(model.model_validate(doc))
    row["storage_sha256"] = hash_bytes(row["document"])


@pytest.mark.parametrize("field", ["command_id", "authorization_actor", "failed"])
async def test_rehashed_operator_metadata_must_join_actual_request_and_receipt(monkeypatch, field):
    from incident_platform.persistence.decisions.policy_operator_records import (
        PolicyOperatorOutcome,
        PolicyOperatorPreparation,
    )

    commands, request, _, _, _, db, _ = await setup(monkeypatch)
    await commands.submit(request)
    if field == "authorization_actor":
        rewrite(
            db.rows["decision_preparations"][-1],
            PolicyOperatorPreparation,
            lambda d: d["authorization"].update(actor_id="different-actor"),
        )
    else:
        row = db.rows["decision_outcomes"][-1]
        if field == "command_id":
            rewrite(row, PolicyOperatorOutcome, lambda d: d.update(command_id="unrelated"))
        else:
            rewrite(
                row,
                PolicyOperatorOutcome,
                lambda d: d.update(disposition="failed", state=None, failure_code="forged"),
            )
            row.update(disposition="failed", receipt_id=None)
    with pytest.raises(PersistenceError):
        await commands.recover(request)


async def test_preparation_mutation_after_reservation_cannot_publish_audit(monkeypatch):
    from incident_platform.persistence.decisions.policy_operator_records import (
        PolicyOperatorPreparation,
    )

    commands, request, _, _, _, db, _ = await setup(monkeypatch)

    def after(table, statement):
        if table == "decision_preparations" and isinstance(statement, Insert):
            rewrite(
                db.rows[table][-1],
                PolicyOperatorPreparation,
                lambda d: d["request_hash"].update(value="0" * 64),
            )

    db.after = after
    with pytest.raises(PersistenceError, match="original preparation changed"):
        await commands.submit(request)
    assert len(db.rows["state_deltas"]) == 1


@pytest.mark.parametrize("kind", ["audit_reference", "observation"])
async def test_historical_view_cannot_replace_issued_audit_or_original_policy(monkeypatch, kind):
    commands, request, _, _, _, _, _ = await setup(monkeypatch)
    result = await commands.submit(request)
    state = result.state
    if kind == "audit_reference":
        ref = state.operator_audits[0]
        state = state.model_copy(
            update={
                "operator_audits": (
                    ref.model_copy(
                        update={
                            "artifact_hash": ref.artifact_hash.model_copy(
                                update={"value": "0" * 64}
                            )
                        }
                    ),
                )
            }
        )
    else:
        state = state.model_copy(
            update={"observation": state.observation.model_copy(update={"provider_calls": 999})}
        )
    async with policy_operator_commands.read_transaction(commands._engine) as connection:
        with pytest.raises(PersistenceError):
            await commands._history(connection, state)


async def test_operator_authorization_is_distinct_from_historical_source_permission(monkeypatch):
    commands, request, auth, root, adapter, _, storage = await setup(monkeypatch, dt=True)
    storage.dt.policy.current_denied = True
    result = await commands.submit(request)
    assert result.disposition == DECISION_COMMITTED and result.state.observation == root.observation
    assert result.state.observation.accepted_content is None
    auth.denied = True
    assert await commands.recover(request) == result and not adapter.received
