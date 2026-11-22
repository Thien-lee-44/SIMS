"""Real a7 owner and SQL-shape command tests; not PostgreSQL/model evidence."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy.sql.dml import Insert, Update
from test_adaptive_router import facts
from test_owned_adaptive_admission import installed
from test_owned_five_roles import reply

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.output.policy_handoff import PolicyHandoffProfile, StopExecutionReference
from incident_platform.persistence import (
    adaptive_store,
    policy_handoff_commands,
    policy_handoff_owner,
    role_tool_store,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.policy_handoff_commands import PolicyHandoffStore
from incident_platform.persistence.policy_handoff_owner import AdaptivePolicyStopOwner
from incident_platform.persistence.records import storage_digest
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.policy_terminal import load_policy_terminal_state, policy_bytes
from incident_platform.state.terminal import load_terminal_delta, load_terminal_state


def profile():
    return PolicyHandoffProfile(
        schema_id="system_handoff_profile",
        schema_version="1.0.0",
        capability="owned-policy-stop-no-assessment-r1",
        policy_id="synthetic-stop",
        policy_version="r1",
        operator_decision_requested="Review unresolved synthetic incident.",
    )


async def setup(monkeypatch, *, sourceful=False, dt=False):
    adaptive, storage, _, adapter, _ = await installed(
        monkeypatch,
        derive=None if sourceful else lambda state: facts(state, handoff_required="unknown"),
    )
    if sourceful:
        original_generate = adapter.generate

        async def scripted(request):
            adapter._replies.append(reply(request, request_tool=not adapter.received))
            return await original_generate(request)

        adapter.generate = scripted
        await adaptive.route("adaptive")
        await adaptive.run_pending("adaptive")
    execution_id = "adaptive"
    if dt:
        from test_digital_twin_context import _environment

        from incident_platform.digital_twin.canonical import canonical_dt_snapshot_bytes
        from incident_platform.persistence.associations import artifact_identity
        from incident_platform.persistence.observation_records import SourceObservationReceipt
        from incident_platform.persistence.observation_view import VerifiedObservationView

        env = _environment(state=bind_incident_state(storage.state))
        env.sources.state = storage.state
        context = env.service.retrieve(env.query)
        _, reference, basis = artifact_identity(context)
        receipt = SourceObservationReceipt("owned-dt", basis, reference, context, b"{}")
        # Scripted ledger fixture, not a DB-issued receipt.
        storage.sources[receipt.receipt_id] = receipt
        storage.dt = env

        async def current_view(connection, ids, expected, *, position):
            assert ids == (receipt.receipt_id,) and expected == basis and position == "current"
            view = VerifiedObservationView(
                receipts=(receipt,),
                basis=basis,
                state=canonical_incident_state_bytes(storage.state),
                snapshots={
                    (
                        env.query.snapshot.dt_snapshot_id,
                        env.query.snapshot.dt_snapshot_version,
                    ): canonical_dt_snapshot_bytes(env.snapshot)
                },
                readers=(),
                position=position,
                policy=env.policy,
                clock=lambda: "2026-10-24T03:00:10Z",
                new_context_id=lambda: "unused",
            )
            view.context_service.verify_retained(reference)
            return view

        monkeypatch.setattr(adaptive.sources, "load_verified_view_on", current_view)
        execution_id = "adaptive-dt"
        await adaptive.start(
            execution_id,
            storage.state.run_id,
            storage.state.incident_id,
            "parent-trace",
            source_receipt_ids=(receipt.receipt_id,),
        )
    history = await adaptive.route(execution_id)
    monkeypatch.setattr(policy_handoff_owner, "_known", role_tool_store._known)
    selector = StopExecutionReference(
        owner_id=adaptive.owner_id,
        execution_id=execution_id,
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    owner = AdaptivePolicyStopOwner(adaptive, profile())
    command = PolicyHandoffStore(owner, clock=lambda: "2026-01-01T00:00:00.000000Z")
    raw = canonical_incident_state_bytes(storage.state)
    initial = {
        "run_id": storage.state.run_id,
        "incident_id": storage.state.incident_id,
        "state_version": storage.state.state_version,
        "producing_delta_id": None,
        "document": raw,
        "storage_sha256": storage_digest(raw),
        "state_hash": bind_incident_state(storage.state).state_hash.value,
    }
    db = SimpleNamespace(
        rows={
            "state_versions": [initial],
            "incident_heads": [
                {
                    "run_id": storage.state.run_id,
                    "incident_id": storage.state.incident_id,
                    "state_version": storage.state.state_version,
                }
            ],
        },
        commits=0,
        fail=None,
        after=None,
    )
    original_transaction = adaptive_store.write_transaction

    class Result:
        def __init__(self, rows=(), rowcount=0):
            self.rows, self.rowcount = list(rows), rowcount

        def mappings(self):
            return self

        def one_or_none(self):
            assert len(self.rows) <= 1
            return self.rows[0] if self.rows else None

        def one(self):
            assert len(self.rows) == 1
            return self.rows[0]

        def all(self):
            return self.rows

    def filtered(rows, params):
        for key, item in params.items():
            column = key.rsplit("_", 1)[0]
            if rows and column in rows[0]:
                rows = [r for r in rows if r[column] == item]
        return rows

    class Connection:
        engine = owner.engine

        def __init__(self, delegate):
            self.delegate = delegate

        def in_transaction(self):
            return True

        async def execute(self, statement):
            table = (
                statement.table.name
                if isinstance(statement, (Insert, Update))
                else statement.get_final_froms()[0].name
            )
            if table not in {
                "terminal_commands",
                "terminal_preparations",
                "terminal_outcomes",
                "terminal_outbox",
                "state_deltas",
                "state_versions",
                "incident_heads",
                "commit_receipts",
            }:
                return await self.delegate.execute(statement)
            params = statement.compile().params
            if isinstance(statement, Insert):
                db.rows.setdefault(table, []).append(dict(params))
                result = Result(rowcount=1)
            elif isinstance(statement, Update):
                matches = filtered(
                    db.rows[table], {k: v for k, v in params.items() if k.endswith("_1")}
                )
                for row in matches:
                    row["state_version"] = params["state_version"]
                result = Result(rowcount=len(matches))
            else:
                result = Result(filtered(db.rows.get(table, []), params))
            if db.after:
                db.after(table, statement)
            return result

    @asynccontextmanager
    async def transaction(engine):
        before = deepcopy(db.rows)
        async with original_transaction(engine) as delegate:
            try:
                yield Connection(delegate)
                db.commits += 1
                if db.fail == "ack" and db.commits == 2:
                    raise CommitOutcomeUnknown()
                if db.fail == "cancel_ack" and db.commits == 2:
                    exc = asyncio.CancelledError()
                    exc.add_note("COMMIT_OUTCOME_UNKNOWN")
                    raise exc
            except CommitOutcomeUnknown:
                raise
            except BaseException as exc:
                if "COMMIT_OUTCOME_UNKNOWN" not in getattr(exc, "__notes__", ()):
                    db.rows = before
                raise

    monkeypatch.setattr(policy_handoff_commands, "write_transaction", transaction)
    monkeypatch.setattr(policy_handoff_commands, "read_transaction", transaction)
    return command, selector, owner, adapter, db, storage, transaction


async def test_actual_owned_a7_creates_policy_delta_outbox_without_model_or_candidate(monkeypatch):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)
    original = await owner.adaptive.inspect("adaptive")
    result = await command.submit(selector)
    assert result.disposition == "committed"
    assert result.state.terminal_kind == "system_policy_handoff"
    assert result.state.observation.accepted_content is None
    assert result.state.observation.semantic_assessment_status == "not_performed"
    assert result.state.observation.provider_calls == len(adapter.received) == 0
    assert result.state.active_basis == original.basis
    assert result.state.state_version == original.basis.state_version + 1
    assert len(db.rows["terminal_outbox"]) == len(db.rows["state_deltas"]) == 1
    assert (await owner.adaptive.inspect("adaptive")) == original
    assert await command.recover(selector) == result
    assert await command.submit(selector) == result
    assert len(db.rows["state_deltas"]) == 1
    with pytest.raises(EnvelopeError, match="UNSUPPORTED_SCHEMA_VERSION"):
        load_terminal_state(policy_bytes(result.state))
    with pytest.raises(EnvelopeError, match="UNSUPPORTED_SCHEMA_VERSION"):
        load_terminal_delta(db.rows["state_deltas"][0]["document"])
    assert load_policy_terminal_state(policy_bytes(result.state)) == result.state


@pytest.mark.parametrize("failure", ["ack", "cancel_ack"])
async def test_unknown_commit_reconciles_original_outcome_without_rederivation(
    monkeypatch, failure
):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)
    db.fail = failure
    with pytest.raises((CommitOutcomeUnknown, asyncio.CancelledError)):
        await command.submit(selector)
    owner.adaptive.deriver.derive = lambda _: pytest.fail("recovery rederived policy")
    result = await command.recover(selector)
    assert result.disposition == "committed"
    assert len(adapter.received) == 0
    assert len(db.rows["state_deltas"]) == 1


async def test_pending_reservation_never_auto_reexecutes_or_invents_handoff(monkeypatch):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)

    async def uncertain(*args):
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(command, "_finish", uncertain)
    with pytest.raises(CommitOutcomeUnknown):
        await command.submit(selector)
    owner.adaptive.deriver.derive = lambda _: pytest.fail("pending command rederived")
    with pytest.raises(CommitOutcomeUnknown):
        await command.submit(selector)
    assert not db.rows.get("terminal_outbox")
    assert not adapter.received


@pytest.mark.parametrize(
    "field,value", [("owner_id", "other"), ("event_sequence", 99), ("execution_id", "missing")]
)
async def test_selector_is_not_authority(monkeypatch, field, value):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch)
    with pytest.raises((PersistenceError, ValueError)):
        await command.submit(selector.model_copy(update={field: value}))
    assert not db.rows.get("terminal_commands")
    assert not adapter.received


async def test_changed_derivation_fails_before_finalization(monkeypatch):
    command, selector, owner, _, db, _, _ = await setup(monkeypatch)
    owner.adaptive.deriver.derive = lambda state: facts(state, handoff_required="true")
    with pytest.raises(PersistenceError, match="facts changed"):
        await command.submit(selector)
    assert not db.rows.get("state_deltas")


async def test_post_write_callback_drift_rolls_back_terminal_not_original_route(monkeypatch):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)

    def after(table, statement):
        if table == "terminal_outbox" and isinstance(statement, Insert):
            owner.adaptive.deriver.derive = lambda state: facts(state, handoff_required="true")

    db.after = after
    with pytest.raises(PersistenceError):
        await command.submit(selector)
    assert not db.rows.get("state_deltas") and not db.rows.get("terminal_outbox")
    assert db.rows["terminal_outcomes"][0]["disposition"] == "failed"
    assert not adapter.received


def test_new_profile_does_not_accept_semantic_acceptance_claims():
    for update in ({"accepted": True}, {"schema_version": "1.1.0"}, {"capability": "in_process"}):
        with pytest.raises(ValidationError):
            PolicyHandoffProfile.model_validate({**profile().model_dump(), **update})


async def test_actual_sourceful_predecessor_retained_not_relabelled_or_reinvoked(monkeypatch):
    command, selector, owner, adapter, db, storage, _ = await setup(monkeypatch, sourceful=True)
    original = await owner.adaptive.inspect("adaptive")
    source_bytes = {
        key: (value.request_document, value.artifact.model_dump_json())
        for key, value in storage.sources.items()
    }
    result = await command.submit(selector)
    assert (
        result.state.observation.source_receipt_ids
        == original.events[-1].observation.source_receipt_ids
    )
    assert result.state.observation.provider_calls == len(adapter.received) == 2
    assert result.state.observation.handler_calls == 1
    assert {
        key: (value.request_document, value.artifact.model_dump_json())
        for key, value in storage.sources.items()
    } == source_bytes
    assert await command.recover(selector) == result
    assert len(adapter.received) == 2
    assert len(db.rows["terminal_outbox"]) == 1


@pytest.mark.parametrize(
    "table,field",
    [
        ("state_versions", "storage_sha256"),
        ("state_versions", "state_hash"),
        ("state_versions", "producing_delta_id"),
        ("state_deltas", "storage_sha256"),
        ("terminal_preparations", "storage_sha256"),
        ("terminal_outbox", "storage_sha256"),
        ("terminal_outcomes", "receipt_id"),
        ("terminal_commands", "state_version"),
        ("commit_receipts", "delta_id"),
    ],
)
async def test_historical_recovery_checks_complete_original_joins(monkeypatch, table, field):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)
    await command.submit(selector)
    row = db.rows[table][-1]
    row[field] = 999 if field == "state_version" else "corrupt"
    owner.adaptive.deriver.derive = lambda _: pytest.fail("inspection called router")
    with pytest.raises((PersistenceError, ValueError)):
        await command.recover(selector)
    assert not adapter.received


@pytest.mark.parametrize("phase", ["prepared", "published"])
async def test_cancellation_keeps_original_exception_and_never_publishes_late_handoff(
    monkeypatch, phase
):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch)
    error = asyncio.CancelledError("synthetic cancellation")

    def after(table, statement):
        target = "terminal_preparations" if phase == "prepared" else "terminal_outbox"
        if table == target and isinstance(statement, Insert):
            raise error

    db.after = after
    with pytest.raises(asyncio.CancelledError) as caught:
        await command.submit(selector)
    assert caught.value is error
    assert not db.rows.get("state_deltas") and not db.rows.get("terminal_outbox")
    assert not adapter.received


async def test_current_owned_sources_must_still_be_available_before_publication(monkeypatch):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch, sourceful=True)
    original = owner.adaptive.sources.load_verified_view_on
    reads = 0

    async def denied(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 2:
            raise PersistenceError("SOURCE_REVOKED", "current owned source unavailable")
        return await original(*args, **kwargs)

    monkeypatch.setattr(owner.adaptive.sources, "load_verified_view_on", denied)
    with pytest.raises(PersistenceError, match="unavailable"):
        await command.submit(selector)
    assert not db.rows.get("state_deltas")
    assert len(adapter.received) == 2


async def test_deriver_must_not_mutate_even_a_detached_state(monkeypatch):
    command, selector, owner, _, db, storage, _ = await setup(monkeypatch)
    raw = canonical_incident_state_bytes(storage.state)

    def mutated(state):
        result = facts(state, handoff_required="unknown")
        object.__setattr__(state.routing_metadata, "retrieval_count", 2)
        return result

    owner.adaptive.deriver.derive = mutated
    with pytest.raises(PersistenceError):
        await command.submit(selector)
    assert canonical_incident_state_bytes(storage.state) == raw
    assert not db.rows.get("terminal_commands")


async def test_state3_operator_history_is_explicit_and_never_overwrites_policy_stop(monkeypatch):
    from incident_platform.state.policy_terminal import (
        PolicyOperatorAudit,
        PolicyTerminalDelta,
        apply_policy_terminal_delta,
        bind_policy_terminal,
        load_policy_operator_audit,
    )

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    state = (await command.submit(selector)).state
    audit = PolicyOperatorAudit(
        schema_id="terminal_operator_audit",
        schema_version="2.0.0",
        audit_id="audit",
        before=bind_policy_terminal(state),
        terminal_observation_id=state.observation.observation_id,
        actor_id="synthetic-operator",
        authorization_id="synthetic-grant",
        authorization_source="test-only",
        authorization_policy_version="r1",
        decision="reject",
        reason="Synthetic audit consistency test.",
        created_at="2026-01-01T00:00:01.000000Z",
        proposed_revision=None,
    )
    delta = PolicyTerminalDelta.model_validate(
        {
            "schema_id": "state_delta",
            "schema_version": "3.0.0",
            "delta_id": "audit-delta",
            "run_id": state.run_id,
            "incident_id": state.incident_id,
            "from_state_version": state.state_version,
            "to_state_version": state.state_version + 1,
            "before": audit.before,
            "actor": {"kind": "operator", "actor_id": audit.actor_id, "role": None},
            "cause": audit.reason,
            "created_at": audit.created_at,
            "transition_rules_version": "system-policy-terminal-r1",
            "change": {"operation": "record_policy_operator_decision", "audit": audit},
        }
    )
    after = apply_policy_terminal_delta(state, delta)
    assert after.observation == state.observation and after.active_basis == state.active_basis
    assert after.operator_audits[0].schema_version == "2.0.0"
    assert load_policy_operator_audit(policy_bytes(audit)) == audit
    # Pure replay is not an authenticated operator command or a DB audit.
    with pytest.raises(ValueError):
        apply_policy_terminal_delta(after, delta)


async def test_raw_policy_observation_has_no_state_and_cannot_be_committed_as_state3(monkeypatch):
    from test_common_output3 import raw_setup

    from incident_platform.output.policy_handoff import PolicyHandoffObservation
    from incident_platform.state.policy_terminal import PolicyTerminalState

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    state = (await command.submit(selector)).state
    _, _, context, _, _ = raw_setup()
    raw = PolicyHandoffObservation.model_validate(
        {
            **state.observation.model_dump(mode="json"),
            "basis": context.basis,
            "source_receipt_ids": [],
            "unresolved_conflict_ids": [],
            "mandatory_missing_information_ids": [],
            "derivation_inputs_json": "{}",
            "producer_profile_json": "{}",
        }
    )
    assert raw.basis.kind == "raw_evidence" and "state_version" not in raw.basis.model_dump_json()
    assert raw.accepted_content is None
    with pytest.raises(ValidationError):
        PolicyTerminalState.model_validate({**state.model_dump(mode="json"), "observation": raw})
    with pytest.raises(ValidationError):
        PolicyHandoffObservation.model_validate(
            {**raw.model_dump(mode="json"), "source_receipt_ids": ["state-receipt"]}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("accepted_content", {}),
        ("semantic_assessment_status", "supported"),
        ("provider_calls", True),
        ("handler_calls", -1),
        ("trigger", "new_evidence"),
        ("derivation_inputs_json", "[]"),
        ("producer_profile_json", '{ "x":1}'),
        ("source_receipt_ids", ["a", "a"]),
        ("unresolved_conflict_ids", ["x", "x"]),
    ],
)
async def test_policy_observation_rejects_fabricated_semantics_and_unsafe_values(
    monkeypatch, field, value
):
    from incident_platform.output.policy_handoff import PolicyHandoffObservation

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    observation = (await command.submit(selector)).state.observation
    with pytest.raises((ValidationError, ValueError)):
        PolicyHandoffObservation.model_validate(
            {**observation.model_dump(mode="json"), field: value}
        )


async def test_policy_hash_diagnostic_sets_but_not_source_selection_order(monkeypatch):
    from incident_platform.output.policy_handoff import PolicyHandoffObservation
    from incident_platform.state.policy_terminal import policy_hash

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    observation = (await command.submit(selector)).state.observation
    doc = observation.model_dump(mode="json")
    first = PolicyHandoffObservation.model_validate(
        {**doc, "unresolved_conflict_ids": ["b", "a"], "source_receipt_ids": ["one", "two"]}
    )
    second = PolicyHandoffObservation.model_validate(
        {**doc, "unresolved_conflict_ids": ["a", "b"], "source_receipt_ids": ["one", "two"]}
    )
    assert policy_hash(first) == policy_hash(second)
    third = PolicyHandoffObservation.model_validate(
        {**second.model_dump(mode="json"), "source_receipt_ids": ["two", "one"]}
    )
    assert policy_hash(first) != policy_hash(third)


async def test_pending_acceptance_start_cannot_be_reinterpreted_as_a7_predecessor(monkeypatch):
    from dataclasses import replace

    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)
    original = owner.adaptive._load

    async def pending(*args, **kwargs):
        retained = await original(*args, **kwargs)
        return replace(retained, verification_started=True, completion=None)

    monkeypatch.setattr(owner.adaptive, "_load", pending)
    with pytest.raises(CommitOutcomeUnknown):
        await command.submit(selector)
    assert not db.rows.get("terminal_commands") and not adapter.received


@pytest.mark.parametrize("phase", ["before", "after_write"])
@pytest.mark.parametrize("scope", ["denied", "entities", "relations", "complete"])
async def test_dt_current_proof_cannot_shrink_before_policy_publication(monkeypatch, phase, scope):
    from test_digital_twin_context import _access

    from incident_platform.contracts.errors import ArtifactRejectedError
    from incident_platform.digital_twin.context_model import AccessScopeProjection

    command, selector, _, adapter, db, storage, _ = await setup(monkeypatch, dt=True)
    env = storage.dt
    recorded = env.policy.recorded.model_dump_json()

    def narrow():
        if scope == "denied":
            env.policy.current_denied = True
        else:
            projection = env.policy.access.model_dump(exclude={"identity"})
            projection.update(
                {
                    "entities": {"permitted_entity_ids": ("asset-1",)},
                    "relations": {"permitted_relation_ids": ()},
                    "complete": {"scope_complete": False},
                }[scope]
            )
            env.policy.access = _access(AccessScopeProjection.model_validate(projection))

    if phase == "before":
        narrow()
    else:

        def after(table, statement):
            if table == "terminal_outbox" and isinstance(statement, Insert):
                narrow()

        db.after = after
    with pytest.raises((ArtifactRejectedError, PersistenceError)):
        await command.submit(selector)
    assert not db.rows.get("state_deltas") and not db.rows.get("terminal_outbox")
    assert env.policy.recorded.model_dump_json() == recorded
    assert not adapter.received


async def test_dt_renewed_grant_preserves_original_artifact_and_historical_acknowledgement(
    monkeypatch,
):
    from test_digital_twin_context import _access

    from incident_platform.digital_twin.context_model import AccessScopeProjection

    command, selector, _, adapter, db, storage, _ = await setup(monkeypatch, dt=True)
    env = storage.dt
    original = storage.sources["owned-dt"].artifact.model_dump_json()
    projection = AccessScopeProjection.model_validate(
        env.policy.access.model_dump(exclude={"identity"})
    )
    env.policy.access = _access(projection, decision_id="renewed-decision")
    result = await command.submit(selector)
    assert result.disposition == "committed"
    assert result.state.observation.source_receipt_ids == ("owned-dt",)
    env.policy.current_denied = True
    assert await command.recover(selector) == result
    assert storage.sources["owned-dt"].artifact.model_dump_json() == original
    assert len(db.rows["state_deltas"]) == 1 and not adapter.received


@pytest.mark.parametrize("change", ["version", "scope", "diagnostics", "actor"])
async def test_policy_delta_cannot_rebind_or_invent_original_state(monkeypatch, change):
    from incident_platform.state.policy_terminal import (
        PolicyTerminalDelta,
        apply_policy_terminal_delta,
        load_policy_terminal_delta,
    )

    command, selector, _, _, db, storage, _ = await setup(monkeypatch)
    await command.submit(selector)
    delta = load_policy_terminal_delta(db.rows["state_deltas"][0]["document"])
    doc = delta.model_dump(mode="json")
    if change == "version":
        doc["to_state_version"] += 1
    elif change == "scope":
        doc["incident_id"] = "another-incident"
    elif change == "actor":
        doc["actor"]["kind"] = "operator"
    else:
        doc["change"]["observation"]["unresolved_conflict_ids"] = ["invented"]
    with pytest.raises(ValueError):
        apply_policy_terminal_delta(storage.state, PolicyTerminalDelta.model_validate(doc))


@pytest.mark.parametrize("change", ["next_version", "scope", "audits"])
async def test_state3_rejects_invalid_scope_and_duplicate_audit_history(monkeypatch, change):
    from incident_platform.state.policy_terminal import PolicyTerminalState, policy_hash

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    state = (await command.submit(selector)).state
    doc = state.model_dump(mode="json")
    if change == "next_version":
        doc["state_version"] += 1
    elif change == "scope":
        doc["run_id"] = "different-run"
    else:
        audit = {
            "schema_id": "terminal_operator_audit",
            "schema_version": "2.0.0",
            "audit_id": "duplicate",
            "artifact_hash": policy_hash(state).model_dump(),
        }
        doc["operator_audits"] = [audit, audit]
        doc["state_version"] += 2
    with pytest.raises(ValueError):
        PolicyTerminalState.model_validate(doc)


async def test_changed_installation_and_wrong_transaction_reject_without_command(monkeypatch):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)
    with pytest.raises(ValueError, match="transaction"):
        await owner.prepare_on(SimpleNamespace(engine=object()), selector)
    original = owner.profile
    owner.profile = original.model_copy(update={"policy_version": "changed"})
    with pytest.raises(PersistenceError, match="installation changed"):
        await command.submit(selector)
    owner.profile = original
    assert await command.recover(selector) is None
    assert not db.rows.get("terminal_commands") and not adapter.received


@pytest.mark.parametrize(
    "target", ["outbox", "delta_cause", "preparation_time", "outcome", "delta_index"]
)
async def test_recomputed_storage_checksum_cannot_replace_original_command_joins(
    monkeypatch, target
):
    import json

    import rfc8785

    command, selector, _, adapter, db, _, _ = await setup(monkeypatch)
    await command.submit(selector)
    table = {
        "outbox": "terminal_outbox",
        "delta_cause": "state_deltas",
        "preparation_time": "terminal_preparations",
        "outcome": "terminal_outcomes",
        "delta_index": "state_deltas",
    }[target]
    row = db.rows[table][-1]
    document = json.loads(row["document"])
    if target == "outbox":
        document["observation_id"] = "different-stop"
    elif target == "delta_cause":
        document["cause"] = "different cause"
    elif target == "preparation_time":
        document["created_at"] = "2026-01-01T00:00:01.000000Z"
    elif target == "outcome":
        document["command_id"] = "unrelated-command"
    else:
        row["from_state_version"] += 1
    row["document"] = rfc8785.dumps(document)
    row["storage_sha256"] = storage_digest(row["document"])
    with pytest.raises(PersistenceError):
        await command.recover(selector)
    assert not adapter.received


async def test_failed_head_cas_does_not_publish_terminal_or_outbox(monkeypatch):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch)

    def after(table, statement):
        if table == "state_versions" and isinstance(statement, Insert):
            db.rows["incident_heads"][0]["state_version"] += 1

    db.after = after
    with pytest.raises(PersistenceError, match="CAS"):
        await command.submit(selector)
    assert not db.rows.get("state_deltas") and not db.rows.get("terminal_outbox")
    outcome = await command.recover(selector)
    assert outcome.disposition == "failed" and outcome.state is None
    assert outcome.failure_code == "POLICY_HANDOFF_STALE" and not adapter.received


async def test_failure_retention_error_preserves_original_exception_and_pending_reservation(
    monkeypatch,
):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch)
    original = PersistenceError("TEST_FAILURE", "original failure")

    async def fail(*args):
        raise original

    async def retention(*args):
        raise PersistenceError("TEST_RETENTION", "retention failed")

    monkeypatch.setattr(command, "_finish", fail)
    monkeypatch.setattr(command, "_append_outcome", retention)
    with pytest.raises(PersistenceError) as caught:
        await command.submit(selector)
    assert caught.value is original
    assert "POLICY_HANDOFF_FAILURE_RETENTION_UNCERTAIN" in original.__notes__
    with pytest.raises(CommitOutcomeUnknown):
        await command.recover(selector)
    assert not db.rows.get("terminal_outcomes") and not adapter.received


async def test_operator_audit_requires_exact_original_stop_actor_and_revision(monkeypatch):
    from incident_platform.state.policy_terminal import (
        PolicyOperatorAudit,
        PolicyTerminalDelta,
        apply_policy_terminal_delta,
        bind_policy_terminal,
    )

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    state = (await command.submit(selector)).state
    doc = {
        "schema_id": "terminal_operator_audit",
        "schema_version": "2.0.0",
        "audit_id": "audit",
        "before": bind_policy_terminal(state),
        "terminal_observation_id": state.observation.observation_id,
        "actor_id": "operator",
        "authorization_id": "grant",
        "authorization_source": "test",
        "authorization_policy_version": "r1",
        "decision": "reject",
        "reason": "Synthetic review",
        "created_at": "2026-01-01T00:00:01.000000Z",
        "proposed_revision": None,
    }
    with pytest.raises(ValueError):
        PolicyOperatorAudit.model_validate({**doc, "decision": "revise"})
    audit = PolicyOperatorAudit.model_validate(doc)
    delta_doc = {
        "schema_id": "state_delta",
        "schema_version": "3.0.0",
        "delta_id": "audit-delta",
        "run_id": state.run_id,
        "incident_id": state.incident_id,
        "from_state_version": state.state_version,
        "to_state_version": state.state_version + 1,
        "before": audit.before,
        "actor": {"kind": "operator", "actor_id": audit.actor_id, "role": None},
        "cause": audit.reason,
        "created_at": audit.created_at,
        "transition_rules_version": "system-policy-terminal-r1",
        "change": {"operation": "record_policy_operator_decision", "audit": audit},
    }
    with pytest.raises(ValueError):
        PolicyTerminalDelta.model_validate(
            {**delta_doc, "actor": {"kind": "service", "actor_id": "other", "role": None}}
        )
    wrong = PolicyOperatorAudit.model_validate({**doc, "terminal_observation_id": "unrelated"})
    delta = PolicyTerminalDelta.model_validate(
        {**delta_doc, "change": {"operation": "record_policy_operator_decision", "audit": wrong}}
    )
    with pytest.raises(ValueError, match="another policy"):
        apply_policy_terminal_delta(state, delta)


async def test_command_outcome_requires_exact_failure_or_state(monkeypatch):
    from incident_platform.persistence.policy_handoff_records import PolicyHandoffOutcome

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    result = await command.submit(selector)
    for changes in ({"state": None}, {"failure_code": "invented"}, {"disposition": "failed"}):
        with pytest.raises(ValueError):
            PolicyHandoffOutcome.model_validate({**result.model_dump(mode="json"), **changes})


async def test_recorded_source_receipt_must_exist_independently(monkeypatch):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch, dt=True)

    async def missing(*args):
        return None

    monkeypatch.setattr(policy_handoff_owner, "_known", missing)
    with pytest.raises(PersistenceError, match="receipt unavailable"):
        await command.submit(selector)
    assert not db.rows.get("terminal_commands") and not adapter.received


async def test_concurrent_winner_outcome_is_checked_before_current_state_preparation(monkeypatch):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)
    winner = await command.submit(selector)
    original = command._existing
    reads = 0

    async def initial_miss(connection, request):
        nonlocal reads
        reads += 1
        return None if reads == 1 else await original(connection, request)

    async def must_not_prepare(*args):
        pytest.fail("concurrent winner must not re-enter current active-State preparation")

    monkeypatch.setattr(command, "_existing", initial_miss)
    monkeypatch.setattr(owner, "prepare_on", must_not_prepare)
    assert await command.submit(selector) == winner
    assert reads == 2 and len(db.rows["state_deltas"]) == 1 and not adapter.received


async def test_distinct_owned_stop_cannot_finalize_head_already_completed_by_another(monkeypatch):
    command, selector, owner, adapter, db, storage, _ = await setup(monkeypatch)
    await owner.adaptive.start(
        "another-stop", storage.state.run_id, storage.state.incident_id, "parent-trace"
    )
    history = await owner.adaptive.route("another-stop")
    other = StopExecutionReference(
        owner_id=owner.adaptive.owner_id,
        execution_id="another-stop",
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    winner = await command.submit(selector)
    with pytest.raises(PersistenceError, match="active head changed"):
        await command.submit(other)
    assert len(db.rows["terminal_commands"]) == len(db.rows["state_deltas"]) == 1
    assert await command.recover(selector) == winner
    assert not adapter.received


def rehash_policy_observation(db, field, value):
    """Change only policy copies, leaving the actual owned adaptive journal untouched."""
    import json

    from incident_platform.persistence.policy_handoff_records import (
        PolicyHandoffOutbox,
        PolicyHandoffOutcome,
        PolicyHandoffPreparation,
    )
    from incident_platform.state.policy_terminal import (
        PolicyTerminalDelta,
        PolicyTerminalState,
        bind_policy_terminal,
        policy_hash,
    )

    def change(item):
        if isinstance(item, dict):
            if item.get("schema_id") == "system_policy_handoff":
                item[field] = value
            else:
                for child in item.values():
                    change(child)
        elif isinstance(item, list):
            for child in item:
                change(child)

    for table, model in (
        ("state_deltas", PolicyTerminalDelta),
        ("terminal_preparations", PolicyHandoffPreparation),
        ("state_versions", PolicyTerminalState),
        ("terminal_outcomes", PolicyHandoffOutcome),
    ):
        row = db.rows[table][-1]
        doc = json.loads(row["document"])
        change(doc)
        checked = model.model_validate(doc)
        row["document"] = policy_bytes(checked)
        row["storage_sha256"] = storage_digest(row["document"])
        if table == "state_versions":
            row["state_hash"] = policy_hash(checked).value
            state = checked
    row = db.rows["terminal_outbox"][0]
    doc = json.loads(row["document"])
    doc["state"] = bind_policy_terminal(state)
    row["document"] = policy_bytes(PolicyHandoffOutbox.model_validate(doc))
    row["storage_sha256"] = storage_digest(row["document"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider_calls", 999),
        ("handler_calls", 999),
        ("derivation_inputs_json", '{"invented":true}'),
        ("producer_profile_json", '{"max_agent_calls":999}'),
        ("source_receipt_ids", ["unowned-source"]),
        ("trigger", "blocked"),
    ],
)
async def test_rehashed_policy_copies_cannot_replace_original_owned_event(
    monkeypatch, field, value
):
    command, selector, owner, adapter, db, _, _ = await setup(monkeypatch)
    original = await owner.adaptive.inspect(selector.execution_id)
    await command.submit(selector)
    rehash_policy_observation(db, field, value)
    assert await owner.adaptive.inspect(selector.execution_id) == original
    with pytest.raises(PersistenceError, match="original owned"):
        await command.recover(selector)
    assert not adapter.received


async def test_sourceful_historical_acknowledgement_never_reenters_current_admission(monkeypatch):
    command, selector, owner, adapter, _, _, _ = await setup(monkeypatch, sourceful=True)
    result = await command.submit(selector)
    calls = len(adapter.received)

    async def forbidden(*args, **kwargs):
        pytest.fail("historical acknowledgement requested current admission or permission")

    owner.adaptive.deriver.derive = lambda _: pytest.fail(
        "historical acknowledgement rederived facts"
    )
    monkeypatch.setattr(owner, "prepare_on", forbidden)
    monkeypatch.setattr(owner.adaptive, "route", forbidden)
    monkeypatch.setattr(owner.adaptive.sources, "load_verified_view_on", forbidden)
    assert await command.recover(selector) == result
    assert await command.submit(selector) == result
    assert len(adapter.received) == calls


async def test_retained_policy_stop_requires_original_owned_final_event(monkeypatch):
    from dataclasses import replace

    command, selector, owner, adapter, _, _, _ = await setup(monkeypatch)
    await command.submit(selector)
    original = owner.adaptive._load

    async def changed(*args, **kwargs):
        history = await original(*args, **kwargs)
        return replace(history, stopped=False)

    monkeypatch.setattr(owner.adaptive, "_load", changed)
    with pytest.raises(PersistenceError, match="original owned stop event"):
        await command.recover(selector)
    assert not adapter.received
