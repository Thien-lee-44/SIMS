"""Policy handoff commands with an in-memory transaction and scripted replies."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy.sql.dml import Insert, Update
from test_adaptive_router import facts
from test_adaptive_run_admission import installed
from test_fixed_role_execution import reply

from incident_platform.agents.router import ROUTE_FACT_TRUE, ROUTE_FACT_UNKNOWN
from incident_platform.common.content_hash import hash_bytes
from incident_platform.output.policy_handoff import PolicyHandoffProfile, StopExecutionReference
from incident_platform.persistence.adaptive import adaptive_run_store as adaptive_store
from incident_platform.persistence.decisions import policy_handoff_access, policy_handoff_commands
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.decisions.policy_handoff_access import PolicyStopCheck
from incident_platform.persistence.decisions.policy_handoff_commands import PolicyHandoffStore
from incident_platform.persistence.decisions.policy_handoff_records import HANDOFF_FAILED
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    POLICY_HANDOFF_STALE,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.roles import role_tool_store
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.final_state import (
    load_incident_decision_change,
    load_incident_decision_state,
)
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.policy_handoff_state import (
    POLICY_OPERATOR_AUDIT_KIND,
    load_policy_handoff_state,
    policy_bytes,
)


def profile():
    return PolicyHandoffProfile(
        schema_id="system_handoff_profile",
        policy_id="synthetic-stop",
        policy_version="allow_operator_review",
        operator_decision_requested="Review unresolved synthetic incident.",
    )


async def setup(monkeypatch, *, sourceful=False, dt=False):
    adaptive, storage, _, adapter, _ = await installed(
        monkeypatch,
        facts_from_state=None if sourceful else lambda state: facts(state, handoff_required=ROUTE_FACT_UNKNOWN),
    )
    if sourceful:
        original_generate = adapter.generate

        async def scripted(request):
            adapter._replies.append(reply(request, request_tool=not adapter.received))
            return await original_generate(request)

        adapter.generate = scripted
        await adaptive.route("adaptive")
        await adaptive.run_reserved_step("adaptive")
    execution_id = "adaptive"
    if dt:
        from test_digital_twin_context import _environment

        from incident_platform.digital_twin.map_hash import dt_map_hash_bytes
        from incident_platform.persistence.associations import artifact_identity
        from incident_platform.persistence.observation_records import SourceObservationReceipt
        from incident_platform.persistence.observation_view import VerifiedObservationView

        env = _environment(state=bind_incident_state(storage.state))
        env.sources.state = storage.state
        context = env.service.retrieve(env.query)
        _, reference, basis = artifact_identity(context)
        receipt = SourceObservationReceipt("saved_dt_read", basis, reference, context, b"{}")
        # Scripted ledger test data, not a DB-issued receipt.
        storage.sources[receipt.receipt_id] = receipt
        storage.dt = env

        async def current_view(connection, ids, expected, *, position):
            assert ids == (receipt.receipt_id,) and expected == basis and position == "current"
            view = VerifiedObservationView(
                receipts=(receipt,),
                basis=basis,
                state=incident_state_json_bytes(storage.state),
                map_bytes_by_revision={
                    (
                        env.query.map_ref.map_id,
                        env.query.map_ref.map_revision,
                    ): dt_map_hash_bytes(env.building_map)
                },
                readers=(),
                position=position,
                policy=env.policy,
                clock=lambda: "2026-10-24T03:00:10Z",
                new_context_id=lambda: "unused",
            )
            view.context_service.check_saved_context(reference)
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
    monkeypatch.setattr(policy_handoff_access, "read_observation", role_tool_store.read_observation)
    selector = StopExecutionReference(
        service_id=adaptive.service_id,
        execution_id=execution_id,
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    handoff_check = PolicyStopCheck(adaptive, profile())
    command = PolicyHandoffStore(handoff_check, clock=lambda: "2026-01-01T00:00:00.000000Z")
    raw = incident_state_json_bytes(storage.state)
    initial = {
        "run_id": storage.state.run_id,
        "incident_id": storage.state.incident_id,
        "state_version": storage.state.state_version,
        "producing_delta_id": None,
        "document": raw,
        "storage_sha256": hash_bytes(raw),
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
        engine = handoff_check.engine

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
                "decision_commands",
                "decision_preparations",
                "decision_outcomes",
                "decision_outbox",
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
                    exc.add_note(COMMIT_OUTCOME_UNKNOWN)
                    raise exc
            except CommitOutcomeUnknown:
                raise
            except BaseException as exc:
                if COMMIT_OUTCOME_UNKNOWN not in getattr(exc, "__notes__", ()):
                    db.rows = before
                raise

    monkeypatch.setattr(policy_handoff_commands, "write_transaction", transaction)
    monkeypatch.setattr(policy_handoff_commands, "read_transaction", transaction)
    return command, selector, handoff_check, adapter, db, storage, transaction


async def test_policy_stop_commits_handoff_without_model_output(monkeypatch):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)
    original = await handoff_check.adaptive.inspect("adaptive")
    result = await command.submit(selector)
    assert result.disposition == DECISION_COMMITTED
    assert result.state.handoff_kind == "system_policy_handoff"
    assert result.state.observation.accepted_content is None
    assert result.state.observation.semantic_assessment_status == "not_performed"
    assert result.state.observation.provider_calls == len(adapter.received) == 0
    assert result.state.active_basis == original.basis
    assert result.state.state_version == original.basis.state_version + 1
    assert len(db.rows["decision_outbox"]) == len(db.rows["state_deltas"]) == 1
    assert (await handoff_check.adaptive.inspect("adaptive")) == original
    assert await command.recover(selector) == result
    assert await command.submit(selector) == result
    assert len(db.rows["state_deltas"]) == 1
    with pytest.raises(ValidationError, match="incident_decision_state"):
        load_incident_decision_state(policy_bytes(result.state))
    with pytest.raises(ValidationError, match="incident_decision_change"):
        load_incident_decision_change(db.rows["state_deltas"][0]["document"])
    assert load_policy_handoff_state(policy_bytes(result.state)) == result.state


@pytest.mark.parametrize("failure", ["ack", "cancel_ack"])
async def test_unconfirmed_commit_reads_saved_handoff_without_rerunning_rules(
    monkeypatch, failure
):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)
    db.fail = failure
    with pytest.raises((CommitOutcomeUnknown, asyncio.CancelledError)):
        await command.submit(selector)
    handoff_check.adaptive.routing_rules.facts_from_state = lambda _: pytest.fail("recovery ran the policy rules again")
    result = await command.recover(selector)
    assert result.disposition == DECISION_COMMITTED
    assert len(adapter.received) == 0
    assert len(db.rows["state_deltas"]) == 1


async def test_unconfirmed_reservation_does_not_repeat_calls_or_make_a_handoff(monkeypatch):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)

    async def uncertain(*args):
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(command, "_finish", uncertain)
    with pytest.raises(CommitOutcomeUnknown):
        await command.submit(selector)
    handoff_check.adaptive.routing_rules.facts_from_state = lambda _: pytest.fail("unfinished command ran the policy rules again")
    with pytest.raises(CommitOutcomeUnknown):
        await command.submit(selector)
    assert not db.rows.get("decision_outbox")
    assert not adapter.received


@pytest.mark.parametrize(
    "field,value", [("service_id", "other"), ("event_sequence", 99), ("execution_id", "missing")]
)
async def test_selector_is_not_authority(monkeypatch, field, value):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch)
    with pytest.raises((PersistenceError, ValueError)):
        await command.submit(selector.model_copy(update={field: value}))
    assert not db.rows.get("decision_commands")
    assert not adapter.received


async def test_changed_routing_facts_prevent_saving_handoff(monkeypatch):
    command, selector, handoff_check, _, db, _, _ = await setup(monkeypatch)
    handoff_check.adaptive.routing_rules.facts_from_state = lambda state: facts(state, handoff_required=ROUTE_FACT_TRUE)
    with pytest.raises(PersistenceError, match="facts changed"):
        await command.submit(selector)
    assert not db.rows.get("state_deltas")


async def test_post_write_callback_drift_rolls_back_finish_not_original_route(monkeypatch):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)

    def after(table, statement):
        if table == "decision_outbox" and isinstance(statement, Insert):
            handoff_check.adaptive.routing_rules.facts_from_state = lambda state: facts(state, handoff_required=ROUTE_FACT_TRUE)

    db.after = after
    with pytest.raises(PersistenceError):
        await command.submit(selector)
    assert not db.rows.get("state_deltas") and not db.rows.get("decision_outbox")
    assert db.rows["decision_outcomes"][0]["disposition"] == "failed"
    assert not adapter.received


def test_new_profile_does_not_accept_semantic_acceptance_claims():
    for update in ({"accepted": True}, {"schema_version": "unexpected_format"}, {"capability": "in_process"}):
        with pytest.raises(ValidationError):
            PolicyHandoffProfile.model_validate({**profile().model_dump(), **update})


async def test_actual_sourceful_predecessor_saved_not_relabelled_or_reinvoked(monkeypatch):
    command, selector, handoff_check, adapter, db, storage, _ = await setup(monkeypatch, sourceful=True)
    original = await handoff_check.adaptive.inspect("adaptive")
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
    assert len(db.rows["decision_outbox"]) == 1


@pytest.mark.parametrize(
    "table,field",
    [
        ("state_versions", "storage_sha256"),
        ("state_versions", "state_hash"),
        ("state_versions", "producing_delta_id"),
        ("state_deltas", "storage_sha256"),
        ("decision_preparations", "storage_sha256"),
        ("decision_outbox", "storage_sha256"),
        ("decision_outcomes", "receipt_id"),
        ("decision_commands", "state_version"),
        ("commit_receipts", "delta_id"),
    ],
)
async def test_historical_recovery_checks_complete_original_joins(monkeypatch, table, field):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)
    await command.submit(selector)
    row = db.rows[table][-1]
    row[field] = 999 if field == "state_version" else "corrupt"
    handoff_check.adaptive.routing_rules.facts_from_state = lambda _: pytest.fail("inspection called router")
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
        target = "decision_preparations" if phase == "prepared" else "decision_outbox"
        if table == target and isinstance(statement, Insert):
            raise error

    db.after = after
    with pytest.raises(asyncio.CancelledError) as caught:
        await command.submit(selector)
    assert caught.value is error
    assert not db.rows.get("state_deltas") and not db.rows.get("decision_outbox")
    assert not adapter.received


async def test_handoff_rejects_sources_that_are_no_longer_available(monkeypatch):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch, sourceful=True)
    original = handoff_check.adaptive.sources.load_verified_view_on
    reads = 0

    async def denied(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 2:
            raise PersistenceError("SOURCE_REVOKED", "the current source is unavailable")
        return await original(*args, **kwargs)

    monkeypatch.setattr(handoff_check.adaptive.sources, "load_verified_view_on", denied)
    with pytest.raises(PersistenceError, match="unavailable"):
        await command.submit(selector)
    assert not db.rows.get("state_deltas")
    assert len(adapter.received) == 2


async def test_routing_rules_cannot_change_the_state_copy(monkeypatch):
    command, selector, handoff_check, _, db, storage, _ = await setup(monkeypatch)
    raw = incident_state_json_bytes(storage.state)

    def mutated(state):
        result = facts(state, handoff_required=ROUTE_FACT_UNKNOWN)
        object.__setattr__(state.routing_metadata, "retrieval_count", 2)
        return result

    handoff_check.adaptive.routing_rules.facts_from_state = mutated
    with pytest.raises(PersistenceError):
        await command.submit(selector)
    assert incident_state_json_bytes(storage.state) == raw
    assert not db.rows.get("decision_commands")


async def test_operator_decision_keeps_the_original_policy_stop(monkeypatch):
    from incident_platform.state.policy_handoff_state import (
        PolicyHandoffChange,
        PolicyOperatorAudit,
        apply_policy_handoff_change,
        bind_policy_handoff_state,
        load_policy_handoff_change,
    )

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    state = (await command.submit(selector)).state
    audit = PolicyOperatorAudit(
        schema_id=POLICY_OPERATOR_AUDIT_KIND,
        audit_id="audit",
        before=bind_policy_handoff_state(state),
        handoff_observation_id=state.observation.observation_id,
        actor_id="synthetic-operator",
        authorization_id="synthetic-grant",
        authorization_source="test-only",
        authorization_policy_version="allow_operator_review",
        decision="reject",
        reason="Synthetic audit consistency test.",
        created_at="2026-01-01T00:00:01.000000Z",
        proposed_revision=None,
    )
    delta = PolicyHandoffChange.model_validate(
        {
            "schema_id": "policy_handoff_change",
            "delta_id": "audit-delta",
            "run_id": state.run_id,
            "incident_id": state.incident_id,
            "from_state_version": state.state_version,
            "to_state_version": state.state_version + 1,
            "before": audit.before,
            "actor": {"kind": "operator", "actor_id": audit.actor_id, "role": None},
            "cause": audit.reason,
            "created_at": audit.created_at,
            "change_rule": "apply_handoff_policy",
            "change": {"operation": "record_policy_operator_decision", "audit": audit},
        }
    )
    after = apply_policy_handoff_change(state, delta)
    assert after.observation == state.observation and after.active_basis == state.active_basis
    assert after.operator_audits[0].schema_id == POLICY_OPERATOR_AUDIT_KIND
    assert load_policy_handoff_change(policy_bytes(delta)) == delta
    previous = audit.model_dump(mode="json") | {
        "schema_id": "decision_operator_audit", "schema_version": "unexpected_format",
    }
    with pytest.raises(ValidationError):
        PolicyOperatorAudit.model_validate(previous)
    # Pure replay is not an authenticated operator command or a DB audit.
    with pytest.raises(ValueError):
        apply_policy_handoff_change(after, delta)


async def test_raw_policy_stop_cannot_be_saved_as_incident_state(monkeypatch):
    from test_shared_output_acceptance import raw_setup

    from incident_platform.output.policy_handoff import PolicyHandoffObservation
    from incident_platform.state.policy_handoff_state import PolicyHandoffState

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
            "routing_facts_json": "{}",
            "producer_profile_json": "{}",
        }
    )
    assert raw.basis.kind == "raw_evidence" and "state_version" not in raw.basis.model_dump_json()
    assert raw.accepted_content is None
    with pytest.raises(ValidationError):
        PolicyHandoffState.model_validate({**state.model_dump(mode="json"), "observation": raw})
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
        ("routing_facts_json", "[]"),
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


async def test_policy_hash_ignores_error_set_order_and_keeps_source_order(monkeypatch):
    from incident_platform.output.policy_handoff import PolicyHandoffObservation
    from incident_platform.state.policy_handoff_state import policy_hash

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


async def test_started_acceptance_cannot_be_reused_as_a_policy_stop(monkeypatch):
    from dataclasses import replace

    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)
    original = handoff_check.adaptive._load

    async def started_acceptance(*args, **kwargs):
        saved = await original(*args, **kwargs)
        return replace(saved, verification_started=True, completion=None)

    monkeypatch.setattr(handoff_check.adaptive, "_load", started_acceptance)
    with pytest.raises(CommitOutcomeUnknown):
        await command.submit(selector)
    assert not db.rows.get("decision_commands") and not adapter.received


@pytest.mark.parametrize("phase", ["before", "after_write"])
@pytest.mark.parametrize("scope", ["denied", "entities", "relations", "complete"])
async def test_dt_current_proof_cannot_shrink_before_policy_publication(monkeypatch, phase, scope):
    from test_digital_twin_context import _access

    from incident_platform.contracts.errors import ArtifactRejectedError
    from incident_platform.digital_twin.context_model import AccessScopeHashInput

    command, selector, _, adapter, db, storage, _ = await setup(monkeypatch, dt=True)
    env = storage.dt
    recorded = env.policy.recorded.model_dump_json()

    def narrow():
        if scope == "denied":
            env.policy.current_denied = True
        else:
            access_fields = env.policy.access.model_dump(exclude={"identity"})
            access_fields.update(
                {
                    "entities": {"permitted_entity_ids": ("asset-1",)},
                    "relations": {"permitted_relation_ids": ()},
                    "complete": {"scope_complete": False},
                }[scope]
            )
            env.policy.access = _access(AccessScopeHashInput.model_validate(access_fields))

    if phase == "before":
        narrow()
    else:

        def after(table, statement):
            if table == "decision_outbox" and isinstance(statement, Insert):
                narrow()

        db.after = after
    with pytest.raises((ArtifactRejectedError, PersistenceError)):
        await command.submit(selector)
    assert not db.rows.get("state_deltas") and not db.rows.get("decision_outbox")
    assert env.policy.recorded.model_dump_json() == recorded
    assert not adapter.received


async def test_dt_renewed_grant_keeps_original_artifact_and_historical_acknowledgement(
    monkeypatch,
):
    from test_digital_twin_context import _access

    from incident_platform.digital_twin.context_model import AccessScopeHashInput

    command, selector, _, adapter, db, storage, _ = await setup(monkeypatch, dt=True)
    env = storage.dt
    original = storage.sources["saved_dt_read"].artifact.model_dump_json()
    access_fields = AccessScopeHashInput.model_validate(
        env.policy.access.model_dump(exclude={"identity"})
    )
    env.policy.access = _access(access_fields, decision_id="renewed-decision")
    result = await command.submit(selector)
    assert result.disposition == DECISION_COMMITTED
    assert result.state.observation.source_receipt_ids == ("saved_dt_read",)
    env.policy.current_denied = True
    assert await command.recover(selector) == result
    assert storage.sources["saved_dt_read"].artifact.model_dump_json() == original
    assert len(db.rows["state_deltas"]) == 1 and not adapter.received


@pytest.mark.parametrize("change", ["version", "scope", "issues", "actor"])
async def test_policy_delta_cannot_rebind_or_invent_original_state(monkeypatch, change):
    from incident_platform.state.policy_handoff_state import (
        PolicyHandoffChange,
        apply_policy_handoff_change,
        load_policy_handoff_change,
    )

    command, selector, _, _, db, storage, _ = await setup(monkeypatch)
    await command.submit(selector)
    delta = load_policy_handoff_change(db.rows["state_deltas"][0]["document"])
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
        apply_policy_handoff_change(storage.state, PolicyHandoffChange.model_validate(doc))


@pytest.mark.parametrize("change", ["next_version", "scope", "audits"])
async def test_policy_stop_rejects_changed_scope_and_duplicate_audits(monkeypatch, change):
    from incident_platform.state.policy_handoff_state import PolicyHandoffState, policy_hash

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    state = (await command.submit(selector)).state
    doc = state.model_dump(mode="json")
    if change == "next_version":
        doc["state_version"] += 1
    elif change == "scope":
        doc["run_id"] = "different-run"
    else:
        audit = {
            "schema_id": POLICY_OPERATOR_AUDIT_KIND,
            "audit_id": "duplicate",
            "artifact_hash": policy_hash(state).model_dump(),
        }
        doc["operator_audits"] = [audit, audit]
        doc["state_version"] += 2
    with pytest.raises(ValueError):
        PolicyHandoffState.model_validate(doc)


async def test_changed_installation_and_wrong_transaction_reject_without_command(monkeypatch):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)
    with pytest.raises(ValueError, match="transaction"):
        await handoff_check.prepare_on(SimpleNamespace(engine=object()), selector)
    original = handoff_check.profile
    handoff_check.profile = original.model_copy(update={"policy_version": "changed"})
    with pytest.raises(PersistenceError, match="installation changed"):
        await command.submit(selector)
    handoff_check.profile = original
    assert await command.recover(selector) is None
    assert not db.rows.get("decision_commands") and not adapter.received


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
        "outbox": "decision_outbox",
        "delta_cause": "state_deltas",
        "preparation_time": "decision_preparations",
        "outcome": "decision_outcomes",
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
    row["storage_sha256"] = hash_bytes(row["document"])
    with pytest.raises(PersistenceError):
        await command.recover(selector)
    assert not adapter.received


async def test_failed_head_cas_does_not_publish_finish_or_outbox(monkeypatch):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch)

    def after(table, statement):
        if table == "state_versions" and isinstance(statement, Insert):
            db.rows["incident_heads"][0]["state_version"] += 1

    db.after = after
    with pytest.raises(PersistenceError, match="CAS"):
        await command.submit(selector)
    assert not db.rows.get("state_deltas") and not db.rows.get("decision_outbox")
    outcome = await command.recover(selector)
    assert outcome.disposition == HANDOFF_FAILED and outcome.state is None
    assert outcome.failure_code == POLICY_HANDOFF_STALE and not adapter.received


async def test_failed_error_write_keeps_the_original_error_and_reservation(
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
    assert not db.rows.get("decision_outcomes") and not adapter.received


async def test_operator_audit_requires_exact_original_stop_actor_and_revision(monkeypatch):
    from incident_platform.state.policy_handoff_state import (
        PolicyHandoffChange,
        PolicyOperatorAudit,
        apply_policy_handoff_change,
        bind_policy_handoff_state,
    )

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    state = (await command.submit(selector)).state
    doc = {
        "schema_id": POLICY_OPERATOR_AUDIT_KIND,
        "audit_id": "audit",
        "before": bind_policy_handoff_state(state),
        "handoff_observation_id": state.observation.observation_id,
        "actor_id": "operator",
        "authorization_id": "grant",
        "authorization_source": "test",
        "authorization_policy_version": "allow_operator_review",
        "decision": "reject",
        "reason": "Synthetic review",
        "created_at": "2026-01-01T00:00:01.000000Z",
        "proposed_revision": None,
    }
    with pytest.raises(ValueError):
        PolicyOperatorAudit.model_validate({**doc, "decision": "revise"})
    audit = PolicyOperatorAudit.model_validate(doc)
    delta_doc = {
        "schema_id": "policy_handoff_change",
        "delta_id": "audit-delta",
        "run_id": state.run_id,
        "incident_id": state.incident_id,
        "from_state_version": state.state_version,
        "to_state_version": state.state_version + 1,
        "before": audit.before,
        "actor": {"kind": "operator", "actor_id": audit.actor_id, "role": None},
        "cause": audit.reason,
        "created_at": audit.created_at,
        "change_rule": "apply_handoff_policy",
        "change": {"operation": "record_policy_operator_decision", "audit": audit},
    }
    with pytest.raises(ValueError):
        PolicyHandoffChange.model_validate(
            {**delta_doc, "actor": {"kind": "service", "actor_id": "other", "role": None}}
        )
    wrong = PolicyOperatorAudit.model_validate({**doc, "handoff_observation_id": "unrelated"})
    delta = PolicyHandoffChange.model_validate(
        {**delta_doc, "change": {"operation": "record_policy_operator_decision", "audit": wrong}}
    )
    with pytest.raises(ValueError, match="another policy"):
        apply_policy_handoff_change(state, delta)


async def test_command_outcome_requires_exact_failure_or_state(monkeypatch):
    from incident_platform.persistence.decisions.policy_handoff_records import PolicyHandoffOutcome

    command, selector, _, _, _, _, _ = await setup(monkeypatch)
    result = await command.submit(selector)
    for changes in ({"state": None}, {"failure_code": "invented"}, {"disposition": "failed"}):
        with pytest.raises(ValueError):
            PolicyHandoffOutcome.model_validate({**result.model_dump(mode="json"), **changes})


async def test_recorded_source_receipt_must_exist_independently(monkeypatch):
    command, selector, _, adapter, db, _, _ = await setup(monkeypatch, dt=True)

    async def missing(*args):
        return None

    monkeypatch.setattr(policy_handoff_access, "read_observation", missing)
    with pytest.raises(PersistenceError, match="saved action record is missing"):
        await command.submit(selector)
    assert not db.rows.get("decision_commands") and not adapter.received


async def test_concurrent_winner_outcome_is_checked_before_current_state_preparation(monkeypatch):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)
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
    monkeypatch.setattr(handoff_check, "prepare_on", must_not_prepare)
    assert await command.submit(selector) == winner
    assert reads == 2 and len(db.rows["state_deltas"]) == 1 and not adapter.received


async def test_second_handoff_cannot_replace_committed_final_state(monkeypatch):
    command, selector, handoff_check, adapter, db, storage, _ = await setup(monkeypatch)
    await handoff_check.adaptive.start(
        "another-stop", storage.state.run_id, storage.state.incident_id, "parent-trace"
    )
    history = await handoff_check.adaptive.route("another-stop")
    other = StopExecutionReference(
        service_id=handoff_check.adaptive.service_id,
        execution_id="another-stop",
        event_sequence=len(history.events) - 1,
        event_hash=history.last_hash,
    )
    winner = await command.submit(selector)
    with pytest.raises(PersistenceError, match="active head changed"):
        await command.submit(other)
    assert len(db.rows["decision_commands"]) == len(db.rows["state_deltas"]) == 1
    assert await command.recover(selector) == winner
    assert not adapter.received


def rehash_policy_observation(db, field, value):
    """Change the policy copies and leave the saved adaptive history intact."""
    import json

    from incident_platform.persistence.decisions.policy_handoff_records import (
        PolicyHandoffOutbox,
        PolicyHandoffOutcome,
        PolicyHandoffPreparation,
    )
    from incident_platform.state.policy_handoff_state import (
        PolicyHandoffChange,
        PolicyHandoffState,
        bind_policy_handoff_state,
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
        ("state_deltas", PolicyHandoffChange),
        ("decision_preparations", PolicyHandoffPreparation),
        ("state_versions", PolicyHandoffState),
        ("decision_outcomes", PolicyHandoffOutcome),
    ):
        row = db.rows[table][-1]
        doc = json.loads(row["document"])
        change(doc)
        checked = model.model_validate(doc)
        row["document"] = policy_bytes(checked)
        row["storage_sha256"] = hash_bytes(row["document"])
        if table == "state_versions":
            row["state_hash"] = policy_hash(checked).value
            state = checked
    row = db.rows["decision_outbox"][0]
    doc = json.loads(row["document"])
    doc["state"] = bind_policy_handoff_state(state)
    row["document"] = policy_bytes(PolicyHandoffOutbox.model_validate(doc))
    row["storage_sha256"] = hash_bytes(row["document"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider_calls", 999),
        ("handler_calls", 999),
        ("routing_facts_json", '{"invented":true}'),
        ("producer_profile_json", '{"max_agent_calls":999}'),
        ("source_receipt_ids", ["missing_source_receipt"]),
        ("trigger", "blocked"),
    ],
)
async def test_rehashed_policy_copies_cannot_replace_original_stop(
    monkeypatch, field, value
):
    command, selector, handoff_check, adapter, db, _, _ = await setup(monkeypatch)
    original = await handoff_check.adaptive.inspect(selector.execution_id)
    await command.submit(selector)
    rehash_policy_observation(db, field, value)
    assert await handoff_check.adaptive.inspect(selector.execution_id) == original
    with pytest.raises(PersistenceError, match="original saved"):
        await command.recover(selector)
    assert not adapter.received


async def test_sourceful_historical_acknowledgement_never_reenters_current_admission(monkeypatch):
    command, selector, handoff_check, adapter, _, _, _ = await setup(monkeypatch, sourceful=True)
    result = await command.submit(selector)
    calls = len(adapter.received)

    async def forbidden(*args, **kwargs):
        pytest.fail("historical acknowledgement requested current admission or permission")

    handoff_check.adaptive.routing_rules.facts_from_state = lambda _: pytest.fail(
        "reading the saved result ran the routing rules again"
    )
    monkeypatch.setattr(handoff_check, "prepare_on", forbidden)
    monkeypatch.setattr(handoff_check.adaptive, "route", forbidden)
    monkeypatch.setattr(handoff_check.adaptive.sources, "load_verified_view_on", forbidden)
    assert await command.recover(selector) == result
    assert await command.submit(selector) == result
    assert len(adapter.received) == calls


async def test_saved_policy_stop_requires_original_final_event(monkeypatch):
    from dataclasses import replace

    command, selector, handoff_check, adapter, _, _, _ = await setup(monkeypatch)
    await command.submit(selector)
    original = handoff_check.adaptive._load

    async def changed(*args, **kwargs):
        history = await original(*args, **kwargs)
        return replace(history, stopped=False)

    monkeypatch.setattr(handoff_check.adaptive, "_load", changed)
    with pytest.raises(PersistenceError, match="stop event differs from the original saved event"):
        await command.recover(selector)
    assert not adapter.received
