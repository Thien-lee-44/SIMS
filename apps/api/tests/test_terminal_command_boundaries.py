"""Command orchestration/serialization probes; never substitutes for real PG tests."""

import asyncio
import importlib.util
from pathlib import Path
from typing import cast

import pytest
from full_output_fixtures import fixture
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.schema import CreateTable
from test_terminal_state import full_binding, prepared

from incident_platform.persistence.associations import SopResolverIdentity
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.schema import (
    terminal_commands,
    terminal_outbox,
    terminal_outcomes,
    terminal_preparations,
)
from incident_platform.persistence.terminal_commands import (
    TerminalCommandStore,
    _digest,
    _document,
    _wire,
)
from incident_platform.persistence.terminal_records import (
    OperatorAuthorization,
    TerminalCommandOutcome,
    TerminalCommandRequest,
)
from incident_platform.persistence.terminal_sources import LoadedTerminalSources


def execution_reference():
    return {
        "owner_id": "synthetic-execution-owner",
        "execution_id": "synthetic-execution",
        "config_hash": {
            "hash_algorithm": "sha-256",
            "canonicalization_id": "plan04-jcs-rfc8785-v1",
            "value": "a" * 64,
        },
    }


class SyntheticExecutionOwner:
    """Unit-only independent snapshot, not a production runner/count authority."""

    def __init__(self, expected):
        self.expected = _wire(expected.intent)

    def verify_on(self, connection, selected):
        if _wire(selected.intent) != self.expected:
            raise PersistenceError("TERMINAL_EXECUTION_MISMATCH", "synthetic owned context changed")


def request(value=None):
    value = value or fixture()
    return TerminalCommandRequest.model_validate(
        {
            "schema_id": "terminal_command_request",
            "schema_version": "1.0.0",
            "command_id": "terminal-command",
            "delta_id": "terminal-delta",
            "event_id": "terminal-event",
            "service_id": "synthetic-service",
            "reason": "Non-operational synthetic command.",
            "intent": {
                "kind": "output2",
                "execution": execution_reference(),
                "candidate": value.output,
                "context": value.context,
                "policy": full_binding(value).bundle,
                "source_receipt_ids": ["owned-synthetic-evaluation"],
            },
        }
    )


def service(value=None, operators=None):
    value = value or fixture()
    engine = create_async_engine("postgresql+asyncpg://unused:unused@localhost/unused")
    ledger = SourceObservationStore(
        engine,
        sop_resolver=SopResolverIdentity(
            value.sources.resolver_id, value.sources.resolver_rules_version
        ),
        dt_verification=None,
    )
    return TerminalCommandStore(
        ledger,
        service_id="synthetic-service",
        clock=lambda: "2026-10-25T07:00:00.000Z",
        full_output_analysis=full_binding(value),
        operators=operators,
        execution_owner=SyntheticExecutionOwner(request(value)),
    )


def test_owned_terminal_migration_is_additive_and_exact():
    path = Path(__file__).resolve().parents[1] / "alembic/versions/0004_owned_terminal_commands.py"
    spec = importlib.util.spec_from_file_location("terminal_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.down_revision == "0003_owned_source_observations"
    tables = (terminal_commands, terminal_preparations, terminal_outcomes, terminal_outbox)
    for table in tables:
        assert (
            str(CreateTable(table).compile(dialect=postgresql.dialect())).strip()
            in module.STATEMENTS
        )
        assert any(
            f"ON {table.name} FOR EACH STATEMENT" in statement for statement in module.STATEMENTS
        )
    assert not any("ALTER TABLE" in statement for statement in module.STATEMENTS)


@pytest.mark.parametrize("field", ["service", "policy", "actor", "raw", "duplicate_sources"])
async def test_request_preflight_rejects_before_storage_or_assessment(field):
    store, original = service(), request()
    doc = original.model_dump(mode="json")
    if field == "service":
        doc["service_id"] = "other"
    elif field == "policy":
        doc["intent"]["policy"]["assessor_timeout_ms"] += 1
    elif field == "actor":
        doc["actor_id"] = "caller-claimed-operator"
    elif field == "raw":
        doc["intent"]["context"]["basis"]["kind"] = "raw_evidence"
    else:
        doc["intent"]["source_receipt_ids"] *= 2
    with pytest.raises((PersistenceError, ValidationError)):
        store._request(doc)
    assert store._output2.assessor.calls == []


@pytest.mark.parametrize("field", ["bytes", "canonical", "version"])
def test_command_inspection_does_not_accept_tampered_or_future_documents(field):
    value = request()
    raw = _wire(value)
    if field == "canonical":
        raw += b" "
    elif field == "version":
        raw = raw.replace(b'"schema_version":"1.0.0"', b'"schema_version":"1.1.0"')
    row = {"document": raw, "storage_sha256": _digest(raw).value}
    if field == "bytes":
        row["storage_sha256"] = "a" * 64
    with pytest.raises((PersistenceError, ValidationError)):
        _document(cast(RowMapping, row), TerminalCommandRequest)


async def test_genuine_preparation_keeps_exact_original_observation():
    value, _, proposal = await prepared()
    store, intent = service(value), request(value)
    produced = store._prepared_acceptance(
        intent, "2026-10-25T07:00:00.000Z", proposal, b"original-material"
    )
    assert produced.acceptance.outcome == "accepted_recommendation"
    assert produced.assessment == proposal.assessment
    assert produced.delta.before == intent.before
    assert produced.delta.change.decision == proposal.decision
    assert produced.source_material == "original-material"
    # This direct helper call is only a pure conversion test, never an owned row.
    assert produced.request_hash == _digest(_wire(intent))


@pytest.mark.parametrize("failure", ["unknown", "cancel_unknown", "cancel", "failure"])
async def test_submit_never_redispatches_or_labels_uncertain_commit_as_failed(monkeypatch, failure):
    store, intent = service(), request()
    calls = []

    async def reserve(value):
        calls.append("reserve")
        return None, "2026-10-25T07:00:00.000Z"

    async def prepare(value, created):
        calls.append("prepare")
        if failure == "unknown":
            raise CommitOutcomeUnknown()
        if failure.startswith("cancel"):
            error = asyncio.CancelledError()
            if failure == "cancel_unknown":
                error.add_note("COMMIT_OUTCOME_UNKNOWN")
            raise error
        raise PersistenceError("SYNTHETIC_FAILURE", "Non-operational source failure")

    async def fail(value, disposition, code):
        calls.append(disposition)

    monkeypatch.setattr(store, "_reserve", reserve)
    monkeypatch.setattr(store, "_prepare", prepare)
    monkeypatch.setattr(store, "_failure", fail)
    with pytest.raises((PersistenceError, asyncio.CancelledError)):
        await store.submit(intent)
    assert calls == ["reserve", "prepare"] + (
        []
        if failure in {"unknown", "cancel_unknown"}
        else ["cancelled" if failure == "cancel" else "failed"]
    )


async def test_completed_idempotent_command_never_calls_assessor(monkeypatch):
    store, intent = service(), request()
    outcome = TerminalCommandOutcome(
        schema_id="terminal_command_outcome",
        schema_version="1.0.0",
        command_id=intent.command_id,
        request_hash=_digest(_wire(intent)),
        disposition="failed",
        state=None,
        failure_code="SYNTHETIC_FAILURE",
    )

    async def reserve(value):
        return outcome, "2026-10-25T07:00:00.000Z"

    monkeypatch.setattr(store, "_reserve", reserve)
    assert await store.submit(intent) == outcome
    assert store._output2.assessor.calls == []


@pytest.mark.parametrize("mode", ["deny", "mutate", "flag", "async"])
def test_operator_transaction_owner_is_required_and_cannot_return_a_claimed_flag(mode):
    intent = request()
    authorization = OperatorAuthorization(
        authorization_id="synthetic-auth",
        actor_id="synthetic-operator",
        source_id="synthetic-identity-owner",
        policy_version="r1",
        request_hash=_digest(_wire(intent)),
    )

    class NoOperationalGrant:
        def verify_on(self, connection, selected, command):
            if mode == "deny":
                raise PersistenceError("OPERATOR_DENIED", "No operational grant exists")
            if mode == "mutate":
                object.__setattr__(command, "reason", "Different intent")
                return None
            if mode == "async":

                async def unsupported_external_check():
                    raise AssertionError("must never await external authorization")

                return unsupported_external_check()
            return True

    store = service(operators=NoOperationalGrant())
    with pytest.raises(PersistenceError):
        store._verify_operator_on(object(), intent, authorization)
    assert intent.reason == "Non-operational synthetic command."


async def test_terminal_source_material_is_typed_and_not_just_source_ids():
    value, state, _ = await prepared()
    from full_output_fixtures import CurrentEvaluations

    view = LoadedTerminalSources(state, value.sources, CurrentEvaluations(value), None)
    material = view.material(request(value))
    assert b"claim-assessment" in material and b"Synthetic template A" in material
    value.sources.sops.clear()
    with pytest.raises(PersistenceError, match="no longer deterministically valid"):
        view.material(request(value))


@pytest.mark.parametrize("mode", ["count", "config", "unknown", "mutate", "flag", "async"])
def test_execution_owner_binds_actual_context_and_rejects_unknown_or_mutated_scope(mode):
    store, original = service(), request()
    selected = original.model_copy(deep=True)
    if mode in {"count", "config"}:
        if mode == "count":
            object.__setattr__(selected.intent.context.counts, "agent_call_count", 999)
        else:
            object.__setattr__(selected.intent.execution.config_hash, "value", "b" * 64)
    else:

        class InvalidOwner:
            def verify_on(self, connection, command):
                if mode == "unknown":
                    raise PersistenceError(
                        "TERMINAL_EXECUTION_MISMATCH", "in-flight counts unavailable"
                    )
                if mode == "mutate":
                    object.__setattr__(command.intent.context.counts, "agent_call_count", 999)
                    return None
                if mode == "async":

                    async def external():
                        raise AssertionError("external owner must not be awaited")

                    return external()
                return True

        store._execution_owner = InvalidOwner()
    with pytest.raises(PersistenceError):
        store._verify_execution_on(object(), selected)
    assert original.intent.context.counts.agent_call_count != 999


def test_execution_owner_valid_exact_observation_is_not_modified():
    store, original = service(), request()
    expected = _wire(original)
    assert store._verify_execution_on(object(), original) is None
    assert _wire(original) == expected


@pytest.mark.parametrize("mode", ["raise", "timeout", "information_required", "rejected"])
@pytest.mark.parametrize("recovery", [False, True])
async def test_actual_acceptance_failure_is_distinct_from_nonterminal_observation(
    monkeypatch, mode, recovery
):
    from contextlib import asynccontextmanager

    from test_full_output_validation import valid_case

    from incident_platform.output.terminal import prepare_output2_terminal
    from incident_platform.persistence import terminal_commands as module
    from incident_platform.persistence.records import storage_digest
    from incident_platform.state.loader import parse_incident_state

    value = fixture()
    if mode == "information_required":
        value = valid_case("retained_missing")
    elif mode == "rejected":
        value.output["assessment"]["claims"][0]["evidence_refs"][0]["evidence_id"] = (
            "unknown-evidence"
        )
    entered = asyncio.Event()

    class FailingAssessor:
        async def assess(self, claims):
            entered.set()
            if mode == "raise":
                raise RuntimeError("PRIVATE assessor transport details")
            await asyncio.Event().wait()

    binding = (
        full_binding(value)
        if mode == "information_required"
        else full_binding(value, FailingAssessor())
    )
    # Exercise the real installed 1s supervision, not a fabricated failed result.
    state = parse_incident_state(value.state)
    intent = request(value)
    proposal = await prepare_output2_terminal(
        value.output,
        state,
        value.context,
        binding=binding,
        assessment_id=intent.command_id,
        decision_id=intent.command_id,
        reason=intent.reason,
    )
    expected = "failed" if mode in {"raise", "timeout"} else mode
    assert proposal.result.outcome == expected
    assert entered.is_set() == (mode in {"raise", "timeout"})
    store = service(value)
    preparation = store._prepared_acceptance(
        intent, "2026-10-25T07:00:00.000Z", proposal, b"owned-material"
    )
    before = _wire(preparation)
    assert preparation.assessment is None and preparation.delta is None

    class Result:
        def mappings(self):
            return self

        def one_or_none(self):
            return {"document": before, "storage_sha256": storage_digest(before)}

    class Connection:
        async def execute(self, statement):
            return Result()

    @asynccontextmanager
    async def transaction(engine):
        yield Connection()

    async def current(*args, **kwargs):
        return state

    async def owned(*args):
        return {"created_at": "2026-10-25T07:00:00.000Z"}

    async def absent(*args):
        return None

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "_current", current)
    monkeypatch.setattr(store, "_owned_request", owned)
    monkeypatch.setattr(store, "_outcome", absent)
    # Real finalization and actual outcome serialization; only database I/O is a unit double.
    result = await (store.resume_prepared(intent) if recovery else store._finish(intent))
    assert result.disposition == ("failed" if expected == "failed" else "not_terminal")
    assert result.failure_code == ("TERMINAL_ACCEPTANCE_FAILED" if expected == "failed" else None)
    assert result.state is None and _wire(preparation) == before
    assert b"PRIVATE" not in _wire(result) and b"PRIVATE" not in before


@pytest.mark.parametrize(
    "narrow", ["entities", "relations", "attributes", "relation-types", "complete"]
)
@pytest.mark.parametrize("when", ["material", "after-assessor"])
async def test_terminal_sources_require_current_coverage_of_complete_owned_proof(narrow, when):
    from dataclasses import replace

    from full_output_fixtures import CurrentEvaluations
    from test_current_context_proof import grant, owned_view
    from test_digital_twin_context import _environment
    from test_full_output_acceptance import SyntheticAssessor

    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.output.terminal import prepare_output2_terminal
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.loader import parse_incident_state

    value = fixture()
    state = parse_incident_state(value.state)
    env = _environment(state=bind_incident_state(state), selected_attribute_ids=("sample",))
    env.sources.state = value.state
    retained = env.service.retrieve(env.query)
    reference = env.sources.retain(retained)
    view = owned_view(env, retained)
    value.context_update(dt_contexts=[reference])
    value.output["assessment"]["claims"][0]["digital_twin_refs"] = [
        {
            "context": reference.model_dump(mode="json"),
            "entity_ids": [entity.entity_id for entity in retained.entities],
            "relation_ids": [relation.relation_id for relation in retained.relations],
        }
    ]
    loaded = LoadedTerminalSources(
        state, value.sources, CurrentEvaluations(value), view.context_service
    )
    command = request(value)
    assert loaded.material(command)
    restrictions = {
        "entities": {"permitted_entity_ids": ("asset-1",)},
        "relations": {"permitted_relation_ids": ()},
        "attributes": {"permitted_attribute_ids": ()},
        "relation-types": {"permitted_relation_types": ()},
        "complete": {"scope_complete": False},
    }
    narrowed = grant(env, **restrictions[narrow])
    if when == "material":
        env.policy.access = narrowed
        with pytest.raises(DtContextValidationError):
            loaded.material(command)
    else:

        class NarrowingAssessor(SyntheticAssessor):
            async def assess(self, claims):
                judgments = await super().assess(claims)
                env.policy.access = narrowed
                return judgments

        binding = replace(full_binding(value, NarrowingAssessor()), contexts=view.context_service)
        proposal = await prepare_output2_terminal(
            value.output,
            state,
            value.context,
            binding=binding,
            assessment_id="narrowed-assessment",
            decision_id="narrowed-decision",
            reason="Synthetic current-source boundary check.",
        )
        assert proposal.result.outcome == "failed"
        assert proposal.assessment is None and proposal.decision is None
    # Historical verification keeps the original permission and bytes; this is not freshness.
    assert env.service.verify_retained(reference) == retained
    assert env.sources.retain(retained) == reference


class StoredRows:
    """Queued database read double; unexpected writes fail rather than succeed."""

    def __init__(self, *rows):
        self.rows = iter(rows)

    async def execute(self, statement):
        assert statement.is_select
        self.row = next(self.rows)
        return self

    def mappings(self):
        return self

    def one_or_none(self):
        return self.row

    def one(self):
        assert self.row is not None
        return self.row


def stored(value, **index):
    from incident_platform.persistence.records import storage_digest

    raw = _wire(value)
    return {"document": raw, "storage_sha256": storage_digest(raw), **index}


@pytest.mark.parametrize("fault", ["missing", "intent", "index"])
async def test_owned_reservation_reader_rejects_missing_or_mismatched_ownership(fault):
    store, intent = service(), request()
    selected = intent.model_copy(update={"reason": "Different caller intent"}) if fault == "intent" else intent
    row = stored(selected, run_id=intent.before.run_id, incident_id=intent.before.incident_id,
                 state_version=intent.before.state_version + (fault == "index"))
    with pytest.raises(PersistenceError):
        await store._owned_request(StoredRows(None if fault == "missing" else row), intent)


@pytest.mark.parametrize("failure", ["cancel", "cancel_unknown", "source", "storage", "unknown"])
@pytest.mark.parametrize("retention_fails", [False, True])
async def test_finish_uncertainty_never_overwrites_unknown_or_masks_original_failure(
    monkeypatch, failure, retention_fails
):
    store, intent = service(), request()
    errors = {
        "cancel": asyncio.CancelledError(), "cancel_unknown": asyncio.CancelledError(),
        "source": PersistenceError("TERMINAL_SOURCE_DRIFT", "original source failure"),
        "storage": PersistenceError("TERMINAL_STORAGE_MISMATCH", "original storage failure"),
        "unknown": CommitOutcomeUnknown(),
    }
    original = errors[failure]
    if failure == "cancel_unknown":
        original.add_note("COMMIT_OUTCOME_UNKNOWN")
    retained = []

    async def finish(value):
        raise original

    async def retain(*args):
        retained.append(args[1:])
        if retention_fails:
            raise PersistenceError("RETENTION_UNAVAILABLE", "secondary failure")

    monkeypatch.setattr(store, "_finish_transaction", finish)
    monkeypatch.setattr(store, "_failure", retain)
    with pytest.raises((PersistenceError, asyncio.CancelledError)) as caught:
        await store._finish(intent)
    assert caught.value is original
    assert bool(retained) == (failure in {"cancel", "source"})
    assert any("RETENTION_UNCERTAIN" in note for note in getattr(original, "__notes__", ())) == (
        retention_fails and bool(retained)
    )


@pytest.mark.parametrize("fault", ["command", "delta", "missing_delta", "missing_assessment", "source", "assessment", "decision", "actor"])
async def test_finalization_rejects_inconsistent_owned_preparation_before_state_publication(
    monkeypatch, fault
):
    from contextlib import asynccontextmanager

    from full_output_fixtures import CurrentEvaluations

    from incident_platform.persistence import terminal_commands as module
    from incident_platform.persistence.terminal_records import TerminalCommandPreparation
    from incident_platform.state.loader import parse_incident_state

    value = fixture()
    store, intent = service(value), request(value)
    state = parse_incident_state(value.state)
    from incident_platform.output.terminal import prepare_output2_terminal

    proposal = await prepare_output2_terminal(
        value.output, state, value.context, binding=full_binding(value),
        assessment_id=intent.command_id, decision_id=intent.command_id, reason=intent.reason,
    )
    loaded = LoadedTerminalSources(state, value.sources, CurrentEvaluations(value), None)
    preparation = store._prepared_acceptance(
        intent, "2026-10-25T07:00:00.000000Z", proposal, loaded.material(intent)
    )
    doc = preparation.model_dump(mode="json")
    if fault == "command":
        doc["command_id"] = "other-command"
    elif fault == "delta":
        doc["delta"]["delta_id"] = "other-delta"
    elif fault == "missing_delta":
        doc["delta"] = None
    elif fault == "missing_assessment":
        doc["assessment"] = None
    elif fault == "source":
        doc["source_material"] = "changed source material"
    elif fault == "assessment":
        doc["assessment"]["assessment_id"] = "other-assessment"
    elif fault == "decision":
        doc["delta"]["change"]["decision"]["assessment"]["artifact_hash"]["value"] = "a" * 64
    else:
        doc["delta"]["actor"]["actor_id"] = "other-service"
    altered = TerminalCommandPreparation.model_validate(doc)

    @asynccontextmanager
    async def transaction(engine):
        yield StoredRows(stored(altered))

    async def current(*args, **kwargs):
        return state

    async def owned(*args):
        return {"created_at": "2026-10-25T07:00:00.000000Z"}

    async def absent(*args):
        return None

    async def sources(*args):
        return loaded

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "_current", current)
    monkeypatch.setattr(module, "load_terminal_sources", sources)
    monkeypatch.setattr(store, "_owned_request", owned)
    monkeypatch.setattr(store, "_outcome", absent)
    messages = {
        "command": "another exact command", "delta": "differs from original intent",
        "missing_delta": "requires its produced delta", "missing_assessment": "observation required",
        "source": "material changed", "assessment": "requested candidate/context",
        "decision": "differs from original acceptance", "actor": "semantics differ",
    }
    with pytest.raises(PersistenceError, match=messages[fault]):
        await store._finish_transaction(intent)


async def terminal_case():
    from test_terminal_state import terminal_delta

    from incident_platform.state.loader import parse_incident_state
    from incident_platform.state.terminal_transition import apply_terminal_delta

    value, _, proposal = await prepared()
    active = parse_incident_state(value.state)
    delta = terminal_delta(active, proposal.decision)
    return value, active, delta, apply_terminal_delta(active, delta)


@pytest.mark.parametrize("fault", ["index", "orphan"])
async def test_pending_outbox_requires_actual_matching_committed_outcome(monkeypatch, fault):
    from contextlib import asynccontextmanager

    from incident_platform.persistence import terminal_commands as module
    from incident_platform.persistence.terminal_records import PendingTerminalEvent
    from incident_platform.state.terminal import bind_terminal_state

    value, _, _, terminal = await terminal_case()
    store = service(value)
    event = PendingTerminalEvent(
        schema_id="terminal_outbox_event", schema_version="1.0.0",
        event_id="event", command_id="command", state=bind_terminal_state(terminal),
        terminal_decision_id=terminal.terminal.decision_id, operator_audit=None, delivery_status="pending",
    )
    row = stored(event, event_id="other" if fault == "index" else event.event_id,
                 command_id=event.command_id, run_id=terminal.run_id,
                 incident_id=terminal.incident_id, state_version=terminal.state_version)

    @asynccontextmanager
    async def transaction(engine):
        yield StoredRows(row)

    async def absent(*args):
        return None

    monkeypatch.setattr(module, "read_transaction", transaction)
    monkeypatch.setattr(store, "_outcome", absent)
    with pytest.raises(PersistenceError):
        await store.pending_event(event.event_id)


async def test_missing_incident_and_mismatched_terminal_index_fail_closed():
    from incident_platform.persistence import terminal_commands as module
    from incident_platform.persistence.records import storage_digest
    from incident_platform.state.terminal import canonical_terminal_record, terminal_hash

    with pytest.raises(PersistenceError, match="canonical incident"):
        await module._current(StoredRows(None), "run", "incident", lock=True)
    _, _, _, terminal = await terminal_case()
    raw = canonical_terminal_record(terminal)
    row = {"document": raw, "storage_sha256": storage_digest(raw),
           "run_id": terminal.run_id, "incident_id": terminal.incident_id,
           "state_version": terminal.state_version + 1, "state_hash": terminal_hash(terminal).value}
    with pytest.raises(PersistenceError, match="State2 index"):
        module._lifecycle(row)


@pytest.mark.parametrize("fault", ["command", "disposition", "request"])
async def test_outcome_reader_checks_original_index_and_request_binding(monkeypatch, fault):
    store, intent = service(), request()
    outcome = TerminalCommandOutcome(
        schema_id="terminal_command_outcome", schema_version="1.0.0",
        command_id="other" if fault == "command" else intent.command_id,
        request_hash=_digest(b"different request") if fault == "request" else _digest(_wire(intent)),
        disposition="failed", state=None, failure_code="SYNTHETIC_FAILURE",
    )
    row = stored(outcome, disposition="cancelled" if fault == "disposition" else "failed")

    async def owned(*args):
        return {}

    monkeypatch.setattr(store, "_owned_request", owned)
    with pytest.raises(PersistenceError):
        await store._outcome(StoredRows(row, stored(intent)), intent.command_id)


@pytest.mark.parametrize("fault", ["engine", "transaction", "missing_receipts", "missing_owned", "scope"])
async def test_source_loader_requires_transaction_owned_exact_selected_receipts(monkeypatch, fault):
    from types import SimpleNamespace

    from incident_platform.persistence import terminal_sources as module
    from incident_platform.state.loader import parse_incident_state

    store, intent = service(), request()
    if fault == "missing_receipts":
        doc = intent.model_dump(mode="json")
        doc["intent"]["source_receipt_ids"] = []
        intent = TerminalCommandRequest.model_validate(doc)
    state = parse_incident_state(fixture().state)
    ledger = store._sources
    connection = SimpleNamespace(engine=object() if fault == "engine" else ledger.engine,
                                 in_transaction=lambda: fault != "transaction")

    async def version(*args):
        return object()

    async def reader(*args):
        return object()

    async def view(*args, **kwargs):
        return object()

    async def known(*args):
        if fault == "missing_owned":
            return None
        reference = intent.intent.context.sop_evaluations[0].model_copy(
            update={"evaluation_id": "another-owned-evaluation"}
        )
        return SimpleNamespace(reference=reference)

    monkeypatch.setattr(module, "_version", version)
    monkeypatch.setattr(module, "_state", lambda row: state)
    monkeypatch.setattr(module, "state_source_reader", reader)
    monkeypatch.setattr(ledger, "load_verified_view_on", view)
    monkeypatch.setattr(module, "_known", known)
    with pytest.raises((PersistenceError, ValueError)):
        await module.load_terminal_sources(ledger, connection, intent)


@pytest.mark.parametrize("fault", ["context", "oversize"])
def test_installed_acceptance_context_and_candidate_size_are_admission_gates(fault):
    value = fixture()
    if fault == "oversize":
        value.context_update(policy={**value.context.policy.model_dump(), "max_raw_output_chars": 1})
    store, intent = service(value), request(value)
    if fault == "context":
        doc = intent.model_dump(mode="json")
        doc["intent"]["context"]["handoff_decision_requested"] += " changed"
        intent = TerminalCommandRequest.model_validate(doc)
    with pytest.raises(PersistenceError):
        store._request(intent)
    assert not store._output2.assessor.calls


@pytest.mark.parametrize("fault", ["revision_missing", "unexpected_revision", "not_installed", "material"])
async def test_operator_contract_never_implies_active_source_or_authorization(fault):
    from incident_platform.persistence.terminal_records import OperatorIntent
    from incident_platform.state.terminal import bind_terminal_state

    value, active, _, terminal = await terminal_case()
    doc = {"kind": "operator", "before": bind_terminal_state(terminal),
           "decision": "revise" if fault == "revision_missing" else "accept",
           "proposed_revision": value.output if fault == "unexpected_revision" else None}
    if fault in {"revision_missing", "unexpected_revision"}:
        with pytest.raises(ValidationError):
            OperatorIntent.model_validate(doc)
        return
    intent = request(value).model_copy(update={"intent": OperatorIntent.model_validate(doc)})
    if fault == "not_installed":
        with pytest.raises(PersistenceError, match="not installed"):
            service(value)._request(intent)
    else:
        loaded = LoadedTerminalSources(active, value.sources, None, None)
        with pytest.raises(TypeError, match="do not manufacture"):
            loaded.material(intent)


@pytest.mark.parametrize("fault", ["state", "failure_code"])
def test_outcome_shape_cannot_fabricate_committed_or_failure_semantics(fault):
    doc = {"schema_id": "terminal_command_outcome", "schema_version": "1.0.0",
           "command_id": "command", "request_hash": _digest(b"request"),
           "disposition": "committed" if fault == "state" else "failed",
           "state": None, "failure_code": None}
    with pytest.raises(ValidationError):
        TerminalCommandOutcome.model_validate(doc)


@pytest.mark.parametrize("failure", ["cancel", "source"])
async def test_preparation_failure_retention_cannot_mask_original_exception(monkeypatch, failure):
    store, intent = service(), request()
    original = asyncio.CancelledError() if failure == "cancel" else ValueError("private original failure")

    async def reserve(*args):
        return None, "2026-10-25T07:00:00.000Z"

    async def prepare(*args):
        raise original

    async def failed(*args):
        raise PersistenceError("RETENTION_UNAVAILABLE", "secondary failure")

    monkeypatch.setattr(store, "_reserve", reserve)
    monkeypatch.setattr(store, "_prepare", prepare)
    monkeypatch.setattr(store, "_failure", failed)
    with pytest.raises((ValueError, asyncio.CancelledError)) as caught:
        await store.submit(intent)
    assert caught.value is original
    assert any("RETENTION_UNCERTAIN" in note for note in original.__notes__)


@pytest.mark.parametrize("operation", ["reserve", "prepare"])
async def test_head_change_rejects_before_command_or_assessor_effects(monkeypatch, operation):
    from contextlib import asynccontextmanager

    from incident_platform.persistence import terminal_commands as module

    value, _, _, terminal = await terminal_case()
    store, intent = service(value), request(value)

    @asynccontextmanager
    async def transaction(engine):
        yield StoredRows(None)

    async def current(*args, **kwargs):
        return terminal

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "_current", current)
    with pytest.raises(PersistenceError, match="canonical head|active basis changed"):
        if operation == "reserve":
            await store._reserve(intent)
        else:
            await store._prepare(intent, "2026-10-25T07:00:00.000000Z")
    assert not store._output2.assessor.calls


async def test_terminal_state_publication_requires_exactly_one_head_cas():
    from types import SimpleNamespace

    value, _, delta, terminal = await terminal_case()
    store, intent = service(value), request(value)
    writes = []

    class Connection:
        async def execute(self, statement):
            writes.append(statement)
            return SimpleNamespace(rowcount=0)

    with pytest.raises(PersistenceError, match="CAS did not update exactly one"):
        await store._publish(Connection(), intent, delta, terminal)
    assert len(writes) == 3
    assert writes[-1].is_update
    # No command receipt is inserted after a failed CAS; enclosing real
    # transactions are responsible for rolling back these staged writes.
