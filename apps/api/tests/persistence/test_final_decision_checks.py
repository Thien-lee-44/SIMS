"""Command orchestration/serialization probes; never substitutes for real PG tests."""

import asyncio
from typing import cast

import pytest
from output_test_data import make_test_output
from pydantic import ValidationError
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import create_async_engine
from test_final_incident_state import full_binding, prepared

from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, INFORMATION_REQUIRED
from incident_platform.output.acceptance import ACCEPTANCE_FAILED
from incident_platform.persistence.associations import SopResolverIdentity
from incident_platform.persistence.decisions.final_decision_commands import (
    DecisionCommandStore,
    _digest,
    _document,
    _wire,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_REVIEW_CANCELLED,
    DECISION_REVIEW_FAILED,
    DecisionCommandOutcome,
    DecisionCommandRequest,
    OperatorAuthorization,
)
from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    DECISION_EXECUTION_MISMATCH,
    DECISION_SOURCE_DRIFT,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.state.final_state import DecisionRecord


def execution_reference():
    return {
        "service_id": "sample-completion-check",
        "execution_id": "synthetic-execution",
        "config_hash": {
            "hash_algorithm": "sha-256",
            "json_format": "rfc8785",
            "value": "a" * 64,
        },
    }


class CopyingExecutionCheck:
    """Makes a copy of the expected intent so the test can detect changes."""

    def __init__(self, expected):
        self.expected = _wire(expected.intent)

    def verify_on(self, connection, selected):
        if _wire(selected.intent) != self.expected:
            raise PersistenceError(DECISION_EXECUTION_MISMATCH, "the run context changed")


def request(value=None):
    value = value or make_test_output()
    return DecisionCommandRequest.model_validate(
        {
            "schema_id": "decision_request",
            "command_id": "final-command",
            "delta_id": "final-delta",
            "event_id": "final-event",
            "service_id": "synthetic-service",
            "reason": "Non-operational synthetic command.",
            "intent": {
                "kind": "state_output",
                "execution": execution_reference(),
                "candidate": value.output,
                "context": value.context,
                "policy": full_binding(value).bundle,
                "source_receipt_ids": ["sample-procedure-read"],
            },
        }
    )


def service(value=None, operators=None):
    value = value or make_test_output()
    engine = create_async_engine("postgresql+asyncpg://unused:unused@localhost/unused")
    ledger = SourceObservationStore(
        engine,
        sop_resolver=SopResolverIdentity(
            value.sources.resolver_id, value.sources.source_rules
        ),
        dt_verification=None,
    )
    return DecisionCommandStore(
        ledger,
        service_id="synthetic-service",
        clock=lambda: "2026-10-25T07:00:00.000Z",
        state_review=full_binding(value),
        operators=operators,
        completion_check=CopyingExecutionCheck(request(value)),
    )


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
    assert store._state_review.assessor.calls == []


@pytest.mark.parametrize("field", ["bytes", "spaces", "old shape"])
def test_command_reader_rejects_changed_bytes_and_old_records(field):
    value = request()
    raw = _wire(value)
    if field == "spaces":
        raw += b" "
    elif field == "old shape":
        raw = raw.replace(b'"schema_id":"decision_request"',
                          b'"schema_id":"unsupported_decision_request","schema_version":"unexpected_format"')
        assert raw != _wire(value)
    row = {"document": raw, "storage_sha256": _digest(raw).value}
    if field == "bytes":
        row["storage_sha256"] = "a" * 64
    with pytest.raises((PersistenceError, ValidationError)):
        _document(cast(RowMapping, row), DecisionCommandRequest)


async def test_genuine_preparation_keeps_exact_original_observation():
    value, _, proposal = await prepared()
    store, intent = service(value), request(value)
    produced = store._prepared_acceptance(
        intent, "2026-10-25T07:00:00.000Z", proposal, b"original-material"
    )
    assert produced.acceptance.outcome == ACCEPTED_RECOMMENDATION
    assert produced.assessment == proposal.assessment
    assert produced.delta.before == intent.before
    assert produced.delta.change.decision == proposal.decision
    assert produced.source_material == "original-material"
    # Use test data to check the conversion before involving a database.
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
                error.add_note(COMMIT_OUTCOME_UNKNOWN)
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
        else [DECISION_REVIEW_CANCELLED if failure == "cancel" else DECISION_REVIEW_FAILED]
    )


async def test_completed_idempotent_command_never_calls_assessor(monkeypatch):
    store, intent = service(), request()
    outcome = DecisionCommandOutcome(
        schema_id="decision_result",
        command_id=intent.command_id,
        request_hash=_digest(_wire(intent)),
        disposition=DECISION_REVIEW_FAILED,
        state=None,
        failure_code="SYNTHETIC_FAILURE",
    )

    async def reserve(value):
        return outcome, "2026-10-25T07:00:00.000Z"

    monkeypatch.setattr(store, "_reserve", reserve)
    assert await store.submit(intent) == outcome
    assert store._state_review.assessor.calls == []


@pytest.mark.parametrize("mode", ["deny", "mutate", "flag", "async"])
def test_operator_check_requires_a_grant_from_the_database_transaction(mode):
    intent = request()
    authorization = OperatorAuthorization(
        authorization_id="synthetic-auth",
        actor_id="synthetic-operator",
        source_id="sample-grant-source",
        policy_version="allow_operator_review",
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


async def test_decision_source_material_is_typed_and_not_just_source_ids():
    value, state, _ = await prepared()
    from output_test_data import CurrentEvaluations

    view = LoadedDecisionSources(state, value.sources, CurrentEvaluations(value), None)
    material = view.material(request(value))
    assert b"claim-assessment" in material and b"Synthetic template A" in material
    value.sources.sops.clear()
    with pytest.raises(PersistenceError, match="no longer passes the output rules"):
        view.material(request(value))


@pytest.mark.parametrize("mode", ["count", "config", "unknown", "mutate", "flag", "async"])
def test_execution_check_rejects_unknown_or_changed_run_context(mode):
    store, original = service(), request()
    selected = original.model_copy(deep=True)
    if mode in {"count", "config"}:
        if mode == "count":
            object.__setattr__(selected.intent.context.counts, "agent_call_count", 999)
        else:
            object.__setattr__(selected.intent.execution.config_hash, "value", "b" * 64)
    else:

        class InvalidExecutionCheck:
            def verify_on(self, connection, command):
                if mode == "unknown":
                    raise PersistenceError(
                        DECISION_EXECUTION_MISMATCH, "in-flight counts unavailable"
                    )
                if mode == "mutate":
                    object.__setattr__(command.intent.context.counts, "agent_call_count", 999)
                    return None
                if mode == "async":

                    async def external():
                        raise AssertionError("the external check must run without awaiting")

                    return external()
                return True

        store._completion_check = InvalidExecutionCheck()
    with pytest.raises(PersistenceError):
        store._verify_execution_on(object(), selected)
    assert original.intent.context.counts.agent_call_count != 999


def test_execution_check_keeps_a_matching_observation():
    store, original = service(), request()
    expected = _wire(original)
    assert store._verify_execution_on(object(), original) is None
    assert _wire(original) == expected


@pytest.mark.parametrize("mode", ["raise", "timeout", INFORMATION_REQUIRED, "rejected"])
@pytest.mark.parametrize("recovery", [False, True])
async def test_actual_acceptance_failure_is_distinct_from_unfinished_observation(
    monkeypatch, mode, recovery
):
    from contextlib import asynccontextmanager

    from test_full_output_validation import valid_case

    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.output.final_decision import prepare_decision_with_state_review
    from incident_platform.persistence.decisions import final_decision_commands as module
    from incident_platform.state.loader import parse_incident_state

    value = make_test_output()
    if mode == INFORMATION_REQUIRED:
        value = valid_case("saved_missing_items")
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
        if mode == INFORMATION_REQUIRED
        else full_binding(value, FailingAssessor())
    )
    # Exercise the real installed 1s supervision, not a fabricated failed result.
    state = parse_incident_state(value.state)
    intent = request(value)
    proposal = await prepare_decision_with_state_review(
        value.output,
        state,
        value.context,
        binding=binding,
        assessment_id=intent.command_id,
        decision_id=intent.command_id,
        reason=intent.reason,
    )
    expected = ACCEPTANCE_FAILED if mode in {"raise", "timeout"} else mode
    assert proposal.result.outcome == expected
    assert entered.is_set() == (mode in {"raise", "timeout"})
    store = service(value)
    preparation = store._prepared_acceptance(
        intent, "2026-10-25T07:00:00.000Z", proposal, b"saved-source-bytes"
    )
    before = _wire(preparation)
    assert preparation.assessment is None and preparation.delta is None

    class Result:
        def mappings(self):
            return self

        def one_or_none(self) -> dict[str, bytes | str]:
            return {"document": before, "storage_sha256": hash_bytes(before)}

    class Connection:
        async def execute(self, statement):
            return Result()

    @asynccontextmanager
    async def transaction(engine):
        yield Connection()

    async def current(*args, **kwargs):
        return state

    async def load_reserved_test_request(*args):
        return {"created_at": "2026-10-25T07:00:00.000Z"}

    async def absent(*args):
        return None

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "_current", current)
    monkeypatch.setattr(store, "_load_reserved_request", load_reserved_test_request)
    monkeypatch.setattr(store, "_outcome", absent)
    # Real finalization and actual outcome serialization; only database I/O is a unit double.
    result = await (store.resume_prepared(intent) if recovery else store._finish(intent))
    assert result.disposition == (DECISION_REVIEW_FAILED if expected == ACCEPTANCE_FAILED else "not_finished")
    assert result.failure_code == ("DECISION_ACCEPTANCE_FAILED" if expected == ACCEPTANCE_FAILED else None)
    assert result.state is None and _wire(preparation) == before
    assert b"PRIVATE" not in _wire(result) and b"PRIVATE" not in before


@pytest.mark.parametrize(
    "narrow", ["entities", "relations", "attributes", "relation-types", "complete"]
)
@pytest.mark.parametrize("when", ["material", "after-assessor"])
async def test_final_commit_requires_current_access_to_all_source_proof(narrow, when):
    from dataclasses import replace

    from output_test_data import CurrentEvaluations
    from test_current_context_access import build_observation_view, grant
    from test_digital_twin_context import _environment
    from test_full_output_acceptance import SyntheticAssessor

    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.output.final_decision import prepare_decision_with_state_review
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.loader import parse_incident_state

    value = make_test_output()
    state = parse_incident_state(value.state)
    env = _environment(state=bind_incident_state(state), selected_attribute_ids=("sample",))
    env.sources.state = value.state
    saved = env.service.retrieve(env.query)
    reference = env.sources.save_context(saved)
    view = build_observation_view(env, saved)
    value.context_update(dt_contexts=[reference])
    value.output["assessment"]["claims"][0]["digital_twin_refs"] = [
        {
            "context": reference.model_dump(mode="json"),
            "entity_ids": [entity.entity_id for entity in saved.entities],
            "relation_ids": [relation.relation_id for relation in saved.relations],
        }
    ]
    loaded = LoadedDecisionSources(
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
                claim_checks = await super().assess(claims)
                env.policy.access = narrowed
                return claim_checks

        binding = replace(full_binding(value, NarrowingAssessor()), contexts=view.context_service)
        proposal = await prepare_decision_with_state_review(
            value.output,
            state,
            value.context,
            binding=binding,
            assessment_id="narrowed-assessment",
            decision_id="narrowed-decision",
            reason="Test of access to the current source.",
        )
        assert proposal.result.outcome == ACCEPTANCE_FAILED
        assert proposal.assessment is None and proposal.decision is None
    # Reading a saved result checks the permission and bytes used for that result.
    assert env.service.check_saved_context(reference) == saved
    assert env.sources.save_context(saved) == reference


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


def stored(value: DecisionRecord, **index: object) -> dict[str, object]:
    from incident_platform.common.content_hash import hash_bytes

    raw = _wire(value)
    return {"document": raw, "storage_sha256": hash_bytes(raw), **index}


@pytest.mark.parametrize("fault", ["missing", "intent", "index"])
async def test_reservation_read_requires_the_matching_record_writer(fault):
    store, intent = service(), request()
    selected = intent.model_copy(update={"reason": "Different caller intent"}) if fault == "intent" else intent
    row = stored(selected, run_id=intent.before.run_id, incident_id=intent.before.incident_id,
                 state_version=intent.before.state_version + (fault == "index"))
    with pytest.raises(PersistenceError):
        await store._load_reserved_request(StoredRows(None if fault == "missing" else row), intent)


@pytest.mark.parametrize("failure", ["cancel", "cancel_unknown", "source", "storage", "unknown"])
@pytest.mark.parametrize("retention_fails", [False, True])
async def test_finish_uncertainty_never_overwrites_unknown_or_masks_original_failure(
    monkeypatch, failure, retention_fails
):
    store, intent = service(), request()
    errors = {
        "cancel": asyncio.CancelledError(), "cancel_unknown": asyncio.CancelledError(),
        "source": PersistenceError(DECISION_SOURCE_DRIFT, "original source failure"),
        "storage": PersistenceError("DECISION_STORAGE_MISMATCH", "original storage failure"),
        "unknown": CommitOutcomeUnknown(),
    }
    original = errors[failure]
    if failure == "cancel_unknown":
        original.add_note(COMMIT_OUTCOME_UNKNOWN)
    saved = []

    async def finish(value):
        raise original

    async def record_failure(*args):
        saved.append(args[1:])
        if retention_fails:
            raise PersistenceError("RETENTION_UNAVAILABLE", "secondary failure")

    monkeypatch.setattr(store, "_finish_transaction", finish)
    monkeypatch.setattr(store, "_failure", record_failure)
    with pytest.raises((PersistenceError, asyncio.CancelledError)) as caught:
        await store._finish(intent)
    assert caught.value is original
    assert bool(saved) == (failure in {"cancel", "source"})
    assert any("RETENTION_UNCERTAIN" in note for note in getattr(original, "__notes__", ())) == (
        retention_fails and bool(saved)
    )


@pytest.mark.parametrize("fault", ["command", "delta", "missing_delta", "missing_assessment", "source", "assessment", "decision", "actor"])
async def test_commit_rejects_changed_preparation_before_saving_state(
    monkeypatch, fault
):
    from contextlib import asynccontextmanager

    from output_test_data import CurrentEvaluations

    from incident_platform.persistence.decisions import final_decision_commands as module
    from incident_platform.persistence.decisions.final_decision_records import (
        DecisionCommandPreparation,
    )
    from incident_platform.state.loader import parse_incident_state

    value = make_test_output()
    store, intent = service(value), request(value)
    state = parse_incident_state(value.state)
    from incident_platform.output.final_decision import prepare_decision_with_state_review

    proposal = await prepare_decision_with_state_review(
        value.output, state, value.context, binding=full_binding(value),
        assessment_id=intent.command_id, decision_id=intent.command_id, reason=intent.reason,
    )
    loaded = LoadedDecisionSources(state, value.sources, CurrentEvaluations(value), None)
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
    altered = DecisionCommandPreparation.model_validate(doc)

    @asynccontextmanager
    async def transaction(engine):
        yield StoredRows(stored(altered))

    async def current(*args, **kwargs):
        return state

    async def load_reserved_test_request(*args):
        return {"created_at": "2026-10-25T07:00:00.000000Z"}

    async def absent(*args):
        return None

    async def sources(*args):
        return loaded

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "_current", current)
    monkeypatch.setattr(module, "load_decision_sources", sources)
    monkeypatch.setattr(store, "_load_reserved_request", load_reserved_test_request)
    monkeypatch.setattr(store, "_outcome", absent)
    messages = {
        "command": "another exact command", "delta": "differs from original intent",
        "missing_delta": "requires its produced delta", "missing_assessment": "original saved output check is required",
        "source": "original claim or permission changed", "assessment": "requested candidate/context",
        "decision": "differs from original acceptance", "actor": "differs from the checked output",
    }
    with pytest.raises(PersistenceError, match=messages[fault]):
        await store._finish_transaction(intent)


async def decision_case():
    from test_final_incident_state import decision_change

    from incident_platform.state.finish_incident import apply_incident_decision_change
    from incident_platform.state.loader import parse_incident_state

    value, _, proposal = await prepared()
    active = parse_incident_state(value.state)
    delta = decision_change(active, proposal.decision)
    return value, active, delta, apply_incident_decision_change(active, delta)


@pytest.mark.parametrize("fault", ["index", "orphan"])
async def test_event_waiting_to_send_requires_the_matching_saved_result(monkeypatch, fault):
    from contextlib import asynccontextmanager

    from incident_platform.persistence.decisions import final_decision_commands as module
    from incident_platform.persistence.decisions.final_decision_records import DecisionEventToSend
    from incident_platform.state.final_state import bind_incident_decision_state

    value, _, _, decision_state = await decision_case()
    store = service(value)
    event = DecisionEventToSend(
        schema_id="decision_event",
        event_id="event", command_id="command", state=bind_incident_decision_state(decision_state),
        decision_id=decision_state.final_decision.decision_id, operator_audit=None, delivery_status="waiting_for_delivery",
    )
    row = stored(event, event_id="other" if fault == "index" else event.event_id,
                 command_id=event.command_id, run_id=decision_state.run_id,
                 incident_id=decision_state.incident_id, state_version=decision_state.state_version)

    @asynccontextmanager
    async def transaction(engine):
        yield StoredRows(row)

    async def absent(*args):
        return None

    monkeypatch.setattr(module, "read_transaction", transaction)
    monkeypatch.setattr(store, "_outcome", absent)
    with pytest.raises(PersistenceError):
        await store.find_decision_to_send(event.event_id)


async def test_missing_incident_and_mismatched_decision_index_fail_closed() -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.decisions import final_decision_commands as module
    from incident_platform.state.final_state import decision_hash, decision_record_json_bytes

    with pytest.raises(PersistenceError, match="Register the incident"):
        await module._current(StoredRows(None), "run", "incident", lock=True)
    _, _, _, decision_state = await decision_case()
    raw = decision_record_json_bytes(decision_state)
    row = {"document": raw, "storage_sha256": hash_bytes(raw),
           "run_id": decision_state.run_id, "incident_id": decision_state.incident_id,
           "state_version": decision_state.state_version + 1, "state_hash": decision_hash(decision_state).value}
    with pytest.raises(PersistenceError, match="saved state index"):
        module._lifecycle(row)


@pytest.mark.parametrize("fault", ["command", "disposition", "request"])
async def test_outcome_reader_checks_original_index_and_request_binding(monkeypatch, fault):
    store, intent = service(), request()
    outcome = DecisionCommandOutcome(
        schema_id="decision_result",
        command_id="other" if fault == "command" else intent.command_id,
        request_hash=_digest(b"different request") if fault == "request" else _digest(_wire(intent)),
        disposition=DECISION_REVIEW_FAILED, state=None, failure_code="SYNTHETIC_FAILURE",
    )
    row = stored(outcome, disposition="cancelled" if fault == "disposition" else "failed")

    async def load_reserved_test_request(*args):
        return {}

    monkeypatch.setattr(store, "_load_reserved_request", load_reserved_test_request)
    with pytest.raises(PersistenceError):
        await store._outcome(StoredRows(row, stored(intent)), intent.command_id)


@pytest.mark.parametrize("fault", ["engine", "transaction", "missing_receipts", "missing_saved_read", "scope"])
async def test_source_loader_requires_selected_receipts_from_the_transaction(monkeypatch, fault):
    from types import SimpleNamespace

    from incident_platform.persistence.decisions import final_decision_sources as module
    from incident_platform.state.loader import parse_incident_state

    store, intent = service(), request()
    if fault == "missing_receipts":
        doc = intent.model_dump(mode="json")
        doc["intent"]["source_receipt_ids"] = []
        intent = DecisionCommandRequest.model_validate(doc)
    state = parse_incident_state(make_test_output().state)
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
        if fault == "missing_saved_read":
            return None
        reference = intent.intent.context.sop_evaluations[0].model_copy(
            update={"evaluation_id": "another-procedure-result"}
        )
        return SimpleNamespace(reference=reference)

    monkeypatch.setattr(module, "read_state_row", version)
    monkeypatch.setattr(module, "state_from_row", lambda row: state)
    monkeypatch.setattr(module, "state_source_reader", reader)
    monkeypatch.setattr(ledger, "load_verified_view_on", view)
    monkeypatch.setattr(module, "read_observation", known)
    with pytest.raises((PersistenceError, ValueError)):
        await module.load_decision_sources(ledger, connection, intent)


@pytest.mark.parametrize("fault", ["context", "oversize"])
def test_installed_acceptance_context_and_candidate_size_are_admission_gates(fault):
    value = make_test_output()
    if fault == "oversize":
        value.context_update(policy={**value.context.policy.model_dump(), "max_raw_output_chars": 1})
    store, intent = service(value), request(value)
    if fault == "context":
        doc = intent.model_dump(mode="json")
        doc["intent"]["context"]["handoff_decision_requested"] += " changed"
        intent = DecisionCommandRequest.model_validate(doc)
    with pytest.raises(PersistenceError):
        store._request(intent)
    assert not store._state_review.assessor.calls


@pytest.mark.parametrize("fault", ["revision_missing", "unexpected_revision", "not_installed", "material"])
async def test_operator_contract_never_implies_active_source_or_authorization(fault):
    from incident_platform.persistence.decisions.final_decision_records import OperatorIntent
    from incident_platform.state.final_state import bind_incident_decision_state

    value, active, _, decision_state = await decision_case()
    doc = {"kind": "operator", "before": bind_incident_decision_state(decision_state),
           "decision": "revise" if fault == "revision_missing" else "accept",
           "proposed_revision": value.output if fault == "unexpected_revision" else None}
    if fault in {"revision_missing", "unexpected_revision"}:
        with pytest.raises(ValidationError):
            OperatorIntent.model_validate(doc)
        return
    intent = request(value).model_copy(update={"intent": OperatorIntent.model_validate(doc)})
    if fault == "not_installed":
        with pytest.raises(PersistenceError, match="not set up"):
            service(value)._request(intent)
    else:
        loaded = LoadedDecisionSources(active, value.sources, None, None)
        with pytest.raises(TypeError, match="do not manufacture"):
            loaded.material(intent)


@pytest.mark.parametrize("fault", ["state", "failure_code"])
def test_outcome_shape_cannot_fabricate_committed_or_failure_semantics(fault):
    doc = {"schema_id": "decision_result",
           "command_id": "command", "request_hash": _digest(b"request"),
           "disposition": DECISION_COMMITTED if fault == "state" else "failed",
           "state": None, "failure_code": None}
    with pytest.raises(ValidationError):
        DecisionCommandOutcome.model_validate(doc)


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

    from incident_platform.persistence.decisions import final_decision_commands as module

    value, _, _, decision_state = await decision_case()
    store, intent = service(value), request(value)

    @asynccontextmanager
    async def transaction(engine):
        yield StoredRows(None)

    async def current(*args, **kwargs):
        return decision_state

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "_current", current)
    with pytest.raises(PersistenceError) as stale_state:
        if operation == "reserve":
            await store._reserve(intent)
        else:
            await store._prepare(intent, "2026-10-25T07:00:00.000000Z")
    assert stale_state.value.code == "DECISION_STALE_STATE"
    assert not store._state_review.assessor.calls


async def test_final_state_publication_requires_exactly_one_head_cas():
    from types import SimpleNamespace

    value, _, delta, decision_state = await decision_case()
    store, intent = service(value), request(value)
    writes = []

    class Connection:
        async def execute(self, statement):
            writes.append(statement)
            return SimpleNamespace(rowcount=0)

    with pytest.raises(PersistenceError, match="Saving the decision should update one incident state"):
        await store._publish(Connection(), intent, delta, decision_state)
    assert len(writes) == 3
    assert writes[-1].is_update
    # No command receipt is inserted after a failed CAS; enclosing real
    # transactions are responsible for rolling back these staged writes.
