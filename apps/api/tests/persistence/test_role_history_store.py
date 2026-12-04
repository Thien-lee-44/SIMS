"""Check role history writes with an in-memory store."""

import asyncio
import json
from contextlib import asynccontextmanager
from itertools import count
from types import SimpleNamespace

import pytest
from output_test_data import CurrentEvaluations, make_test_output
from pydantic import ValidationError
from test_fixed_workflow import script, workflow

from incident_platform.agents.role_ids import (
    ROLE_EVIDENCE_CHECKING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
)
from incident_platform.agents.role_settings import read_role_resources
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import CALL_CANCELLED, CALL_COMPLETED, CALL_REJECTED
from incident_platform.output.acceptance import ACCEPTANCE_FAILED
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.roles.role_calls import RoleCallRunner
from incident_platform.persistence.roles.role_execution_history import replay_role_run
from incident_platform.persistence.roles.role_execution_records import (
    ROLE_CALL_VERIFIER,
    ROLE_REPLY_CHECK,
    RoleRunEvent,
    RoleRunRecord,
    RunRoleSettings,
    digest,
)
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state


def build_role_settings(value=None, *, timeout_ms=5000, max_calls=10):
    value = value or make_test_output()
    flow, _, _, trace = workflow(value)
    value.context_update(policy={**value.context.policy.model_dump(), "max_agent_calls": max_calls})
    resources = read_role_resources(flow.executor.tools, flow.executor.state_session, trace.read_trace().limits)
    descriptor = {
        "kind": "verification_role",
        "implementation_id": ROLE_CALL_VERIFIER,
        "implementation_version": ROLE_REPLY_CHECK,
        "settings": {
            "role": resources.roles[-1].model_dump(mode="json"),
            "model": flow.executor.inference.model.model_dump(mode="json"),
            "settings": flow.executor.inference.settings.model_dump(mode="json"),
            "timeout_ms": timeout_ms,
        },
    }
    bundle = AcceptancePolicyBundle(
        schema_id="state_output_policy",
        policy=value.context.policy,
        assessor=descriptor,
        assessor_timeout_ms=max(2000, timeout_ms * 2),
        handoff_decision_requested=value.context.handoff_decision_requested,
    )
    profile = RunRoleSettings(
        schema_id=RoleRecordKind.CALL_SETTINGS,
        profile_id="sample-role-profile",
        model=flow.executor.inference.model,
        settings=flow.executor.inference.settings,
        limits=flow.executor.port.limits,
        timeout_ms=timeout_ms,
        resources=resources,
        role_execution=flow.executor.execution_policy.model_dump(
            include={"max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"}
        ),
        acceptance=bundle,
    )
    return value, profile


class Observations:
    def __init__(self):
        self.values = []

    def record(self, value):
        self.values.append(value)


async def installed(
    monkeypatch, *, replies=None, verifier_reply=None, timeout_ms=5000, max_calls=10
):
    from incident_platform.persistence.roles import role_calls as module

    value, profile = build_role_settings(timeout_ms=timeout_ms, max_calls=max_calls)
    state = parse_incident_state(value.state)
    adapter = FakeInferenceAdapter(
        replies if replies is not None else [script(value)[3], verifier_reply or script(value)[4]]
    )
    sequence = count()
    sources = SimpleNamespace(engine=object(), _resolver=object())
    producer = RoleCallRunner(
        sources,
        service_id="sample-run-store",
        profile=profile,
        adapter=adapter,
        new_call_id=lambda: "saved-call-" + str(next(sequence)),
    )
    header = RoleRunRecord(
        schema_id=RoleRecordKind.CALL_RUN,
        execution_id="sample-execution",
        service_id="sample-run-store",
        trace_id="saved-trace",
        basis=bind_incident_state(state),
        profile=profile,
        profile_hash=digest(write_model_json(profile)),
    )
    storage = SimpleNamespace(history=replay_role_run(header, ()), in_transaction=False)
    original_generate = adapter.generate

    async def checked_generate(request):
        assert not storage.in_transaction
        return await original_generate(request)

    adapter.generate = checked_generate

    async def inspect(identity):
        assert identity == header.execution_id
        return storage.history

    async def active(connection, basis):
        assert basis == bind_incident_state(state)
        return state

    async def append(parent, observation, *, require_active, source_guard=None):
        assert parent.last_hash == storage.history.last_hash
        if source_guard is not None:
            await source_guard(object())
        event = RoleRunEvent(
            schema_id=RoleRecordKind.CALL_EVENT,
            execution_id=header.execution_id,
            sequence=len(parent.events),
            previous_hash=parent.last_hash,
            observation=observation,
        )
        storage.history = replay_role_run(header, (*parent.events, event))
        return storage.history

    @asynccontextmanager
    async def transaction(engine):
        storage.in_transaction = True
        try:
            yield object()
        finally:
            storage.in_transaction = False

    async def reader(*args):
        return SimpleNamespace(_evidence=dict(value.sources.records))

    async def loaded(*args):
        return LoadedDecisionSources(state, value.sources, CurrentEvaluations(value), None)

    monkeypatch.setattr(producer._history_store, "inspect", inspect)
    monkeypatch.setattr(producer._history_store, "_active", active)
    monkeypatch.setattr(producer._history_store, "_append", append)
    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "state_source_reader", reader)
    monkeypatch.setattr(module, "load_decision_sources", loaded)
    return producer, storage, value, adapter


async def test_acceptance_calls_the_verifier_once_and_saves_both_counts(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    recorder = Observations()
    result = await producer.accept(
        "sample-execution", value.context, source_receipt_ids=("sample-source",), recorder=recorder
    )
    assert result.acceptance.outcome == ACCEPTED_RECOMMENDATION
    assert len(adapter.received) == result.final_provider_calls == 2
    assert result.acceptance.observation.context.counts.agent_call_count == 1
    assert storage.history.acceptance.prefix_provider_calls == 1
    assert result.decision.basis == storage.history.execution.basis
    for record, kind in (
        (storage.history.execution.profile, RoleRecordKind.CALL_SETTINGS),
        (storage.history.execution, RoleRecordKind.CALL_RUN),
        (storage.history.events[0], RoleRecordKind.CALL_EVENT),
    ):
        saved = json.loads(write_model_json(record))
        assert saved["schema_id"] == kind
        assert "schema_version" not in saved
    assert len(recorder.values) == 1
    assert result.assessment.observation.output == recorder.values[0].output
    assert (await producer.inspect("sample-execution")).completed == result
    with pytest.raises(PersistenceError, match="use the saved output check") as rejected:
        await producer.accept(
            "sample-execution",
            value.context,
            source_receipt_ids=("sample-source",),
            recorder=recorder,
        )
    assert rejected.value.code == "ROLE_OUTPUT_ALREADY_CHECKED"
    assert len(adapter.received) == 2


@pytest.mark.parametrize("role", ["verification", ROLE_SOP_CONTEXT_RETRIEVAL])
async def test_unsupported_role_admission_is_not_silently_counted(monkeypatch, role):
    producer, storage, _, adapter = await installed(monkeypatch)
    with pytest.raises(PersistenceError):
        await producer.invoke("sample-execution", role)
    assert not adapter.received and not storage.history.events


async def test_restart_waits_for_the_previous_verifier_call(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    reserved = storage.history.events[0]
    storage.history = replay_role_run(storage.history.execution, (reserved,))
    with pytest.raises(PersistenceError):
        await producer.invoke("sample-execution", "planning")
    with pytest.raises(PersistenceError, match="wait for the previous verifier call to finish"):
        await producer.accept(
            "sample-execution", value.context, source_receipt_ids=(), recorder=Observations()
        )
    assert len(adapter.received) == 1


@pytest.mark.parametrize(
    "change", ["gap", "hash", "foreign", "duplicate", "final_count", "context_count"]
)
async def test_run_history_rejects_changed_records_or_starting_state(monkeypatch, change):
    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    await producer.accept(
        "sample-execution",
        value.context,
        source_receipt_ids=("sample-source",),
        recorder=Observations(),
    )
    history = storage.history
    docs = [event.model_dump(mode="json") for event in history.events]
    if change == "gap":
        docs[0]["sequence"] = 1
    elif change == "hash":
        docs[0]["previous_hash"]["value"] = "0" * 64
    elif change == "foreign":
        docs[0]["execution_id"] = "foreign"
    elif change == "duplicate":
        docs.append(docs[-1])
    elif change == "final_count":
        docs[-1]["observation"]["final_provider_calls"] = 1
    else:
        docs[2]["observation"]["context"]["counts"]["agent_call_count"] = 2
    with pytest.raises((PersistenceError, ValidationError)):
        replay_role_run(
            history.execution, tuple(RoleRunEvent.model_validate(doc) for doc in docs)
        )


def test_settings_reject_extra_fields_and_a_changed_verifier():
    _, profile = build_role_settings()
    doc = profile.model_dump(mode="json")
    assert doc.keys().isdisjoint({"counting_policy", "capability", "schema_version"})
    for field in ("counting_policy", "capability", "schema_version"):
        with pytest.raises(ValidationError, match=field):
            RunRoleSettings.model_validate({**doc, field: "extra"})
    doc = profile.model_dump(mode="json")
    doc["acceptance"]["assessor"]["settings"]["timeout_ms"] = True
    with pytest.raises(ValidationError):
        RunRoleSettings.model_validate(doc)


@pytest.mark.parametrize("failure", ["provider", "timeout", "wrong-role"])
async def test_failed_verifier_does_not_prepare_a_final_result(monkeypatch, failure):
    if failure == "provider":
        reply = FakeReply(error=RuntimeError("PRIVATE provider error detail"))
    elif failure == "timeout":
        reply = FakeReply(hang=True)
    else:
        from test_fixed_workflow import response

        reply = FakeReply(completion_text=json.dumps(response(3, make_test_output())))
    producer, storage, value, adapter = await installed(
        monkeypatch, verifier_reply=reply, timeout_ms=1000
    )
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    recorder = Observations()
    result = await producer.accept(
        "sample-execution", value.context, source_receipt_ids=("sample-source",), recorder=recorder
    )
    assert result.acceptance.outcome == ACCEPTANCE_FAILED and result.assessment is result.decision is None
    assert storage.history.provider_calls == len(adapter.received) == 2
    assert len(recorder.values) == 1 and recorder.values[0].outcome == ACCEPTANCE_FAILED
    assert b"PRIVATE" not in write_model_json(result)


async def test_actual_verifier_budget_is_not_reset_or_faked_by_acceptance(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch, max_calls=1)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    result = await producer.accept(
        "sample-execution",
        value.context,
        source_receipt_ids=("sample-source",),
        recorder=Observations(),
    )
    assert result.acceptance.outcome == ACCEPTANCE_FAILED and result.final_provider_calls == 1
    assert storage.history.verifier_calls == 0 and len(adapter.received) == 1


async def test_recorder_changes_do_not_rewrite_the_accepted_output(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})

    class MutatingRecorder:
        def record(self, result):
            object.__setattr__(result.output.assessment, "summary", "injected observer claim")

    result = await producer.accept(
        "sample-execution",
        value.context,
        source_receipt_ids=("sample-source",),
        recorder=MutatingRecorder(),
    )
    assert (
        result.acceptance.observation.output.assessment.summary
        == value.output["assessment"]["summary"]
    )
    assert b"injected observer claim" not in write_model_json(storage.history.completed)
    assert len(adapter.received) == 2


async def test_source_change_during_recording_blocks_saving_preparation(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})

    class SourceChangingRecorder:
        def record(self, result):
            value.sources.sops.clear()

    with pytest.raises(PersistenceError):
        await producer.accept(
            "sample-execution",
            value.context,
            source_receipt_ids=("sample-source",),
            recorder=SourceChangingRecorder(),
        )
    assert storage.history.completed is None and len(adapter.received) == 2
    with pytest.raises(PersistenceError, match="wait for the previous verifier call to finish"):
        await producer.accept(
            "sample-execution",
            value.context,
            source_receipt_ids=("sample-source",),
            recorder=Observations(),
        )
    assert len(adapter.received) == 2


async def test_uncertain_verifier_keeps_null_accepted_output(monkeypatch):
    from test_fixed_workflow import response

    value, _ = build_role_settings()
    uncertain = json.loads(script(value)[4].completion_text)["claim_checks"]
    for item in uncertain:
        item["status"] = "uncertain"
    reply = FakeReply(completion_text=json.dumps(response(4, value, claim_checks=uncertain)))
    producer, storage, value, _ = await installed(monkeypatch, verifier_reply=reply)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    result = await producer.accept(
        "sample-execution",
        value.context,
        source_receipt_ids=("sample-source",),
        recorder=Observations(),
    )
    assert result.acceptance.outcome == HUMAN_HANDOFF
    assert result.assessment.observation.output is None
    assert result.assessment.observation.candidate == storage.history.acceptance.candidate
    assert result.decision.unverified_claim_ids


async def test_cancelled_reasoning_call_blocks_the_next_request(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch, replies=[FakeReply(hang=True)])
    task = asyncio.create_task(producer.invoke("sample-execution", "planning"))
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert storage.history.results[0].status == CALL_CANCELLED
    assert storage.history.provider_calls == 1 and storage.history.completed is None
    with pytest.raises(PersistenceError):
        await producer.invoke("sample-execution", ROLE_EVIDENCE_CHECKING)
    assert len(adapter.received) == 1


@pytest.mark.parametrize(
    "field",
    ["run", "trace", "model", "settings", "prompt", "timeout", "tools", "phase", "retrieval"],
)
async def test_request_join_cannot_hide_different_effective_role_resources(monkeypatch, field):
    producer, storage, _, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    doc = storage.history.events[0].model_dump(mode="json")
    req = doc["observation"]["request"]
    if field == "run":
        req["context"]["run_id"] = "foreign-run"
    elif field == "trace":
        req["context"]["trace_id"] = "foreign-trace"
    elif field == "model":
        req["model"]["model_id"] = "different-model"
    elif field == "settings":
        req["settings"]["settings_id"] = "different-settings"
    elif field == "prompt":
        req["prompt"]["instruction_set"] = "different-prompt"
    elif field == "timeout":
        req["timeout_ms"] += 1
    elif field == "tools":
        req["allowed_tools"] = []
    elif field == "phase":
        doc["observation"]["phase"] = "verification"
    else:
        req["context"]["role"] = ROLE_SOP_CONTEXT_RETRIEVAL
    with pytest.raises((PersistenceError, ValidationError)):
        replay_role_run(storage.history.execution, (RoleRunEvent.model_validate(doc),))


async def test_result_join_rejects_foreign_call_and_result_without_reservation(monkeypatch):
    producer, storage, _, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    header, events = storage.history.execution, storage.history.events
    doc = events[1].model_dump(mode="json")
    doc["observation"]["result"]["call_id"] = "another-call"
    with pytest.raises(PersistenceError):
        replay_role_run(header, (events[0], RoleRunEvent.model_validate(doc)))
    doc.update(sequence=0, previous_hash=digest(write_model_json(header)).model_dump(mode="json"))
    with pytest.raises(PersistenceError):
        replay_role_run(header, (RoleRunEvent.model_validate(doc),))


def test_call_settings_cannot_be_used_as_run_settings_or_an_output_check():
    from test_final_incident_state import full_binding

    from incident_platform.experiments.inputs.role_settings import parse_five_role_settings
    from incident_platform.experiments.storage.run_records import ExperimentRecordError
    from incident_platform.output.final_decision import DecisionReviewSetup

    value, profile = build_role_settings()
    with pytest.raises(ExperimentRecordError) as error:
        parse_five_role_settings(profile.model_dump(mode="json"))
    assert ("literal_error", ("schema_id",)) in {
        (issue.code, issue.loc) for issue in error.value.violations
    }
    old = full_binding(value)
    binding = DecisionReviewSetup(
        profile.acceptance,
        profile.acceptance.assessor,
        old.assessor,
        old.sources,
        evaluations=old.evaluations,
    )
    with pytest.raises(ValueError, match="in-process"):
        binding.checked()


async def test_role_history_rechecks_source_access_after_saving_the_record(monkeypatch):
    from incident_platform.persistence.roles import role_history_store as module
    from incident_platform.persistence.roles.role_history_store import RoleHistoryStore

    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    observed = await producer.accept(
        "sample-execution",
        value.context,
        source_receipt_ids=("sample-source",),
        recorder=Observations(),
    )
    history = storage.history
    parent = replay_role_run(history.execution, history.events[:-1])
    calls = []

    class Connection:
        async def execute(self, statement):
            calls.append("write")

    @asynccontextmanager
    async def transaction(engine):
        yield Connection()

    async def load(*args, **kwargs):
        return parent

    async def guard(connection):
        calls.append("guard")
        if "write" in calls:
            raise PersistenceError("SYNTHETIC_REVOKED", "synthetic current source revoked")

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(producer._history_store, "_load", load)
    with pytest.raises(PersistenceError, match="revoked"):
        await RoleHistoryStore._append(
            producer._history_store, parent, observed, require_active=True, source_guard=guard
        )
    assert calls == ["guard", "write", "guard"]


async def test_raw_role_proposal_is_saved_without_committing_state(monkeypatch):
    from test_fixed_workflow import proposal, response

    value = make_test_output()
    change = proposal(value, {"op": "increment_routing_counter", "counter": "retrieval"})
    reply = FakeReply(
        completion_text=json.dumps(response(0, value, proposals=[change.model_dump(mode="json")]))
    )
    producer, storage, _, adapter = await installed(monkeypatch, replies=[reply])
    original = storage.history.execution.basis
    result = await producer.invoke("sample-execution", ROLE_SITUATION_ASSESSMENT)
    assert result.completion_text == reply.completion_text
    assert storage.history.blocked and storage.history.execution.basis == original
    with pytest.raises(PersistenceError):
        await producer.invoke("sample-execution", "planning")
    assert len(adapter.received) == 1 and storage.history.completed is None


async def test_declared_tool_request_is_not_silently_executed_or_counted_as_role_admission(
    monkeypatch,
):
    from incident_platform.inference.model import ToolRequest

    _, profile = build_role_settings()
    declaration = next(
        tool
        for tool in profile.resources.roles[3].allowed_tools
        if tool.name == "source.material.read"
    )
    producer, storage, _, adapter = await installed(
        monkeypatch,
        replies=[
            FakeReply(
                tool_requests=(
                    ToolRequest(
                        name=declaration.name, source_kind=declaration.source_kind, arguments_json="{}"
                    ),
                )
            )
        ],
    )
    result = await producer.invoke("sample-execution", "planning")
    assert result.tool_requests or result.status == CALL_REJECTED
    assert storage.history.blocked
    with pytest.raises(PersistenceError):
        await producer.invoke("sample-execution", ROLE_EVIDENCE_CHECKING)
    assert len(adapter.received) == 1


@pytest.mark.parametrize("corruption", ["checksum", "different_json_bytes", "unexpected_format_field"])
def test_run_history_rejects_invalid_saved_documents(corruption: str) -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.roles.role_history_store import _stored

    _, profile = build_role_settings()
    raw = write_model_json(profile)
    checksum = hash_bytes(raw)
    if corruption == "checksum":
        checksum = "0" * 64
    elif corruption == "different_json_bytes":
        raw = json.dumps(profile.model_dump(mode="json"), indent=2).encode()
        checksum = hash_bytes(raw)
    else:
        document = profile.model_dump(mode="json")
        document["schema_version"] = "unexpected_format"
        raw = json.dumps(document).encode()
        checksum = hash_bytes(raw)
    with pytest.raises((PersistenceError, ValidationError)):
        _stored({"document": raw, "storage_sha256": checksum}, RunRoleSettings)


@pytest.mark.parametrize("corruption", ["absent", "service", "profile", "index", "event_index"])
async def test_run_history_checks_saved_settings_and_database_keys(
    monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.roles.role_history_store import RoleHistoryStore

    producer, storage, _, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    header = storage.history.execution
    document = header.model_dump(mode="json")
    if corruption == "service":
        document["service_id"] = "other-run-store"
    elif corruption == "profile":
        document["profile"]["profile_id"] = "different-profile"
        altered = RunRoleSettings.model_validate(document["profile"])
        document["profile_hash"] = digest(write_model_json(altered)).model_dump(mode="json")
    parsed = RoleRunRecord.model_validate(document)
    raw = write_model_json(parsed)
    header_row = {
        "execution_id": header.execution_id,
        "run_id": header.basis.run_id,
        "incident_id": header.basis.incident_id,
        "state_version": header.basis.state_version + (corruption == "index"),
        "document": raw,
        "storage_sha256": hash_bytes(raw),
    }
    rows = []
    for event in storage.history.events:
        raw = write_model_json(event)
        rows.append({
            "execution_id": event.execution_id,
            "sequence": event.sequence + (corruption == "event_index"),
            "document": raw,
            "storage_sha256": hash_bytes(raw),
        })

    class Connection:
        async def execute(self, statement):
            return self

        def mappings(self):
            return self

        def one_or_none(self):
            return None if corruption == "absent" else header_row

        def all(self):
            return rows

    with pytest.raises(PersistenceError):
        await RoleHistoryStore._load(
            producer._history_store, Connection(), header.execution_id, lock=True
        )


@pytest.mark.parametrize("fault", ["changed_parent", "missing_source_reader"])
async def test_saving_role_history_requires_matching_parent_and_current_source_check(monkeypatch, fault):
    from incident_platform.persistence.roles import role_history_store as module
    from incident_platform.persistence.roles.role_history_store import RoleHistoryStore

    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    observed = await producer.accept(
        "sample-execution", value.context,
        source_receipt_ids=("sample-source",), recorder=Observations(),
    )
    history = storage.history
    parent = replay_role_run(history.execution, history.events[:-1])

    class Connection:
        async def execute(self, statement):
            pytest.fail("rejected publication must not insert an observation")

    @asynccontextmanager
    async def transaction(engine):
        yield Connection()

    async def load(*args, **kwargs):
        return history if fault == "changed_parent" else parent

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(producer._history_store, "_load", load)
    expected = (
        "changed parent" if fault == "changed_parent" else "sources checked against current state"
    )
    with pytest.raises(PersistenceError, match=expected):
        await RoleHistoryStore._append(
            producer._history_store, parent, observed, require_active=True
        )


@pytest.mark.parametrize("step_that_changes_state", ["load", "material"])
async def test_changed_run_setup_rolls_back_the_saved_completion(
    monkeypatch: pytest.MonkeyPatch, step_that_changes_state: str
) -> None:
    from incident_platform.persistence.roles import role_calls
    from incident_platform.persistence.roles import role_history_store as role_history_store_module
    from incident_platform.persistence.roles.role_execution_records import AcceptanceObserved
    from incident_platform.persistence.roles.role_history_store import RoleHistoryStore

    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    original_profile = producer._history_store.profile
    original_append = producer._history_store._append
    original_load = role_calls.load_decision_sources
    operations = []
    staged = []

    def drift():
        producer._history_store.profile = original_profile.model_copy(
            update={"profile_id": "changed-during-publication"}
        )

    class Connection:
        async def execute(self, statement):
            operations.append("insert")
            staged.append(RoleRunEvent.model_validate_json(statement.compile().params["document"]))

    @asynccontextmanager
    async def transaction(engine):
        try:
            yield Connection()
        except BaseException:
            operations.append("rollback")
            staged.clear()
            raise
        else:
            operations.append("commit")
            storage.history = replay_role_run(
                storage.history.execution, (*storage.history.events, *staged)
            )

    async def actual_load(*args, **kwargs):
        return storage.history

    async def loaded(*args):
        result = await original_load(*args)
        if "insert" not in operations:
            return result
        if step_that_changes_state == "load":
            drift()
            return result

        class MaterialCallback:
            def material(self, request):
                result_bytes = result.material(request)
                drift()
                return result_bytes

        return MaterialCallback()

    async def append(parent, observation, *, require_active, source_guard=None):
        if isinstance(observation, AcceptanceObserved):
            return await RoleHistoryStore._append(
                producer._history_store, parent, observation,
                require_active=require_active, source_guard=source_guard,
            )
        return await original_append(
            parent, observation, require_active=require_active, source_guard=source_guard
        )

    monkeypatch.setattr(role_history_store_module, "write_transaction", transaction)
    monkeypatch.setattr(producer._history_store, "_load", actual_load)
    monkeypatch.setattr(producer._history_store, "_append", append)
    monkeypatch.setattr(role_calls, "load_decision_sources", loaded)
    with pytest.raises(PersistenceError, match="the configured roles or model adapter changed"):
        await producer.accept(
            "sample-execution", value.context,
            source_receipt_ids=("sample-source",), recorder=Observations(),
        )
    assert operations == ["insert", "rollback"]
    assert not staged
    assert storage.history.completed is None
    assert storage.history.acceptance is not None
    assert storage.history.provider_calls == len(storage.history.results) == len(adapter.received) == 2
    assert all(result.status == CALL_COMPLETED for result in storage.history.results)
    # Even restoring the installation does not release the unresolved acceptance
    # reservation or permit another semantic call.
    producer._history_store.profile = original_profile
    with pytest.raises(PersistenceError, match="wait for the previous verifier call to finish"):
        await producer.accept(
            "sample-execution", value.context,
            source_receipt_ids=("sample-source",), recorder=Observations(),
        )
    assert len(adapter.received) == 2


@pytest.mark.parametrize("fault, message", [
    ("after_complete", "cannot be extended"), ("duplicate_call", "duplicate call identity"),
    ("verifier_without_entry", "only one verifier"), ("reasoning_after_entry", "once the output check starts"),
    ("second_planning", "durable admission"), ("unfinished_entry", "unresolved execution"),
    ("prefix", "entry count/hash"), ("candidate", "candidate/basis"),
    ("policy", "do not match the saved rules"), ("completion_without_entry", "unresolved call"),
    ("completion_context", "original entry observation"), ("no_verifier", "actual verifier tail"),
])
async def test_replay_checks_semantic_progression_not_only_hash_chain(monkeypatch, fault, message):
    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    await producer.accept("sample-execution", value.context,
                          source_receipt_ids=("sample-source",), recorder=Observations())
    history = storage.history
    docs = [event.observation.model_dump(mode="json") for event in history.events]
    if fault == "after_complete":
        docs.append(docs[0])
    elif fault == "duplicate_call":
        docs = docs[:2] + [docs[0]]
    elif fault == "verifier_without_entry":
        docs = docs[:2] + [docs[3]]
    elif fault in {"reasoning_after_entry", "second_planning"}:
        repeated = json.loads(json.dumps(docs[0]))
        repeated["request"]["call_id"] = "another-planning-call"
        docs = docs[:3 if fault == "reasoning_after_entry" else 2] + [repeated]
    elif fault == "unfinished_entry":
        docs = [docs[0], docs[2]]
    elif fault == "prefix":
        docs[2]["prefix_provider_calls"] += 1
        docs = docs[:3]
    elif fault == "candidate":
        docs[2]["candidate"]["assessment"]["summary"] = "different candidate"
        docs = docs[:3]
    elif fault == "policy":
        docs[2]["context"]["policy"]["max_agent_calls"] += 1
        docs = docs[:3]
    elif fault == "completion_without_entry":
        docs = docs[:2] + [docs[-1]]
    elif fault == "completion_context":
        docs[-1]["assessment"] = docs[-1]["decision"] = None
        docs[-1]["acceptance"]["outcome"] = "failed"
        docs[-1]["acceptance"]["observation"]["context"]["counts"]["agent_call_count"] += 1
    else:
        docs[-1]["final_provider_calls"] = 1
        docs = docs[:3] + [docs[-1]]
    events = []
    previous = digest(write_model_json(history.execution))
    for index, observation in enumerate(docs):
        event = RoleRunEvent.model_validate({
            "schema_id": RoleRecordKind.CALL_EVENT,
            "execution_id": history.execution.execution_id, "sequence": index,
            "previous_hash": previous, "observation": observation,
        })
        events.append(event)
        previous = digest(write_model_json(event))
    with pytest.raises(PersistenceError, match=message):
        replay_role_run(history.execution, tuple(events))


@pytest.mark.parametrize("fault", ["role", "timeout", "profile_hash"])
def test_saved_run_settings_reject_wrong_roles_and_unlinked_values(fault):
    value, profile = build_role_settings()
    doc = profile.model_dump(mode="json")
    if fault == "role":
        doc["resources"]["roles"][0]["instructions"] += " changed"
    elif fault == "timeout":
        doc["timeout_ms"] = doc["limits"]["max_timeout_ms"] + 1
    else:
        with pytest.raises(ValidationError, match="profile hash"):
            RoleRunRecord(
                schema_id=RoleRecordKind.CALL_RUN, execution_id="execution",
                service_id="role_service", trace_id="trace", basis=bind_incident_state(value.state),
                profile=profile, profile_hash=digest(b"different profile"),
            )
        return
    with pytest.raises(ValidationError):
        RunRoleSettings.model_validate(doc)


@pytest.mark.parametrize("fault", ["missing", "unfinished", "decision_hash"])
async def test_final_preparation_requires_its_original_acceptance(monkeypatch, fault):
    from incident_platform.persistence.roles.role_execution_records import AcceptanceObserved

    producer, _, value, _ = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    observation = await producer.accept("sample-execution", value.context,
                                        source_receipt_ids=("sample-source",), recorder=Observations())
    doc = observation.model_dump(mode="json")
    if fault == "missing":
        doc["decision"] = None
    elif fault == "unfinished":
        doc["acceptance"]["outcome"] = "failed"
        doc["decision"] = None
    else:
        doc["decision"]["assessment"]["artifact_hash"]["value"] = "a" * 64
    with pytest.raises(ValidationError):
        AcceptanceObserved.model_validate(doc)


@pytest.mark.parametrize("text", ["{malformed", '{"schema_id":"role_response","schema_version":"unexpected_format"}'])
async def test_malformed_original_role_result_is_saved_and_blocks_admission(monkeypatch, text):
    producer, storage, _, adapter = await installed(monkeypatch, replies=[FakeReply(completion_text=text)])
    await producer.invoke("sample-execution", "planning")
    assert storage.history.blocked
    assert storage.history.results[0].completion_text == text
    with pytest.raises(PersistenceError, match="cannot be redispatched"):
        await producer.invoke("sample-execution", "planning")
    assert len(adapter.received) == 1
