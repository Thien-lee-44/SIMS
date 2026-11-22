"""Live scripted producer + journal unit doubles; not PostgreSQL acceptance evidence."""

import asyncio
import json
from contextlib import asynccontextmanager
from itertools import count
from types import SimpleNamespace

import pytest
from full_output_fixtures import CurrentEvaluations, fixture
from pydantic import ValidationError
from test_fixed_workflow import script, workflow

from incident_platform.experiments.role_configuration import freeze_role_resources
from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.role_execution_history import replay_owned_execution
from incident_platform.persistence.role_execution_records import (
    OwnedRoleEvent,
    OwnedRoleExecution,
    OwnedRoleProfile,
    digest,
    exact_bytes,
)
from incident_platform.persistence.role_live_execution import OwnedRoleProducer
from incident_platform.persistence.terminal_sources import LoadedTerminalSources
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state


def owned_profile(value=None, *, timeout_ms=5000, max_calls=10):
    value = value or fixture()
    flow, _, _, trace = workflow(value)
    value.context_update(policy={**value.context.policy.model_dump(), "max_agent_calls": max_calls})
    resources = freeze_role_resources(flow.tools, flow.state_session, trace.snapshot().limits)
    descriptor = {
        "kind": "verification_role",
        "implementation_id": "owned-live-role-verifier",
        "implementation_version": "owned-live-role-verifier-r1",
        "settings": {
            "role": resources.roles[-1].model_dump(mode="json"),
            "model": flow.inference.model.model_dump(mode="json"),
            "settings": flow.inference.settings.model_dump(mode="json"),
            "timeout_ms": timeout_ms,
        },
    }
    bundle = AcceptancePolicyBundle(
        schema_id="acceptance_policy_bundle",
        schema_version="1.0.0",
        validator_version="full-output-validator-r1",
        output_schema_version="2.0.0",
        policy=value.context.policy,
        assessor=descriptor,
        assessor_timeout_ms=max(2000, timeout_ms * 2),
        handoff_decision_requested=value.context.handoff_decision_requested,
    )
    profile = OwnedRoleProfile(
        schema_id="owned_role_profile",
        schema_version="1.0.0",
        profile_id="synthetic-live-role",
        counting_policy="role-episode-accounting-r1",
        capability="unchanged-state-no-tool-live-acceptance",
        model=flow.inference.model,
        settings=flow.inference.settings,
        limits=flow.port.limits,
        timeout_ms=timeout_ms,
        resources=resources,
        role_execution=flow.execution_policy.model_dump(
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
    from incident_platform.persistence import role_live_execution as module

    value, profile = owned_profile(timeout_ms=timeout_ms, max_calls=max_calls)
    state = parse_incident_state(value.state)
    adapter = FakeInferenceAdapter(
        replies if replies is not None else [script(value)[3], verifier_reply or script(value)[4]]
    )
    sequence = count()
    sources = SimpleNamespace(engine=object(), _resolver=object())
    producer = OwnedRoleProducer(
        sources,
        owner_id="synthetic-owner",
        profile=profile,
        adapter=adapter,
        new_call_id=lambda: "owned-call-" + str(next(sequence)),
    )
    header = OwnedRoleExecution(
        schema_id="owned_role_execution",
        schema_version="1.0.0",
        execution_id="owned-execution",
        owner_id="synthetic-owner",
        trace_id="owned-trace",
        basis=bind_incident_state(state),
        profile=profile,
        profile_hash=digest(exact_bytes(profile)),
    )
    storage = SimpleNamespace(history=replay_owned_execution(header, ()), in_transaction=False)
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
        event = OwnedRoleEvent(
            schema_id="owned_role_event",
            schema_version="1.0.0",
            execution_id=header.execution_id,
            sequence=len(parent.events),
            previous_hash=parent.last_hash,
            observation=observation,
        )
        storage.history = replay_owned_execution(header, (*parent.events, event))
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
        return LoadedTerminalSources(state, value.sources, CurrentEvaluations(value), None)

    monkeypatch.setattr(producer._journal, "inspect", inspect)
    monkeypatch.setattr(producer._journal, "_active", active)
    monkeypatch.setattr(producer._journal, "_append", append)
    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "state_source_reader", reader)
    monkeypatch.setattr(module, "load_terminal_sources", loaded)
    return producer, storage, value, adapter


async def test_live_acceptance_runs_one_verifier_and_retains_entry_vs_final_counts(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    recorder = Observations()
    result = await producer.accept(
        "owned-execution", value.context, source_receipt_ids=("owned-source",), recorder=recorder
    )
    assert result.acceptance.outcome == "accepted_recommendation"
    assert len(adapter.received) == result.final_provider_calls == 2
    assert result.acceptance.observation.context.counts.agent_call_count == 1
    assert storage.history.acceptance.prefix_provider_calls == 1
    assert result.decision.basis == storage.history.execution.basis
    assert len(recorder.values) == 1
    assert result.assessment.observation.output == recorder.values[0].output
    assert (await producer.inspect("owned-execution")).completed == result
    with pytest.raises(PersistenceError, match="never reassess"):
        await producer.accept(
            "owned-execution",
            value.context,
            source_receipt_ids=("owned-source",),
            recorder=recorder,
        )
    assert len(adapter.received) == 2


@pytest.mark.parametrize("role", ["verification", "sop_context_retrieval"])
async def test_unsupported_role_admission_is_not_silently_counted(monkeypatch, role):
    producer, storage, _, adapter = await installed(monkeypatch)
    with pytest.raises(PersistenceError):
        await producer.invoke("owned-execution", role)
    assert not adapter.received and not storage.history.events


async def test_incomplete_reservation_blocks_restart_redispatch(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    reserved = storage.history.events[0]
    storage.history = replay_owned_execution(storage.history.execution, (reserved,))
    with pytest.raises(PersistenceError):
        await producer.invoke("owned-execution", "planning")
    with pytest.raises(PersistenceError, match="unresolved"):
        await producer.accept(
            "owned-execution", value.context, source_receipt_ids=(), recorder=Observations()
        )
    assert len(adapter.received) == 1


@pytest.mark.parametrize(
    "change", ["gap", "hash", "foreign", "duplicate", "final_count", "context_count"]
)
async def test_owned_progress_rejects_forged_or_rebased_history(monkeypatch, change):
    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    await producer.accept(
        "owned-execution",
        value.context,
        source_receipt_ids=("owned-source",),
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
        replay_owned_execution(
            history.execution, tuple(OwnedRoleEvent.model_validate(doc) for doc in docs)
        )


def test_profile_exact_values_reject_legacy_or_typed_descriptor_drift():
    _, profile = owned_profile()
    doc = profile.model_dump(mode="json")
    doc["counting_policy"] = "legacy"
    with pytest.raises(ValidationError):
        OwnedRoleProfile.model_validate(doc)
    doc = profile.model_dump(mode="json")
    doc["acceptance"]["assessor"]["settings"]["timeout_ms"] = True
    with pytest.raises(ValidationError):
        OwnedRoleProfile.model_validate(doc)


@pytest.mark.parametrize("failure", ["provider", "timeout", "wrong-role"])
async def test_failed_live_verifier_never_becomes_terminal_preparation(monkeypatch, failure):
    if failure == "provider":
        reply = FakeReply(error=RuntimeError("PRIVATE provider diagnostic"))
    elif failure == "timeout":
        reply = FakeReply(hang=True)
    else:
        from test_fixed_workflow import response

        reply = FakeReply(completion_text=json.dumps(response(3, fixture())))
    producer, storage, value, adapter = await installed(
        monkeypatch, verifier_reply=reply, timeout_ms=1000
    )
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    recorder = Observations()
    result = await producer.accept(
        "owned-execution", value.context, source_receipt_ids=("owned-source",), recorder=recorder
    )
    assert result.acceptance.outcome == "failed" and result.assessment is result.decision is None
    assert storage.history.provider_calls == len(adapter.received) == 2
    assert len(recorder.values) == 1 and recorder.values[0].outcome == "failed"
    assert b"PRIVATE" not in exact_bytes(result)


async def test_actual_verifier_budget_is_not_reset_or_faked_by_acceptance(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch, max_calls=1)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    result = await producer.accept(
        "owned-execution",
        value.context,
        source_receipt_ids=("owned-source",),
        recorder=Observations(),
    )
    assert result.acceptance.outcome == "failed" and result.final_provider_calls == 1
    assert storage.history.verifier_calls == 0 and len(adapter.received) == 1


async def test_recorder_mutation_cannot_rewrite_owned_accepted_content(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})

    class MutatingRecorder:
        def record(self, result):
            object.__setattr__(result.output.assessment, "summary", "injected observer claim")

    result = await producer.accept(
        "owned-execution",
        value.context,
        source_receipt_ids=("owned-source",),
        recorder=MutatingRecorder(),
    )
    assert (
        result.acceptance.observation.output.assessment.summary
        == value.output["assessment"]["summary"]
    )
    assert b"injected observer claim" not in exact_bytes(storage.history.completed)
    assert len(adapter.received) == 2


async def test_source_drift_in_runtime_recorder_cannot_publish_owned_preparation(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})

    class SourceChangingRecorder:
        def record(self, result):
            value.sources.sops.clear()

    with pytest.raises(PersistenceError):
        await producer.accept(
            "owned-execution",
            value.context,
            source_receipt_ids=("owned-source",),
            recorder=SourceChangingRecorder(),
        )
    assert storage.history.completed is None and len(adapter.received) == 2
    with pytest.raises(PersistenceError, match="unresolved"):
        await producer.accept(
            "owned-execution",
            value.context,
            source_receipt_ids=("owned-source",),
            recorder=Observations(),
        )
    assert len(adapter.received) == 2


async def test_uncertain_verifier_preserves_null_accepted_output(monkeypatch):
    from test_fixed_workflow import response

    value, _ = owned_profile()
    uncertain = json.loads(script(value)[4].completion_text)["judgments"]
    for item in uncertain:
        item["status"] = "uncertain"
    reply = FakeReply(completion_text=json.dumps(response(4, value, judgments=uncertain)))
    producer, storage, value, _ = await installed(monkeypatch, verifier_reply=reply)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    result = await producer.accept(
        "owned-execution",
        value.context,
        source_receipt_ids=("owned-source",),
        recorder=Observations(),
    )
    assert result.acceptance.outcome == "human_handoff"
    assert result.assessment.observation.output is None
    assert result.assessment.observation.candidate == storage.history.acceptance.candidate
    assert result.decision.unverified_claim_ids


async def test_cancelled_live_reasoning_observation_blocks_future_admission(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch, replies=[FakeReply(hang=True)])
    task = asyncio.create_task(producer.invoke("owned-execution", "planning"))
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert storage.history.results[0].status == "cancelled"
    assert storage.history.provider_calls == 1 and storage.history.completed is None
    with pytest.raises(PersistenceError):
        await producer.invoke("owned-execution", "evidence_checking")
    assert len(adapter.received) == 1


@pytest.mark.parametrize(
    "field",
    ["run", "trace", "model", "settings", "prompt", "timeout", "tools", "phase", "retrieval"],
)
async def test_request_join_cannot_hide_different_effective_role_resources(monkeypatch, field):
    producer, storage, _, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    doc = storage.history.events[0].model_dump(mode="json")
    req = doc["observation"]["request"]
    if field == "run":
        req["context"]["run_id"] = "foreign-run"
    elif field == "trace":
        req["context"]["trace_id"] = "foreign-trace"
    elif field == "model":
        req["model"]["model_id"] = "different-model"
    elif field == "settings":
        req["settings"]["settings_version"] = "different-settings"
    elif field == "prompt":
        req["prompt"]["prompt_version"] = "different-prompt"
    elif field == "timeout":
        req["timeout_ms"] += 1
    elif field == "tools":
        req["allowed_tools"] = []
    elif field == "phase":
        doc["observation"]["phase"] = "verification"
    else:
        req["context"]["role"] = "sop_context_retrieval"
    with pytest.raises((PersistenceError, ValidationError)):
        replay_owned_execution(storage.history.execution, (OwnedRoleEvent.model_validate(doc),))


async def test_result_join_rejects_foreign_call_and_result_without_reservation(monkeypatch):
    producer, storage, _, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    header, events = storage.history.execution, storage.history.events
    doc = events[1].model_dump(mode="json")
    doc["observation"]["result"]["call_id"] = "another-call"
    with pytest.raises(PersistenceError):
        replay_owned_execution(header, (events[0], OwnedRoleEvent.model_validate(doc)))
    doc.update(sequence=0, previous_hash=digest(exact_bytes(header)).model_dump(mode="json"))
    with pytest.raises(PersistenceError):
        replay_owned_execution(header, (OwnedRoleEvent.model_validate(doc),))


def test_profile_is_not_a_legacy_config_or_an_in_process_terminal_binding():
    from test_terminal_state import full_binding

    from incident_platform.contracts.envelope import EnvelopeError
    from incident_platform.experiments.fixed_role_config import parse_experiment_config_v4
    from incident_platform.output.terminal import TerminalOutput2Binding

    value, profile = owned_profile()
    with pytest.raises(EnvelopeError):
        parse_experiment_config_v4(profile.model_dump(mode="json"))
    old = full_binding(value)
    binding = TerminalOutput2Binding(
        profile.acceptance,
        profile.acceptance.assessor,
        old.assessor,
        old.sources,
        evaluations=old.evaluations,
    )
    with pytest.raises(ValueError, match="in-process"):
        binding.checked()


def test_new_migration_exact_tables_and_immutable_ownership_history():
    import importlib.util
    from pathlib import Path

    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateTable

    from incident_platform.persistence.schema import owned_role_events, owned_role_executions

    path = Path(__file__).resolve().parents[1] / "alembic/versions/0005_owned_role_execution.py"
    spec = importlib.util.spec_from_file_location("owned_role_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.down_revision == "0004_owned_terminal_commands"
    for table in (owned_role_executions, owned_role_events):
        assert (
            str(CreateTable(table).compile(dialect=postgresql.dialect())).strip()
            in module.STATEMENTS
        )
        assert any(
            f"ON {table.name} FOR EACH STATEMENT" in statement for statement in module.STATEMENTS
        )
    assert not any("ALTER TABLE" in statement for statement in module.STATEMENTS)


async def test_journal_rechecks_source_owner_after_awaited_publication_write(monkeypatch):
    from incident_platform.persistence import role_execution_journal as module
    from incident_platform.persistence.role_execution_journal import RoleExecutionJournal

    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    observed = await producer.accept(
        "owned-execution",
        value.context,
        source_receipt_ids=("owned-source",),
        recorder=Observations(),
    )
    history = storage.history
    parent = replay_owned_execution(history.execution, history.events[:-1])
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
    monkeypatch.setattr(producer._journal, "_load", load)
    with pytest.raises(PersistenceError, match="revoked"):
        await RoleExecutionJournal._append(
            producer._journal, parent, observed, require_active=True, source_guard=guard
        )
    assert calls == ["guard", "write", "guard"]


async def test_owned_raw_role_proposals_are_retained_but_never_generically_committed(monkeypatch):
    from test_fixed_workflow import proposal, response

    value = fixture()
    change = proposal(value, {"op": "increment_routing_counter", "counter": "retrieval"})
    reply = FakeReply(
        completion_text=json.dumps(response(0, value, proposals=[change.model_dump(mode="json")]))
    )
    producer, storage, _, adapter = await installed(monkeypatch, replies=[reply])
    original = storage.history.execution.basis
    result = await producer.invoke("owned-execution", "situation_assessment")
    assert result.completion_text == reply.completion_text
    assert storage.history.blocked and storage.history.execution.basis == original
    with pytest.raises(PersistenceError):
        await producer.invoke("owned-execution", "planning")
    assert len(adapter.received) == 1 and storage.history.completed is None


async def test_declared_tool_request_is_not_silently_executed_or_counted_as_role_admission(
    monkeypatch,
):
    from incident_platform.inference.model import ToolRequest

    _, profile = owned_profile()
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
                        name=declaration.name, version=declaration.version, arguments_json="{}"
                    ),
                )
            )
        ],
    )
    result = await producer.invoke("owned-execution", "planning")
    assert result.tool_requests or result.status == "rejected"
    assert storage.history.blocked
    with pytest.raises(PersistenceError):
        await producer.invoke("owned-execution", "evidence_checking")
    assert len(adapter.received) == 1


@pytest.mark.parametrize("corruption", ["checksum", "noncanonical", "version"])
def test_owned_journal_stored_documents_fail_closed(corruption):
    from incident_platform.persistence.records import storage_digest
    from incident_platform.persistence.role_execution_journal import _stored

    _, profile = owned_profile()
    raw = exact_bytes(profile)
    checksum = storage_digest(raw)
    if corruption == "checksum":
        checksum = "0" * 64
    elif corruption == "noncanonical":
        raw = json.dumps(profile.model_dump(mode="json"), indent=2).encode()
        checksum = storage_digest(raw)
    else:
        document = profile.model_dump(mode="json")
        document["schema_version"] = "9.0.0"
        raw = json.dumps(document).encode()
        checksum = storage_digest(raw)
    with pytest.raises((PersistenceError, ValidationError)):
        _stored({"document": raw, "storage_sha256": checksum}, OwnedRoleProfile)


@pytest.mark.parametrize("corruption", ["absent", "owner", "profile", "index", "event_index"])
async def test_owned_journal_reads_actual_owner_profile_and_indexes(monkeypatch, corruption):
    from incident_platform.persistence.records import storage_digest
    from incident_platform.persistence.role_execution_journal import RoleExecutionJournal

    producer, storage, _, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    header = storage.history.execution
    document = header.model_dump(mode="json")
    if corruption == "owner":
        document["owner_id"] = "different-owner"
    elif corruption == "profile":
        document["profile"]["profile_id"] = "different-profile"
        altered = OwnedRoleProfile.model_validate(document["profile"])
        document["profile_hash"] = digest(exact_bytes(altered)).model_dump(mode="json")
    parsed = OwnedRoleExecution.model_validate(document)
    raw = exact_bytes(parsed)
    header_row = {
        "execution_id": header.execution_id,
        "run_id": header.basis.run_id,
        "incident_id": header.basis.incident_id,
        "state_version": header.basis.state_version + (corruption == "index"),
        "document": raw,
        "storage_sha256": storage_digest(raw),
    }
    rows = []
    for event in storage.history.events:
        raw = exact_bytes(event)
        rows.append({
            "execution_id": event.execution_id,
            "sequence": event.sequence + (corruption == "event_index"),
            "document": raw,
            "storage_sha256": storage_digest(raw),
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
        await RoleExecutionJournal._load(
            producer._journal, Connection(), header.execution_id, lock=True
        )


@pytest.mark.parametrize("fault", ["changed_parent", "missing_source_owner"])
async def test_journal_rejects_publication_without_exact_parent_and_current_owner(monkeypatch, fault):
    from incident_platform.persistence import role_execution_journal as module
    from incident_platform.persistence.role_execution_journal import RoleExecutionJournal

    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    observed = await producer.accept(
        "owned-execution", value.context,
        source_receipt_ids=("owned-source",), recorder=Observations(),
    )
    history = storage.history
    parent = replay_owned_execution(history.execution, history.events[:-1])

    class Connection:
        async def execute(self, statement):
            pytest.fail("rejected publication must not insert an observation")

    @asynccontextmanager
    async def transaction(engine):
        yield Connection()

    async def load(*args, **kwargs):
        return history if fault == "changed_parent" else parent

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(producer._journal, "_load", load)
    expected = "changed parent" if fault == "changed_parent" else "independent current sources"
    with pytest.raises(PersistenceError, match=expected):
        await RoleExecutionJournal._append(
            producer._journal, parent, observed, require_active=True
        )


@pytest.mark.parametrize("drift_boundary", ["load", "material"])
async def test_final_publication_installation_drift_rolls_back_owned_completion(
    monkeypatch, drift_boundary
):
    from incident_platform.persistence import role_execution_journal as journal_module
    from incident_platform.persistence import role_live_execution as live_module
    from incident_platform.persistence.role_execution_journal import RoleExecutionJournal
    from incident_platform.persistence.role_execution_records import AcceptanceObserved

    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    original_profile = producer._journal.profile
    original_append = producer._journal._append
    original_load = live_module.load_terminal_sources
    operations = []
    staged = []

    def drift():
        producer._journal.profile = original_profile.model_copy(
            update={"profile_id": "changed-during-publication"}
        )

    class Connection:
        async def execute(self, statement):
            operations.append("insert")
            staged.append(OwnedRoleEvent.model_validate_json(statement.compile().params["document"]))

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
            storage.history = replay_owned_execution(
                storage.history.execution, (*storage.history.events, *staged)
            )

    async def actual_load(*args, **kwargs):
        return storage.history

    async def loaded(*args):
        result = await original_load(*args)
        if "insert" not in operations:
            return result
        if drift_boundary == "load":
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
            return await RoleExecutionJournal._append(
                producer._journal, parent, observation,
                require_active=require_active, source_guard=source_guard,
            )
        return await original_append(
            parent, observation, require_active=require_active, source_guard=source_guard
        )

    monkeypatch.setattr(journal_module, "write_transaction", transaction)
    monkeypatch.setattr(producer._journal, "_load", actual_load)
    monkeypatch.setattr(producer._journal, "_append", append)
    monkeypatch.setattr(live_module, "load_terminal_sources", loaded)
    with pytest.raises(PersistenceError, match="installed profile/provider changed"):
        await producer.accept(
            "owned-execution", value.context,
            source_receipt_ids=("owned-source",), recorder=Observations(),
        )
    assert operations == ["insert", "rollback"]
    assert not staged
    assert storage.history.completed is None
    assert storage.history.acceptance is not None
    assert storage.history.provider_calls == len(storage.history.results) == len(adapter.received) == 2
    assert all(result.status == "completed" for result in storage.history.results)
    # Even restoring the installation does not release the unresolved acceptance
    # reservation or permit another semantic call.
    producer._journal.profile = original_profile
    with pytest.raises(PersistenceError, match="cannot redispatch"):
        await producer.accept(
            "owned-execution", value.context,
            source_receipt_ids=("owned-source",), recorder=Observations(),
        )
    assert len(adapter.received) == 2


@pytest.mark.parametrize("fault, message", [
    ("after_complete", "cannot be extended"), ("duplicate_call", "duplicate call identity"),
    ("verifier_without_entry", "only one verifier"), ("reasoning_after_entry", "frozen acceptance prefix"),
    ("second_planning", "durable admission"), ("entry_pending", "unresolved execution"),
    ("prefix", "entry count/hash"), ("candidate", "candidate/basis"),
    ("policy", "frozen policy"), ("completion_without_entry", "unresolved call"),
    ("completion_context", "original entry observation"), ("no_verifier", "actual verifier tail"),
])
async def test_replay_checks_semantic_progression_not_only_hash_chain(monkeypatch, fault, message):
    producer, storage, value, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    await producer.accept("owned-execution", value.context,
                          source_receipt_ids=("owned-source",), recorder=Observations())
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
    elif fault == "entry_pending":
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
    previous = digest(exact_bytes(history.execution))
    for index, observation in enumerate(docs):
        event = OwnedRoleEvent.model_validate({
            "schema_id": "owned_role_event", "schema_version": "1.0.0",
            "execution_id": history.execution.execution_id, "sequence": index,
            "previous_hash": previous, "observation": observation,
        })
        events.append(event)
        previous = digest(exact_bytes(event))
    with pytest.raises(PersistenceError, match=message):
        replay_owned_execution(history.execution, tuple(events))


@pytest.mark.parametrize("fault", ["role", "timeout", "profile_hash"])
def test_frozen_profile_rejects_uninstalled_roles_and_unbound_values(fault):
    value, profile = owned_profile()
    doc = profile.model_dump(mode="json")
    if fault == "role":
        doc["resources"]["roles"][0]["instructions"] += " changed"
    elif fault == "timeout":
        doc["timeout_ms"] = doc["limits"]["max_timeout_ms"] + 1
    else:
        with pytest.raises(ValidationError, match="profile hash"):
            OwnedRoleExecution(
                schema_id="owned_role_execution", schema_version="1.0.0", execution_id="execution",
                owner_id="owner", trace_id="trace", basis=bind_incident_state(value.state),
                profile=profile, profile_hash=digest(b"different profile"),
            )
        return
    with pytest.raises(ValidationError):
        OwnedRoleProfile.model_validate(doc)


@pytest.mark.parametrize("fault", ["missing", "nonterminal", "decision_hash"])
async def test_terminal_preparation_cannot_be_detached_from_original_live_acceptance(monkeypatch, fault):
    from incident_platform.persistence.role_execution_records import AcceptanceObserved

    producer, _, value, _ = await installed(monkeypatch)
    await producer.invoke("owned-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    observation = await producer.accept("owned-execution", value.context,
                                        source_receipt_ids=("owned-source",), recorder=Observations())
    doc = observation.model_dump(mode="json")
    if fault == "missing":
        doc["decision"] = None
    elif fault == "nonterminal":
        doc["acceptance"]["outcome"] = "failed"
        doc["decision"] = None
    else:
        doc["decision"]["assessment"]["artifact_hash"]["value"] = "a" * 64
    with pytest.raises(ValidationError):
        AcceptanceObserved.model_validate(doc)


@pytest.mark.parametrize("text", ["{malformed", '{"schema_id":"role_response","schema_version":"99.0.0"}'])
async def test_malformed_original_role_result_is_retained_and_blocks_admission(monkeypatch, text):
    producer, storage, _, adapter = await installed(monkeypatch, replies=[FakeReply(completion_text=text)])
    await producer.invoke("owned-execution", "planning")
    assert storage.history.blocked
    assert storage.history.results[0].completion_text == text
    with pytest.raises(PersistenceError, match="cannot be redispatched"):
        await producer.invoke("owned-execution", "planning")
    assert len(adapter.received) == 1
