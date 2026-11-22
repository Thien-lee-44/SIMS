"""Real scripted port/tool/acceptance paths; transaction doubles are not PG evidence."""

import json

import pytest
from test_owned_role_tools import sourceful_tools, tool_profile

from incident_platform.agents.common_roles import common_roles
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.experiments.role_configuration import freeze_role
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.model import ToolRequest
from incident_platform.persistence import five_role_producer, role_tool_store, terminal_sources
from incident_platform.persistence.five_role_producer import OwnedFiveRoleProducer
from incident_platform.persistence.five_role_records import FiveRoleProfile
from incident_platform.persistence.role_execution_records import exact_bytes


def full_profile():
    value, prior = tool_profile()
    doc = prior.model_dump(mode="json")
    doc.update(schema_version="3.0.0", capability="fixed-five-role-output3-terminal-r1",
               response_contract="common-output3-role-response-r1",
               roles=[freeze_role(role).model_dump(mode="json") for role in common_roles()])
    doc["limits"]["max_input_chars"] = 100000
    doc["bounds"]["max_agent_calls"] = 12
    assessor = {"kind": "verification_role", "implementation_id": "owned-common-role-verifier",
        "implementation_version": "owned-common-role-verifier-r1", "settings": {
            "role": doc["roles"][-1], "model": doc["model"], "settings": doc["settings"],
            "timeout_ms": doc["timeout_ms"], "limits": doc["limits"]}}
    doc["acceptance"] = {"schema_id": "acceptance_policy_bundle", "schema_version": "2.0.0",
        "validator_version": "common-output-validator-r2", "output_schema_version": "3.0.0",
        "policy": doc["bounds"], "assessor": assessor, "assessor_timeout_ms": 60000,
        "handoff_decision_requested": "Review synthetic uncertainty."}
    return value, FiveRoleProfile.model_validate(doc)


def reply(request, *, request_tool=True):
    item = json.loads(request.messages[1].content)
    scope = item["payload_scope"]
    role = request.context.role
    payload = None
    judgments = []
    tools = ()
    if role == "sop_context_retrieval" and request_tool and not scope["context"]["sop_evaluations"]:
        tools = (ToolRequest(name="source.sop.evaluate", version="1.0.0",
                            arguments_json='{"resource_id":"synthetic-sop"}'),)
    if role == "planning":
        payload = {"schema_id": "incident_semantic_payload", "schema_version": "1.0.0",
            "assessment": {"summary": "Synthetic observations require operator review.", "claims": [{
                "claim_id": "synthetic-claim", "statement": "Synthetic incident needs review.",
                "evidence_ids": [ref["evidence_id"] for ref in scope["context"]["evidence_sources"]],
                "sop_refs": [], "digital_twin_refs": []}]},
            "recommended_decision": "human_handoff", "proposed_actions": [],
            "unresolved_conflicts": [], "mandatory_missing_information": [], "raw_source_findings": [],
            "terminal": {"status": "human_handoff", "reason": "Synthetic test only.",
                         "operator_decision_requested": "Review synthetic uncertainty."}}
    if role == "verification":
        actual = json.loads(request.messages[-1].content)
        for claim in json.loads(actual["verification_material"]["claims"]):
            original = claim["original"]
            judgments.append({"claim_id": claim["claim_id"], "status": "uncertain",
                "reason": "Scripted uncertainty is not a model quality assessment.",
                "evidence_refs": original["evidence_refs"], "sop_refs": original["sop_refs"],
                "digital_twin_refs": original["digital_twin_refs"]})
    document = {"schema_id": "role_response", "schema_version": "2.0.0", "role_id": role,
        "role_version": "fixed-output3-roles-r1", "basis": scope["context"]["basis"]["state"],
        "reason": "Synthetic five-role fixture.", "proposals": [], "payload": payload,
        "judgments": judgments}
    return FakeReply(completion_text=json.dumps(document), tool_requests=tools)


async def installed(monkeypatch, *, reply_factory=reply, profile=None, producer_type=OwnedFiveRoleProducer):
    if profile is None:
        _, profile = full_profile()
    producer, storage, value, adapter = await sourceful_tools(
        monkeypatch, profile=profile, producer_type=producer_type)
    monkeypatch.setattr(five_role_producer, "write_transaction", role_tool_store.write_transaction)
    monkeypatch.setattr(five_role_producer, "read_transaction", role_tool_store.read_transaction)
    for name in ("_version", "_state", "_known"):
        monkeypatch.setattr(terminal_sources, name, getattr(role_tool_store, name))
    from incident_platform.persistence import role_episode_store
    monkeypatch.setattr(terminal_sources, "state_source_reader", role_episode_store.state_source_reader)
    generate = adapter.generate

    async def scripted(request):
        assert not storage.inside
        adapter._replies.append(reply_factory(request))
        return await generate(request)

    adapter.generate = scripted
    return producer, storage, value, adapter


async def test_five_roles_one_actual_verifier_and_sourceful_prefix(monkeypatch):
    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    assert history.completion.acceptance.outcome == "human_handoff"
    assert history.provider_calls == 6
    assert history.handler_calls == 1
    assert history.acceptance.context.counts.agent_call_count == 5
    assert history.completion.final_provider_calls == 6
    assert storage.state.routing_metadata.retrieval_count == 1
    assert [r.context.role for r in adapter.received].count("verification") == 1
    before = exact_bytes(history.events[-1])
    restored = await producer.inspect("execution")
    assert exact_bytes(restored.events[-1]) == before and len(adapter.received) == 6


def selection(history):
    from incident_platform.persistence.five_role_terminal import FiveRoleTerminalRequest
    return FiveRoleTerminalRequest(schema_id="role_terminal_request", schema_version="2.0.0",
        capability="owned-mutable-five-role-terminal-commit-r1", owner_id=history.execution.owner_id,
        execution_id=history.execution.execution_id, completion_sequence=len(history.events) - 1,
        completion_hash=history.last_hash)


async def test_original_live_preparation_finalizes_without_reassessment_and_exact_lookup(monkeypatch):
    from pydantic import ValidationError

    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.five_role_producer import common_source_request
    from incident_platform.persistence.five_role_terminal import (
        FiveRoleTerminalStore,
        select_completion,
    )
    from incident_platform.persistence.role_terminal_records import RoleTerminalRequest
    from incident_platform.state.terminal_transition import apply_terminal_delta

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    selected = selection(history)
    commands = FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    request = common_source_request(history)
    select_completion(history, selected)
    preparation = commands._preparation(history, request, "2026-01-01T00:00:00.000000Z")
    terminal = apply_terminal_delta(storage.state, preparation.delta)
    assert terminal.active_basis == history.basis
    assert terminal.state_version == history.basis.state_version + 1
    assert terminal.terminal == history.completion.decision
    assert preparation.assessment.assessment_id == request.command_id
    assert preparation.delta.change.decision.decision_id == request.command_id
    assert preparation.acceptance == history.completion.acceptance
    assert preparation.acceptance.observation.output is None  # Uncertain judgments, not candidate promotion.
    assert request.intent.execution.execution_id == "execution"
    assert request.command_id != "execution" and len(request.command_id) <= 128
    # Same-connection terminal execution owner resolves actual stored producer rows.
    # These are transaction doubles, never imported declarations of completed calls.
    from types import SimpleNamespace

    from incident_platform.persistence.five_role_terminal import _CompletionOwner

    engine = object()
    producer._store.sources.engine.sync_engine = engine

    class Rows:
        def __init__(self, values):
            self.values = values

        def mappings(self):
            return self

        def one_or_none(self):
            assert len(self.values) <= 1
            return self.values[0] if self.values else None

        def all(self):
            return self.values

    connection = SimpleNamespace(engine=engine, in_transaction=lambda: True,
        execute=lambda statement: Rows(storage.rows.get(statement.get_final_froms()[0].name, [])))
    owner = _CompletionOwner(producer)
    owner.verify_on(connection, request)
    from incident_platform.persistence.terminal_records import OperatorIntent
    from incident_platform.state.terminal import bind_terminal_state
    operator_request = request.model_copy(update={"intent": OperatorIntent(
        kind="operator", before=bind_terminal_state(terminal), decision="accept", proposed_revision=None)})
    with pytest.raises(PersistenceError, match="native output3 completion required"):
        owner.verify_on(connection, operator_request)
    from incident_platform.persistence.five_role_producer import _Verifier
    with pytest.raises(PersistenceError, match="exact entry claim"):
        await _Verifier(producer, "execution", history.acceptance).assess(())
    changed_request = request.model_copy(update={"command_id": "another-command"})
    with pytest.raises(PersistenceError):
        owner.verify_on(connection, changed_request)
    assert len(adapter.received) == 6
    for change in ({"owner_id": "other-owner"}, {"execution_id": "other"},
                   {"completion_sequence": selected.completion_sequence - 1},
                   {"completion_hash": history.execution.profile_hash}):
        with pytest.raises(PersistenceError):
            select_completion(history, selected.model_copy(update=change))
    with pytest.raises(ValidationError):
        RoleTerminalRequest.model_validate(selected.model_dump(mode="json"))


@pytest.mark.parametrize("fault", ["provider_failure", "invalid_payload", "verifier_failure", "verifier_basis"])
async def test_actual_failure_never_becomes_accepted_completion_or_redispatch(monkeypatch, fault):
    from dataclasses import replace

    from incident_platform.persistence.errors import PersistenceError

    def replies(request):
        if request.context.role == ("verification" if fault == "verifier_failure" else "situation_assessment") and fault in {"provider_failure", "verifier_failure"}:
            return FakeReply(error=RuntimeError("synthetic secret must not leak"))
        original = reply(request)
        if fault == "verifier_basis" and request.context.role == "verification":
            document = json.loads(original.completion_text)
            document["basis"]["state_version"] += 1
            return replace(original, completion_text=json.dumps(document))
        if fault == "invalid_payload" and request.context.role == "planning":
            return replace(original, completion_text="invalid-json")
        return original

    producer, _storage, _value, adapter = await installed(monkeypatch, reply_factory=replies)
    if fault in {"verifier_failure", "verifier_basis"}:
        history = await producer.run("execution")
        assert history.completion.acceptance.outcome == "failed"
        assert history.completion.assessment is history.completion.decision is None
        assert "synthetic secret" not in history.completion.model_dump_json()
        assert history.provider_calls == 6
    else:
        with pytest.raises((PersistenceError, ValueError, InvalidJsonError)):
            await producer.run("execution")
        history = await producer.inspect("execution")
        assert history.completion is None
    before = len(adapter.received)
    with pytest.raises(PersistenceError):
        await producer.run("execution")
    assert len(adapter.received) == before


async def test_verifier_cancellation_keeps_actual_tail_and_never_repeats(monkeypatch):
    import asyncio

    from incident_platform.persistence.errors import PersistenceError

    def replies(request):
        return FakeReply(hang=True) if request.context.role == "verification" else reply(request)

    producer, _storage, _value, adapter = await installed(monkeypatch, reply_factory=replies)
    task = asyncio.create_task(producer.run("execution"))
    await asyncio.wait_for(adapter.call_started(5).wait(), timeout=30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The supervised verifier has its own cancellation/result retention. If still
    # uncertain, the reservation remains a hard stop, never an inferred completion.
    await asyncio.sleep(0)
    history = await producer.inspect("execution")
    assert history.completion is None or history.completion.acceptance.outcome == "cancelled"
    with pytest.raises(PersistenceError):
        await producer.run("execution")
    assert len(adapter.received) == 6


async def test_exact_new_history_rejects_lost_tail_rebound_context_and_changed_count(monkeypatch):
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.five_role_records import FiveRoleEvent
    from incident_platform.persistence.role_execution_records import digest
    from incident_platform.persistence.role_tool_history import (
        replay_five_roles,
        replay_tool_episodes,
    )

    producer, _storage, _value, _adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    assert replay_five_roles(history.execution, history.events) == history
    with pytest.raises(ValueError):
        replay_tool_episodes(history.execution, history.events)
    for field, value in (("final_provider_calls", 5), ("final_provider_calls", 7)):
        final = history.events[-1].model_copy(update={"observation": history.completion.model_copy(update={field: value})})
        with pytest.raises((PersistenceError, ValueError, InvalidJsonError)):
            replay_five_roles(history.execution, (*history.events[:-1], final))
    entry_index = next(i for i, e in enumerate(history.events) if e.observation.kind == "common_acceptance_started")
    original = history.events[entry_index]
    changed = original.observation.model_copy(update={"prefix_provider_calls": 4})
    events = list(history.events)
    events[entry_index] = original.model_copy(update={"observation": changed})
    for i in range(entry_index + 1, len(events)):
        events[i] = FiveRoleEvent.model_validate(events[i].model_copy(update={"previous_hash": digest(exact_bytes(events[i - 1]))}))
    with pytest.raises(PersistenceError):
        replay_five_roles(history.execution, tuple(events))


async def test_sourceful_recommendation_uses_native_payload_and_original_supported_verifier(monkeypatch):
    from dataclasses import replace

    def supported(request):
        original = reply(request)
        body = json.loads(original.completion_text)
        if request.context.role == "planning":
            scope = json.loads(request.messages[1].content)["payload_scope"]
            step = scope["sop_steps"][0]
            payload = body["payload"]
            payload["recommended_decision"] = "recommend_action"
            payload["terminal"].update(status="final_recommendation", operator_decision_requested=None)
            payload["proposed_actions"] = [{"action_id": "synthetic-action", "claim_id": "synthetic-action-claim",
                "description": "Synthetic template A.",
                "evidence_ids": [ref["evidence_id"] for ref in scope["context"]["evidence_sources"]],
                "sop_refs": [{"evaluation_id": step["evaluation"]["evaluation_id"],
                              "step_id": step["step_ref"]["step_id"]}], "digital_twin_refs": []}]
        if request.context.role == "verification":
            for judgment in body["judgments"]:
                judgment["status"] = "supported"
        return replace(original, completion_text=json.dumps(body))

    producer, _storage, _value, adapter = await installed(monkeypatch, reply_factory=supported)
    history = await producer.run("execution")
    assert history.completion.acceptance.outcome == "accepted_recommendation"
    assert history.completion.acceptance.observation.output == history.acceptance.candidate
    assert history.completion.assessment.observation.context == history.acceptance.context
    assert len(adapter.received) == 6


@pytest.mark.parametrize("fault", ["roles", "inference_timeout", "tool_timeout", "bounds", "assessor", "old_version"])
def test_exact_profile_checks_all_effective_values(fault):
    from pydantic import ValidationError

    _, profile = full_profile()
    document = profile.model_dump(mode="json")
    if fault == "roles":
        document["roles"][0]["instructions"] += " mutated"
    elif fault == "inference_timeout":
        document["timeout_ms"] = profile.limits.max_timeout_ms + 1
    elif fault == "tool_timeout":
        document["tool_timeout_ms"] = profile.tool_limits.max_timeout_ms + 1
    elif fault == "bounds":
        document["acceptance"]["policy"]["max_agent_calls"] += 1
    elif fault == "assessor":
        document["acceptance"]["assessor"]["settings"]["timeout_ms"] += 1
    else:
        document["schema_version"] = "2.0.0"
    with pytest.raises(ValidationError):
        FiveRoleProfile.model_validate(document)


def test_role_response_native_semantics_and_exact_reader_reject_illegal_combinations():
    from copy import deepcopy

    from pydantic import ValidationError

    from incident_platform.agents.common_response import (
        CommonRoleResponse,
        load_common_role_response,
    )
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.loader import parse_incident_state

    value, _ = full_profile()
    doc = {"schema_id": "role_response", "schema_version": "2.0.0",
        "role_id": "situation_assessment", "role_version": "fixed-output3-roles-r1",
        "basis": bind_incident_state(parse_incident_state(value.state)).model_dump(mode="json"),
        "reason": "Synthetic exact reader.", "proposals": [], "payload": None, "judgments": []}
    assert load_common_role_response(json.dumps(doc)) == CommonRoleResponse.model_validate(doc)
    with pytest.raises(TypeError):
        load_common_role_response("[]")
    for role in ("situation_assessment", "verification"):
        changed = deepcopy(doc)
        changed.update(role_id=role, payload={"bad": "not-a-native-payload"})
        with pytest.raises(ValidationError):
            CommonRoleResponse.model_validate(changed)


async def test_actual_timeout_is_failed_observation_not_accepted_terminal(monkeypatch):
    import asyncio

    from incident_platform.persistence.errors import PersistenceError

    deadlines = []
    original_timeout = asyncio.timeout

    def timeout(seconds):
        value = original_timeout(seconds)
        deadlines.append((seconds, value))
        return value

    producer, _storage, _value, adapter = await installed(monkeypatch,
        reply_factory=lambda request: FakeReply(hang=True))
    monkeypatch.setattr(asyncio, "timeout", timeout)
    task = asyncio.create_task(producer.run("execution"))
    # The real port installs its configured deadline; expire it only after actual
    # adapter entry, without racing normal source/pre-call preparation.
    await adapter.call_started(0).wait()
    assert len(deadlines) == 1
    assert deadlines[0][0] == producer._store.profile.timeout_ms / 1000
    deadlines[0][1].reschedule(asyncio.get_running_loop().time())
    with pytest.raises(PersistenceError, match="did not complete"):
        await task
    history = await producer.inspect("execution")
    assert history.result.result.status == "timeout"
    assert history.provider_calls == 1 and history.completion is None
    with pytest.raises(PersistenceError):
        await producer.invoke("execution")
    assert len(adapter.received) == 1


async def test_late_verifier_installation_drift_cannot_publish_accepted_completion(monkeypatch):
    from incident_platform.persistence.errors import PersistenceError

    producer, _storage, _value, adapter = await installed(monkeypatch)
    generate = adapter.generate
    original = producer._store.profile

    async def drift(request):
        result = await generate(request)
        if request.context.role == "verification":
            producer._store.profile = original.model_copy(update={"profile_id": "changed-after-call"})
        return result

    adapter.generate = drift
    with pytest.raises(PersistenceError):
        await producer.run("execution")
    producer._store.profile = original
    history = await producer.inspect("execution")
    assert history.completion is None
    assert history.acceptance is not None
    assert len(adapter.received) == 6
    with pytest.raises(PersistenceError):
        await producer.invoke("execution")
    assert len(adapter.received) == 6


async def test_real_terminal_orchestration_with_transaction_double_recovers_once(monkeypatch):
    from incident_platform.persistence import five_role_terminal, terminal_commands
    from incident_platform.persistence.five_role_terminal import FiveRoleTerminalStore
    from incident_platform.state.terminal import TerminalState

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (five_role_terminal, terminal_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(terminal_commands, "_current", role_tool_store._current)
    commands = FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    selected = selection(history)
    outcome = await commands.submit(selected)
    assert outcome.disposition == "committed"
    assert isinstance(storage.state, TerminalState)
    assert storage.state.active_basis == history.basis
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["terminal_outbox"]) == 1

    async def no_current_sources(*args, **kwargs):
        raise ValueError("synthetic current permission/source unavailable after terminal commit")

    monkeypatch.setattr(producer._store.sources, "load_verified_view_on", no_current_sources)
    # Historical reconciliation uses actual owned completion + canonical terminal
    # receipts, not a fresh source grant at n+1 or a new semantic assessment.
    assert await commands.submit(selected) == outcome
    assert await commands.outcome(selected) == outcome
    assert await producer.inspect_structure("execution") == history
    assert len(adapter.received) == 6


@pytest.mark.parametrize("stage", ["preparation", "terminal"])
async def test_unknown_terminal_commit_recovery_never_repeats_original_verifier(monkeypatch, stage):
    from incident_platform.persistence import five_role_terminal, terminal_commands
    from incident_platform.persistence.errors import CommitOutcomeUnknown
    from incident_platform.persistence.five_role_terminal import FiveRoleTerminalStore

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (five_role_terminal, terminal_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(terminal_commands, "_current", role_tool_store._current)
    commands = FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    selected = selection(history)
    finish = commands._commands._finish

    async def lose_final(request):
        storage.lost = True
        return await finish(request)

    if stage == "preparation":
        storage.lost = True
    else:
        monkeypatch.setattr(commands._commands, "_finish", lose_final)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(selected)
    monkeypatch.setattr(commands._commands, "_finish", finish)
    outcome = await commands.submit(selected)
    assert outcome.disposition == "committed"
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["terminal_outbox"]) == 1 and len(adapter.received) == 6


async def test_terminal_last_material_callback_cannot_change_installation_after_check(monkeypatch):
    from incident_platform.persistence import five_role_terminal, terminal_commands
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.five_role_terminal import FiveRoleTerminalStore
    from incident_platform.persistence.terminal_sources import LoadedTerminalSources
    from incident_platform.state.binding import bind_incident_state

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (five_role_terminal, terminal_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(terminal_commands, "_current", role_tool_store._current)
    commands = FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    original = LoadedTerminalSources.material
    profile = producer._store.profile

    def drift(loaded, request):
        result = original(loaded, request)
        if storage.rows.get("terminal_outbox"):
            producer._store.profile = profile.model_copy(update={"profile_id": "last-callback-drift"})
        return result

    monkeypatch.setattr(LoadedTerminalSources, "material", drift)
    with pytest.raises(PersistenceError):
        await commands.submit(selection(history))
    producer._store.profile = profile
    assert bind_incident_state(storage.state) == history.basis
    assert not storage.rows.get("terminal_outbox") and not storage.rows.get("terminal_outcomes")
    assert len(adapter.received) == 6


def test_valid_native_response_cannot_mix_other_roles_payloads_and_judgments():
    from pydantic import ValidationError
    from semantic_payload_fixtures import payload_from_fixture
    from test_owned_role_episodes import hypothesis

    from incident_platform.agents.common_response import CommonRoleResponse

    value, _profile = full_profile()
    output = dict(value.output, raw_source_findings=[])
    payload = payload_from_fixture(output)
    base = {"schema_id": "role_response", "schema_version": "2.0.0",
        "role_id": "planning", "role_version": "fixed-output3-roles-r1",
        "basis": value.output["basis"]["state"], "reason": "Synthetic native response.",
        "proposals": [], "payload": payload, "judgments": []}
    assert CommonRoleResponse.model_validate(base).payload is not None
    for changed in (
        dict(base, role_id="verification"),
        dict(base, role_id="situation_assessment"),
        dict(base, proposals=[hypothesis(value).model_dump(mode="json")]),
        dict(base, payload=None, judgments=[{"claim_id": "synthetic-claim", "status": "uncertain",
            "reason": "Unknown.", "evidence_refs": [], "sop_refs": [], "digital_twin_refs": []}]),
    ):
        with pytest.raises(ValidationError):
            CommonRoleResponse.model_validate(changed)


def test_new_execution_hash_cannot_name_other_effective_profile():
    from pydantic import ValidationError

    from incident_platform.persistence.five_role_records import FiveRoleExecution
    from incident_platform.persistence.role_execution_records import digest
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.loader import parse_incident_state

    value, profile = full_profile()
    with pytest.raises(ValidationError, match="profile hash"):
        FiveRoleExecution(schema_id="owned_role_episode_execution", schema_version="3.0.0",
            owner_id="owner", execution_id="execution", trace_id="trace",
            initial_basis=bind_incident_state(parse_incident_state(value.state)),
            profile=profile, profile_hash=digest(b"not-this-profile"))


@pytest.mark.parametrize("phase", [2, 3, 4])
async def test_material_drift_at_entry_and_completion_rolls_back_publication(monkeypatch, phase):
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.terminal_sources import LoadedTerminalSources

    producer, _storage, _value, adapter = await installed(monkeypatch)
    original = LoadedTerminalSources.material
    calls = 0

    def changing(loaded, request):
        nonlocal calls
        calls += 1
        result = original(loaded, request)
        return b"independent material changed" if calls == phase else result

    monkeypatch.setattr(LoadedTerminalSources, "material", changing)
    with pytest.raises(PersistenceError, match="changed"):
        await producer.run("execution")
    history = await producer.inspect("execution")
    assert history.completion is None
    assert (history.acceptance is None) == (phase == 2)
    assert len(adapter.received) == (5 if phase == 2 else 6)


async def test_terminal_preparation_requires_exact_current_material_and_retained_original(monkeypatch):
    from incident_platform.persistence import five_role_terminal, terminal_commands
    from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
    from incident_platform.persistence.five_role_terminal import FiveRoleTerminalStore
    from incident_platform.persistence.records import storage_digest
    from incident_platform.persistence.terminal_sources import LoadedTerminalSources

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (five_role_terminal, terminal_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(terminal_commands, "_current", role_tool_store._current)
    commands = FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    original = LoadedTerminalSources.material
    for phase in (1, 2):
        calls = 0

        def changing(loaded, request, selected_phase=phase):
            nonlocal calls
            calls += 1
            material = original(loaded, request)
            return b"current material differs" if calls == selected_phase else material

        monkeypatch.setattr(LoadedTerminalSources, "material", changing)
        with pytest.raises(PersistenceError):
            await commands.submit(selection(history))
        assert not storage.rows.get("terminal_commands")
        assert not storage.rows.get("terminal_preparations")
    monkeypatch.setattr(LoadedTerminalSources, "material", original)
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(selection(history))
    row = storage.rows["terminal_preparations"][0]
    document = json.loads(row["document"])
    document["source_material"] = "tampered retained preparation"
    import rfc8785
    row["document"] = rfc8785.dumps(document)
    row["storage_sha256"] = storage_digest(row["document"])
    with pytest.raises(PersistenceError, match="original owned preparation differs"):
        await commands.submit(selection(history))
    assert not storage.rows.get("terminal_outcomes") and len(adapter.received) == 6


async def test_unfinished_or_wrong_owner_cannot_supply_terminal_or_acceptance_authority(monkeypatch):
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.five_role_producer import common_source_request
    from incident_platform.persistence.five_role_terminal import (
        FiveRoleTerminalRequest,
        FiveRoleTerminalStore,
    )
    from incident_platform.persistence.role_execution_records import digest

    producer, _storage, _value, adapter = await installed(monkeypatch)
    history = await producer.inspect("execution")
    with pytest.raises(PersistenceError, match="entry required"):
        common_source_request(history)
    with pytest.raises(PersistenceError, match="planning response required"):
        await producer.accept("execution")
    commands = FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    request = FiveRoleTerminalRequest(schema_id="role_terminal_request", schema_version="2.0.0",
        capability="owned-mutable-five-role-terminal-commit-r1", owner_id="uninstalled-owner",
        execution_id="execution", completion_sequence=0, completion_hash=digest(b"nothing"))
    with pytest.raises(PersistenceError, match="another installed owner"):
        await commands.submit(request)
    assert not adapter.received


def test_live_observer_preserves_one_independent_record_only():
    from incident_platform.output.common_acceptance import CommonAcceptanceResult
    from incident_platform.persistence.five_role_producer import _Observed

    value, _ = full_profile()
    observed = _Observed()
    result = CommonAcceptanceResult("failed", value.context.basis, None, (), None, "Review")
    observed.record(result)
    assert observed.result == result and observed.result is not result
    with pytest.raises(ValueError, match="one live"):
        observed.record(result)


async def test_owned_completion_rejects_missing_entry_rebound_scope_and_incomplete_tail(monkeypatch):
    """Pure replay cannot repair a missing owner phase or silently trust a partial tail."""
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.five_role_records import FiveRoleEvent
    from incident_platform.persistence.role_execution_records import digest
    from incident_platform.persistence.role_tool_history import replay_five_roles

    producer, _storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    original = list(history.events)
    entry_index = next(i for i, event in enumerate(original)
                       if event.observation.kind == "common_acceptance_started")
    call_index = next(i for i, event in enumerate(original)
                      if event.observation.kind == "call_reserved")
    tail_index = max(i for i, event in enumerate(original)
                     if event.observation.kind == "call_observed")

    def rebuild(events):
        previous = digest(exact_bytes(history.execution))
        rebound = []
        for index, event in enumerate(events):
            updated = FiveRoleEvent.model_validate(event.model_copy(update={
                "sequence": index, "previous_hash": previous}))
            rebound.append(updated)
            previous = digest(exact_bytes(updated))
        return tuple(rebound)

    cases = [(original + [original[-1]], "completion is immutable"),
             (original[:entry_index] + original[entry_index + 1:], "verification admission")]
    changed = list(original)
    reserved = changed[call_index].observation
    context = reserved.payload_scope.context
    altered = context.model_copy(update={"counts": context.counts.model_copy(
        update={"agent_call_count": context.counts.agent_call_count + 1})})
    changed[call_index] = changed[call_index].model_copy(update={"observation": reserved.model_copy(
        update={"payload_scope": reserved.payload_scope.model_copy(update={"context": altered})})})
    cases.append((changed, "original payload scope"))
    changed = list(original)
    entry = changed[entry_index].observation
    altered = entry.context.model_copy(update={"counts": entry.context.counts.model_copy(
        update={"agent_call_count": entry.context.counts.agent_call_count + 1})})
    changed[entry_index] = changed[entry_index].model_copy(update={"observation": entry.model_copy(
        update={"context": altered})})
    cases.append((changed, "original payload binding"))
    changed = list(original)
    changed[tail_index] = changed[tail_index].model_copy(update={"observation":
        changed[tail_index].observation.model_copy(update={"events": ()})})
    cases.append((changed, "complete verifier result"))
    for events, error in cases:
        with pytest.raises(PersistenceError, match=error):
            replay_five_roles(history.execution, rebuild(events))
    # Inspection and a second admission attempt never spend another verifier call.
    with pytest.raises(PersistenceError, match="never assess twice"):
        await producer.accept("execution")
    assert await producer.inspect_structure("execution") == history
    assert len(adapter.received) == 6
