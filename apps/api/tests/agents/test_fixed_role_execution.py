"""Check fixed roles with saved model replies and source tools."""


import json
from dataclasses import replace

import pytest
from test_role_tool_commands import sourceful_tools, tool_profile

from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
)
from incident_platform.agents.role_settings import get_role_settings
from incident_platform.agents.roles import RoleDefinition
from incident_platform.agents.source_roles import build_source_roles
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED, CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
)
from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.model import SourceToolKind, ToolRequest
from incident_platform.output.acceptance import ACCEPTANCE_CANCELLED, ACCEPTANCE_FAILED
from incident_platform.persistence.decisions import final_decision_sources
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import ROLE_SETTINGS_CHANGED, PersistenceError
from incident_platform.persistence.roles import (
    five_role_producer,
    role_tool_store,
)
from incident_platform.persistence.roles.five_role_producer import build_five_role_runner
from incident_platform.persistence.roles.five_role_records import FiveRoleProfile
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_producer import RoleRequestSettings


def full_profile():
    value, prior = tool_profile()
    doc = prior.model_dump(mode="json")
    doc.update(schema_id=RoleRecordKind.FIXED_PROFILE,
        roles=[get_role_settings(role).model_dump(mode="json") for role in build_source_roles()])
    doc["limits"]["max_input_chars"] = 100000
    doc["run_limits"]["max_agent_calls"] = 12
    assessor = {"kind": "verification_role", "implementation_id": "fixed_role_verifier",
        "implementation_version": "verify_fixed_role_reply", "settings": {
            "role": doc["roles"][-1], "model": doc["model"], "settings": doc["settings"],
            "timeout_ms": doc["timeout_ms"], "limits": doc["limits"]}}
    doc["acceptance"] = {"schema_id": "output_context_policy",
        "policy": doc["run_limits"], "assessor": assessor, "assessor_timeout_ms": 60000,
        "handoff_decision_requested": "Review synthetic uncertainty."}
    return value, FiveRoleProfile.model_validate(doc)


def reply(request, *, request_tool=True):
    item = json.loads(request.messages[1].content)
    scope = item["payload_scope"]
    role = request.context.role
    payload = None
    claim_checks = []
    tools = ()
    if role == ROLE_SOP_CONTEXT_RETRIEVAL and request_tool and not scope["context"]["sop_evaluations"]:
        tools = (ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.INCIDENT,
                            arguments_json='{"resource_id":"synthetic-sop"}'),)
    if role == ROLE_PLANNING:
        payload = {"schema_id": "incident_semantic_payload",
            "assessment": {"summary": "Synthetic observations require operator review.", "claims": [{
                "claim_id": "synthetic-claim", "statement": "Synthetic incident needs review.",
                "evidence_ids": [ref["evidence_id"] for ref in scope["context"]["evidence_sources"]],
                "sop_refs": [], "digital_twin_refs": []}]},
            "recommended_decision": "human_handoff", "proposed_actions": [],
            "unresolved_conflicts": [], "mandatory_missing_information": [], "raw_source_findings": [],
            "outcome": {"status": "human_handoff", "reason": "Synthetic test only.",
                         "operator_decision_requested": "Review synthetic uncertainty."}}
    if role == ROLE_VERIFICATION:
        actual = json.loads(request.messages[-1].content)
        for claim in json.loads(actual["verification_material"]["claims"]):
            original = claim["original"]
            claim_checks.append({"claim_id": claim["claim_id"], "status": CLAIM_UNCERTAIN,
                "reason": "Scripted uncertainty is not a model quality assessment.",
                "evidence_refs": original["evidence_refs"], "sop_refs": original["sop_refs"],
                "digital_twin_refs": original["digital_twin_refs"]})
    document = {"schema_id": "role_reply_with_source_ids", "role_id": role,
        "role_profile": "fixed_roles_with_source_tools", "basis": scope["context"]["basis"]["state"],
        "reason": "Synthetic five-role fixture.", "proposals": [], "payload": payload,
        "claim_checks": claim_checks}
    return FakeReply(completion_text=json.dumps(document), tool_requests=tools)


async def installed(monkeypatch, *, reply_factory=reply, profile=None, producer_type=build_five_role_runner):
    if profile is None:
        _, profile = full_profile()
    producer, storage, value, adapter = await sourceful_tools(
        monkeypatch, profile=profile, producer_type=producer_type)
    monkeypatch.setattr(five_role_producer, "write_transaction", role_tool_store.write_transaction)
    for name in ("read_state_row", "state_from_row", "read_observation"):
        monkeypatch.setattr(final_decision_sources, name, getattr(role_tool_store, name))
    from incident_platform.persistence.roles import role_episode_store
    monkeypatch.setattr(final_decision_sources, "state_source_reader", role_episode_store.state_source_reader)
    generate = adapter.generate

    async def scripted(request):
        assert not storage.inside
        adapter._replies.append(reply_factory(request))
        return await generate(request)

    adapter.generate = scripted
    return producer, storage, value, adapter


async def test_five_roles_check_sources_and_call_the_verifier_once(monkeypatch):
    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    assert history.completion.acceptance.outcome == HUMAN_HANDOFF
    assert history.provider_calls == 6
    assert history.handler_calls == 1
    assert history.acceptance.context.counts.agent_call_count == 5
    assert history.completion.final_provider_calls == 6
    assert storage.state.routing_metadata.retrieval_count == 1
    assert [r.context.role for r in adapter.received].count("verification") == 1
    before = write_model_json(history.events[-1])
    restored = await producer.inspect("execution")
    assert write_model_json(restored.events[-1]) == before and len(adapter.received) == 6


async def test_verifier_source_selections_keep_exact_checks_when_reopened(monkeypatch):
    from incident_platform.agents.verification_source_choices import (
        CHECKED_CLAIM_SOURCES,
        checked_claim_sources,
    )
    from incident_platform.inference.model import Message

    def prepare(history, request):
        if request.context.role != ROLE_VERIFICATION:
            return request
        material = json.loads(request.messages[-1].content)
        material[CHECKED_CLAIM_SOURCES] = checked_claim_sources(history.acceptance.source_material)
        message = Message(role="user", content=json.dumps(material))
        return request.model_copy(update={"messages": (*request.messages[:-1], message)})

    def build(*args, **kwargs):
        return build_five_role_runner(
            *args, **kwargs, prepare_request=prepare, select_verifier_sources=True,
        )

    def references(request):
        standard = reply(request)
        if request.context.role != ROLE_VERIFICATION:
            assert '"source_ids"' not in request.messages[0].content
            return standard
        assert '"source_ids"' in request.messages[0].content
        material = json.loads(request.messages[-1].content)
        document = json.loads(standard.completion_text)
        choices = material[CHECKED_CLAIM_SOURCES]
        for check in document["claim_checks"]:
            check["source_ids"] = [ref["source_id"] for ref in choices[check["claim_id"]]]
            for field in ("evidence_refs", "sop_refs", "digital_twin_refs"):
                del check[field]
        return replace(standard, completion_text=json.dumps(document))

    producer, _storage, _value, adapter = await installed(
        monkeypatch, producer_type=build, reply_factory=references,
    )
    history = await producer.run("execution")
    assert history.completion.acceptance.outcome == HUMAN_HANDOFF
    assert history.completion.acceptance.observation.claim_checks
    before = write_model_json(history.events[-1])
    restored = await producer.inspect("execution")
    assert write_model_json(restored.events[-1]) == before
    assert [r.context.role for r in adapter.received].count(ROLE_VERIFICATION) == 1


async def test_runner_rejects_state_fields_in_a_different_role_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_settings = five_role_producer.fixed_role_request_settings

    def change_order(roles: tuple[RoleDefinition, ...]) -> RoleRequestSettings:
        settings = build_settings(roles)
        return replace(settings, state_roles=settings.state_roles[::-1])

    monkeypatch.setattr(five_role_producer, "fixed_role_request_settings", change_order)
    with pytest.raises(PersistenceError, match="role order must match the installed settings") as error:
        await installed(monkeypatch)
    assert error.value.code == ROLE_SETTINGS_CHANGED


def selection(history):
    from incident_platform.persistence.roles.finish_fixed_role_run import FixedRoleFinishRequest
    return FixedRoleFinishRequest(schema_id=RoleRecordKind.FIXED_FINISH_REQUEST,
        service_id=history.execution.service_id,
        execution_id=history.execution.execution_id, completion_sequence=len(history.events) - 1,
        completion_hash=history.last_hash)


async def test_original_preparation_commits_without_another_verifier_call(monkeypatch):
    from pydantic import ValidationError

    from incident_platform.persistence.decisions.role_decision_records import StateRoleFinishRequest
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.roles.finish_fixed_role_run import (
        FiveRoleFinishStore,
        select_completion,
    )
    from incident_platform.persistence.roles.five_role_producer import common_source_request
    from incident_platform.state.finish_incident import apply_incident_decision_change

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    selected = selection(history)
    commands = FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    request = common_source_request(history)
    select_completion(history, selected)
    preparation = commands._preparation(history, request, "2026-01-01T00:00:00.000000Z")
    decision_state = apply_incident_decision_change(storage.state, preparation.delta)
    assert decision_state.active_basis == history.basis
    assert decision_state.state_version == history.basis.state_version + 1
    assert decision_state.final_decision == history.completion.decision
    assert preparation.assessment.assessment_id == request.command_id
    assert preparation.delta.change.decision.decision_id == request.command_id
    assert preparation.acceptance == history.completion.acceptance
    assert preparation.acceptance.observation.output is None  # Uncertain claim checks, not candidate promotion.
    assert request.intent.execution.execution_id == "execution"
    assert request.command_id != "execution" and len(request.command_id) <= 128
    # Check the original execution rows on the same database connection.
    # These are transaction doubles, never imported declarations of completed calls.
    from types import SimpleNamespace

    from incident_platform.persistence.roles.finish_fixed_role_run import _FixedRunCheck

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
    run_check = _FixedRunCheck(producer)
    run_check.verify_on(connection, request)
    from incident_platform.persistence.decisions.final_decision_records import OperatorIntent
    from incident_platform.state.final_state import bind_incident_decision_state
    operator_request = request.model_copy(update={"intent": OperatorIntent(
        kind="operator", before=bind_incident_decision_state(decision_state), decision="accept", proposed_revision=None)})
    with pytest.raises(PersistenceError, match="Use the saved output with its source context"):
        run_check.verify_on(connection, operator_request)
    from incident_platform.persistence.roles.five_role_producer import _Verifier
    with pytest.raises(PersistenceError, match="exact entry claim"):
        await _Verifier(producer, "execution", history.acceptance).assess(())
    changed_request = request.model_copy(update={"command_id": "another-command"})
    with pytest.raises(PersistenceError):
        run_check.verify_on(connection, changed_request)
    assert len(adapter.received) == 6
    for change in ({"service_id": "other-run-store"}, {"execution_id": "other"},
                   {"completion_sequence": selected.completion_sequence - 1},
                   {"completion_hash": history.execution.profile_hash}):
        with pytest.raises(PersistenceError):
            select_completion(history, selected.model_copy(update=change))
    with pytest.raises(ValidationError):
        StateRoleFinishRequest.model_validate(selected.model_dump(mode="json"))


@pytest.mark.parametrize("fault", ["provider_failure", "invalid_payload", "verifier_failure", "verifier_basis"])
async def test_failed_role_run_keeps_failure_and_does_not_start_again(monkeypatch, fault):
    from dataclasses import replace

    from incident_platform.persistence.errors import PersistenceError

    def replies(request):
        if request.context.role == (ROLE_VERIFICATION if fault == "verifier_failure" else ROLE_SITUATION_ASSESSMENT) and fault in {"provider_failure", "verifier_failure"}:
            return FakeReply(error=RuntimeError("synthetic secret must not leak"))
        original = reply(request)
        if fault == "verifier_basis" and request.context.role == ROLE_VERIFICATION:
            document = json.loads(original.completion_text)
            document["basis"]["state_version"] += 1
            return replace(original, completion_text=json.dumps(document))
        if fault == "invalid_payload" and request.context.role == ROLE_PLANNING:
            return replace(original, completion_text="invalid-json")
        return original

    producer, _storage, _value, adapter = await installed(monkeypatch, reply_factory=replies)
    if fault in {"verifier_failure", "verifier_basis"}:
        history = await producer.run("execution")
        assert history.completion.acceptance.outcome == ACCEPTANCE_FAILED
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
        return FakeReply(hang=True) if request.context.role == ROLE_VERIFICATION else reply(request)

    producer, _storage, _value, adapter = await installed(monkeypatch, reply_factory=replies)
    task = asyncio.create_task(producer.run("execution"))
    await asyncio.wait_for(adapter.call_started(5).wait(), timeout=30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The verifier records its cancellation and result separately. If still
    # uncertain, the reservation remains a hard stop, never an inferred completion.
    await asyncio.sleep(0)
    history = await producer.inspect("execution")
    assert history.completion is None or history.completion.acceptance.outcome == ACCEPTANCE_CANCELLED
    with pytest.raises(PersistenceError):
        await producer.run("execution")
    assert len(adapter.received) == 6


async def test_exact_new_history_rejects_lost_tail_rebound_context_and_changed_count(monkeypatch):
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.roles.five_role_records import FiveRoleEvent
    from incident_platform.persistence.roles.role_execution_records import digest
    from incident_platform.persistence.roles.role_tool_history import (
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
        events[i] = FiveRoleEvent.model_validate(events[i].model_copy(update={"previous_hash": digest(write_model_json(events[i - 1]))}))
    with pytest.raises(PersistenceError):
        replay_five_roles(history.execution, tuple(events))


async def test_sourceful_recommendation_uses_native_payload_and_original_supported_verifier(monkeypatch):
    from dataclasses import replace

    def supported(request):
        original = reply(request)
        body = json.loads(original.completion_text)
        if request.context.role == ROLE_PLANNING:
            scope = json.loads(request.messages[1].content)["payload_scope"]
            step = scope["sop_steps"][0]
            payload = body["payload"]
            payload["recommended_decision"] = "recommend_action"
            payload["outcome"].update(status=FINAL_RECOMMENDATION, operator_decision_requested=None)
            payload["proposed_actions"] = [{"action_id": "synthetic-action", "claim_id": "synthetic-action-claim",
                "description": "Synthetic template A.",
                "evidence_ids": [ref["evidence_id"] for ref in scope["context"]["evidence_sources"]],
                "sop_refs": [{"evaluation_id": step["evaluation"]["evaluation_id"],
                              "step_id": step["step_ref"]["step_id"]}], "digital_twin_refs": []}]
        if request.context.role == ROLE_VERIFICATION:
            for claim_check in body["claim_checks"]:
                claim_check["status"] = CLAIM_SUPPORTED
        return replace(original, completion_text=json.dumps(body))

    producer, _storage, _value, adapter = await installed(monkeypatch, reply_factory=supported)
    history = await producer.run("execution")
    assert history.completion.acceptance.outcome == ACCEPTED_RECOMMENDATION
    assert history.completion.acceptance.observation.output == history.acceptance.candidate
    assert history.completion.assessment.observation.context == history.acceptance.context
    assert len(adapter.received) == 6


@pytest.mark.parametrize("fault", ["roles", "inference_timeout", "tool_timeout", "run_limits", "assessor", "old_version"])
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
    elif fault == "run_limits":
        document["acceptance"]["policy"]["max_agent_calls"] += 1
    elif fault == "assessor":
        document["acceptance"]["assessor"]["settings"]["timeout_ms"] += 1
    else:
        document["schema_version"] = "unexpected_format"
    with pytest.raises(ValidationError):
        FiveRoleProfile.model_validate(document)


def test_role_response_native_semantics_and_exact_reader_reject_illegal_combinations():
    from copy import deepcopy

    from pydantic import ValidationError

    from incident_platform.agents.source_role_response import (
        CommonRoleResponse,
        load_source_role_response,
    )
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.loader import parse_incident_state

    value, _ = full_profile()
    doc = {"schema_id": "role_reply_with_source_ids",
        "role_id": ROLE_SITUATION_ASSESSMENT, "role_profile": "fixed_roles_with_source_tools",
        "basis": bind_incident_state(parse_incident_state(value.state)).model_dump(mode="json"),
        "reason": "Synthetic exact reader.", "proposals": [], "payload": None, "claim_checks": []}
    assert load_source_role_response(json.dumps(doc)) == CommonRoleResponse.model_validate(doc)
    with pytest.raises(TypeError):
        load_source_role_response("[]")
    for role in (ROLE_SITUATION_ASSESSMENT, "verification"):
        changed = deepcopy(doc)
        changed.update(role_id=role, payload={"bad": "not-a-native-payload"})
        with pytest.raises(ValidationError):
            CommonRoleResponse.model_validate(changed)


async def test_actual_timeout_is_failed_observation_not_accepted_finish(monkeypatch):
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
        if request.context.role == ROLE_VERIFICATION:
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


async def test_real_finish_orchestration_with_transaction_double_recovers_once(monkeypatch):
    from incident_platform.persistence.decisions import final_decision_commands
    from incident_platform.persistence.roles import finish_fixed_role_run
    from incident_platform.persistence.roles.finish_fixed_role_run import FiveRoleFinishStore
    from incident_platform.state.final_state import IncidentDecisionState

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (finish_fixed_role_run, final_decision_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(final_decision_commands, "_current", role_tool_store._current)
    commands = FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    selected = selection(history)
    outcome = await commands.submit(selected)
    assert outcome.disposition == DECISION_COMMITTED
    assert isinstance(storage.state, IncidentDecisionState)
    assert storage.state.active_basis == history.basis
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["decision_outbox"]) == 1

    async def no_current_sources(*args, **kwargs):
        raise ValueError("synthetic current permission/source unavailable after final commit")

    monkeypatch.setattr(producer._store.sources, "load_verified_view_on", no_current_sources)
    # Recovery checks the saved completion and decision records with the earlier receipts.
    assert await commands.submit(selected) == outcome
    assert await commands.outcome(selected) == outcome
    assert await producer.inspect_structure("execution") == history
    assert len(adapter.received) == 6


@pytest.mark.parametrize("stage", ["preparation", "outcome"])
async def test_unknown_decision_commit_recovery_never_repeats_original_verifier(monkeypatch, stage):
    from incident_platform.persistence.decisions import final_decision_commands
    from incident_platform.persistence.errors import CommitOutcomeUnknown
    from incident_platform.persistence.roles import finish_fixed_role_run
    from incident_platform.persistence.roles.finish_fixed_role_run import FiveRoleFinishStore

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (finish_fixed_role_run, final_decision_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(final_decision_commands, "_current", role_tool_store._current)
    commands = FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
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
    assert outcome.disposition == DECISION_COMMITTED
    assert storage.state.state_version == history.basis.state_version + 1
    assert len(storage.rows["decision_outbox"]) == 1 and len(adapter.received) == 6


async def test_finish_last_material_callback_cannot_change_installation_after_check(monkeypatch):
    from incident_platform.persistence.decisions import final_decision_commands
    from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.roles import finish_fixed_role_run
    from incident_platform.persistence.roles.finish_fixed_role_run import FiveRoleFinishStore
    from incident_platform.state.binding import bind_incident_state

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (finish_fixed_role_run, final_decision_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(final_decision_commands, "_current", role_tool_store._current)
    commands = FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    original = LoadedDecisionSources.material
    profile = producer._store.profile

    def drift(loaded, request):
        result = original(loaded, request)
        if storage.rows.get("decision_outbox"):
            producer._store.profile = profile.model_copy(update={"profile_id": "last-callback-drift"})
        return result

    monkeypatch.setattr(LoadedDecisionSources, "material", drift)
    with pytest.raises(PersistenceError):
        await commands.submit(selection(history))
    producer._store.profile = profile
    assert bind_incident_state(storage.state) == history.basis
    assert not storage.rows.get("decision_outbox") and not storage.rows.get("decision_outcomes")
    assert len(adapter.received) == 6


def test_valid_native_response_cannot_mix_other_roles_payloads_and_claim_checks():
    from model_reply_test_data import make_model_reply
    from pydantic import ValidationError
    from test_role_sessions import hypothesis

    from incident_platform.agents.source_role_response import CommonRoleResponse

    value, _profile = full_profile()
    output = dict(value.output, raw_source_findings=[])
    payload = make_model_reply(output)
    base = {"schema_id": "role_reply_with_source_ids",
        "role_id": ROLE_PLANNING, "role_profile": "fixed_roles_with_source_tools",
        "basis": value.output["basis"]["state"], "reason": "Synthetic native response.",
        "proposals": [], "payload": payload, "claim_checks": []}
    assert CommonRoleResponse.model_validate(base).payload is not None
    for changed in (
        dict(base, role_id=ROLE_VERIFICATION),
        dict(base, role_id=ROLE_SITUATION_ASSESSMENT),
        dict(base, proposals=[hypothesis(value).model_dump(mode="json")]),
        dict(base, payload=None, claim_checks=[{"claim_id": "synthetic-claim", "status": CLAIM_UNCERTAIN,
            "reason": "Unknown.", "evidence_refs": [], "sop_refs": [], "digital_twin_refs": []}]),
    ):
        with pytest.raises(ValidationError):
            CommonRoleResponse.model_validate(changed)


def test_new_execution_hash_cannot_name_other_effective_profile():
    from pydantic import ValidationError

    from incident_platform.persistence.roles.five_role_records import FiveRoleExecution
    from incident_platform.persistence.roles.role_execution_records import digest
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.loader import parse_incident_state

    value, profile = full_profile()
    with pytest.raises(ValidationError, match="profile hash"):
        FiveRoleExecution(schema_id=RoleRecordKind.FIXED_RUN,
            service_id="role_service", execution_id="execution", trace_id="trace",
            initial_basis=bind_incident_state(parse_incident_state(value.state)),
            profile=profile, profile_hash=digest(b"not-this-profile"))


@pytest.mark.parametrize("phase", [2, 3, 4])
async def test_material_drift_at_entry_and_completion_rolls_back_publication(monkeypatch, phase):
    from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources
    from incident_platform.persistence.errors import PersistenceError

    producer, _storage, _value, adapter = await installed(monkeypatch)
    original = LoadedDecisionSources.material
    calls = 0

    def changing(loaded, request):
        nonlocal calls
        calls += 1
        result = original(loaded, request)
        return b"independent material changed" if calls == phase else result

    monkeypatch.setattr(LoadedDecisionSources, "material", changing)
    with pytest.raises(PersistenceError, match="changed"):
        await producer.run("execution")
    history = await producer.inspect("execution")
    assert history.completion is None
    assert (history.acceptance is None) == (phase == 2)
    assert len(adapter.received) == (5 if phase == 2 else 6)


async def test_decision_preparation_requires_exact_current_material_and_saved_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.decisions import final_decision_commands
    from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources
    from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
    from incident_platform.persistence.roles import finish_fixed_role_run
    from incident_platform.persistence.roles.finish_fixed_role_run import FiveRoleFinishStore

    producer, storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    for module in (finish_fixed_role_run, final_decision_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(final_decision_commands, "_current", role_tool_store._current)
    commands = FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    original = LoadedDecisionSources.material
    for phase in (1, 2):
        calls = 0

        def changing(loaded, request, selected_phase=phase):
            nonlocal calls
            calls += 1
            material = original(loaded, request)
            return b"current material differs" if calls == selected_phase else material

        monkeypatch.setattr(LoadedDecisionSources, "material", changing)
        with pytest.raises(PersistenceError):
            await commands.submit(selection(history))
        assert not storage.rows.get("decision_commands")
        assert not storage.rows.get("decision_preparations")
    monkeypatch.setattr(LoadedDecisionSources, "material", original)
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(selection(history))
    row = storage.rows["decision_preparations"][0]
    document = json.loads(row["document"])
    document["source_material"] = "tampered saved preparation"
    import rfc8785
    row["document"] = rfc8785.dumps(document)
    row["storage_sha256"] = hash_bytes(row["document"])
    with pytest.raises(PersistenceError, match="preparation differs from the original saved record"):
        await commands.submit(selection(history))
    assert not storage.rows.get("decision_outcomes") and len(adapter.received) == 6


async def test_final_acceptance_requires_the_finished_run_that_sent_the_request(monkeypatch):
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.roles.finish_fixed_role_run import (
        FiveRoleFinishStore,
        FixedRoleFinishRequest,
    )
    from incident_platform.persistence.roles.five_role_producer import common_source_request
    from incident_platform.persistence.roles.role_execution_records import digest

    producer, _storage, _value, adapter = await installed(monkeypatch)
    history = await producer.inspect("execution")
    with pytest.raises(PersistenceError, match="original output review is required"):
        common_source_request(history)
    with pytest.raises(PersistenceError, match="planning reply already recorded"):
        await producer.accept("execution")
    commands = FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    request = FixedRoleFinishRequest(schema_id=RoleRecordKind.FIXED_FINISH_REQUEST,
        service_id="missing-run-store",
        execution_id="execution", completion_sequence=0, completion_hash=digest(b"nothing"))
    with pytest.raises(PersistenceError, match="different completion service"):
        await commands.submit(request)
    assert not adapter.received


def test_call_observer_saves_one_independent_result():
    from incident_platform.output.reference_acceptance import CommonAcceptanceResult
    from incident_platform.persistence.roles.five_role_producer import _Observed

    value, _ = full_profile()
    observed = _Observed()
    result = CommonAcceptanceResult(ACCEPTANCE_FAILED, value.context.basis, None, (), None, "Review")
    observed.record(result)
    assert observed.result == result and observed.result is not result
    with pytest.raises(ValueError, match="one verifier result is required"):
        observed.record(result)


async def test_completion_requires_matching_run_and_complete_verification(monkeypatch):
    """Replay needs every saved step before it can trust the ending."""
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.roles.five_role_records import FiveRoleEvent
    from incident_platform.persistence.roles.role_execution_records import digest
    from incident_platform.persistence.roles.role_tool_history import replay_five_roles

    producer, _storage, _value, adapter = await installed(monkeypatch)
    history = await producer.run("execution")
    original = list(history.events)
    entry_index = next(i for i, event in enumerate(original)
                       if event.observation.kind == "common_acceptance_started")
    call_index = next(i for i, event in enumerate(original)
                      if event.observation.kind == "call_reserved")
    tail_index = max(i for i, event in enumerate(original)
                     if event.observation.kind == "call_observed")

    def rebuild(events: tuple[FiveRoleEvent, ...]) -> tuple[FiveRoleEvent, ...]:
        previous = digest(write_model_json(history.execution))
        rebound = []
        for index, event in enumerate(events):
            updated = FiveRoleEvent.model_validate(event.model_copy(update={
                "sequence": index, "previous_hash": previous}))
            rebound.append(updated)
            previous = digest(write_model_json(updated))
        return tuple(rebound)

    cases = [(original + [original[-1]], "The saved completion ends the run"),
             (original[:entry_index] + original[entry_index + 1:], "only the original output check can call the verifier")]
    changed = list(original)
    reserved = changed[call_index].observation
    context = reserved.payload_scope.context
    altered = context.model_copy(update={"counts": context.counts.model_copy(
        update={"agent_call_count": context.counts.agent_call_count + 1})})
    changed[call_index] = changed[call_index].model_copy(update={"observation": reserved.model_copy(
        update={"payload_scope": reserved.payload_scope.model_copy(update={"context": altered})})})
    cases.append((changed, "The saved request must keep the incident state"))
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
