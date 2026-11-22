"""Actual scripted common verifier over the shared durable-role driver (DB doubles)."""

import json

from test_owned_five_roles import full_profile, installed, reply

from incident_platform.experiments.role_configuration import freeze_role
from incident_platform.inference.fake import FakeReply
from incident_platform.output.neutral_verifier import NeutralVerifierProfile, verifier_identity
from incident_platform.persistence.neutral_role_producer import OwnedNeutralRoleProducer
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile, neutral_roles


def profile_with_fixture():
    fixture, prior = full_profile()
    verifier = NeutralVerifierProfile(schema_id="neutral_verifier_profile", schema_version="1.0.0",
        implementation="neutral-common-verifier-r1", transport_version="shared-native-projections-r1",
        model=prior.model, settings=prior.settings, limits=prior.limits, timeout_ms=prior.timeout_ms)
    value = prior.model_dump(mode="json")
    value.update(schema_version="4.0.0", capability="fixed-neutral-five-role-output3-terminal-r1",
        response_contract="common-output3-roles-neutral-verifier-r1",
        roles=[freeze_role(role).model_dump(mode="json") for role in neutral_roles()],
        verifier=verifier.model_dump(mode="json"))
    value["acceptance"]["assessor"] = verifier_identity(verifier).model_dump(mode="json")
    return fixture, NeutralRoleProfile.model_validate(value)


def profile():
    return profile_with_fixture()[1]


def neutral_reply(request):
    if request.context.role != "verification":
        return reply(request)
    assert len(request.messages) == 2
    value = json.loads(request.messages[1].content)
    assert "projection" not in value and "source_resources" not in value
    judgments = [{"claim_id": item["claim_id"], "status": "uncertain", "reason": "Synthetic uncertainty.",
        "evidence_refs": item["original"]["evidence_refs"], "sop_refs": item["original"]["sop_refs"],
        "digital_twin_refs": item["original"]["digital_twin_refs"]}
        for item in json.loads(value["claim_material_json"])]
    return FakeReply(completion_text=json.dumps({"schema_id": "neutral_verifier_response",
        "schema_version": "1.0.0", "basis": value["context"]["basis"], "judgments": judgments}))


async def test_neutral_five_roles_actual_one_verifier_and_original_prefix(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=OwnedNeutralRoleProducer, reply_factory=neutral_reply)
    history = await producer.run("execution")
    assert history.completion.acceptance.outcome == "human_handoff"
    assert history.provider_calls == 6 and history.handler_calls == 1
    assert history.acceptance.context.counts.agent_call_count == 5
    assert history.completion.final_provider_calls == 6
    assert storage.state.routing_metadata.retrieval_count == 1
    assert [r.context.role for r in adapter.received].count("verification") == 1
    restored = await producer.inspect_structure("execution")
    assert restored == history and len(adapter.received) == 6


async def test_neutral_terminal_cas_keeps_original_basis_and_no_verifier_replay(monkeypatch):
    import pytest

    from incident_platform.persistence import five_role_terminal, role_tool_store, terminal_commands
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.five_role_terminal import (
        FiveRoleTerminalStore,
        NeutralRoleTerminalRequest,
        NeutralRoleTerminalStore,
    )
    from incident_platform.state.terminal import TerminalState

    producer, storage, _, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=OwnedNeutralRoleProducer, reply_factory=neutral_reply)
    history = await producer.run("execution")
    for module in (five_role_terminal, terminal_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(terminal_commands, "_current", role_tool_store._current)
    with pytest.raises(PersistenceError, match="selector differs"):
        FiveRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    commands = NeutralRoleTerminalStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    selected = NeutralRoleTerminalRequest(schema_id="role_terminal_request", schema_version="3.0.0",
        capability="owned-neutral-five-role-terminal-commit-r1", owner_id=history.execution.owner_id,
        execution_id=history.execution.execution_id, completion_sequence=len(history.events) - 1,
        completion_hash=history.last_hash)
    outcome = await commands.submit(selected)
    assert outcome.disposition == "committed" and isinstance(storage.state, TerminalState)
    assert storage.state.active_basis == history.basis
    assert storage.state.state_version == history.basis.state_version + 1
    assert history.acceptance.context.basis.state == history.basis
    assert len(storage.rows["terminal_outbox"]) == 1
    assert await commands.outcome(selected) == outcome
    assert await commands.submit(selected) == outcome
    assert len(adapter.received) == 6


def test_postgresql_profile_factory_returns_its_matching_fixture_once(monkeypatch):
    import sys

    from sop_engine_fixtures import setup

    from incident_platform.experiments.source_tool_profile import state_source_profile

    original = full_profile
    produced = []
    def factory():
        pair = original()
        produced.append(pair)
        return pair
    monkeypatch.setattr(sys.modules[__name__], "full_profile", factory)
    fixture, selected = profile_with_fixture()
    assert len(produced) == 1 and fixture is produced[0][0]
    assert selected.model == produced[0][1].model
    _, _, selection = setup(state=fixture.state)
    assert selected.source_profile == state_source_profile({"synthetic-sop": selection}, {})
    assert selected.schema_version == "4.0.0"
    assert profile().model_dump_json() == selected.model_dump_json()
