"""Actual scripted common verifier over the shared durable-role driver (DB doubles)."""

import json

from test_fixed_role_execution import full_profile, installed, reply

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.agents.role_settings import get_role_settings
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.model import ROLE_INPUT_FIELD
from incident_platform.output.shared_verifier import (
    MODEL_WORKER_TRANSPORT,
    NeutralVerifierProfile,
    verifier_identity,
)
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.roles.fixed_roles_shared_verifier import (
    build_neutral_role_runner,
)
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralRoleProfile,
    neutral_roles,
)


def model_settings_with_test_setup():
    read_setup, prior = full_profile()
    verifier = NeutralVerifierProfile(schema_id="neutral_verifier_profile",
        implementation="check_source_claims", transport=MODEL_WORKER_TRANSPORT,
        model=prior.model, settings=prior.settings, limits=prior.limits, timeout_ms=prior.timeout_ms)
    value = prior.model_dump(mode="json")
    value.update(schema_id=RoleRecordKind.SEPARATE_VERIFIER_PROFILE,
        roles=[get_role_settings(role).model_dump(mode="json") for role in neutral_roles()],
        verifier=verifier.model_dump(mode="json"))
    value["acceptance"]["assessor"] = verifier_identity(verifier).model_dump(mode="json")
    return read_setup, NeutralRoleProfile.model_validate(value)


def profile():
    return model_settings_with_test_setup()[1]


def neutral_reply(request):
    if request.context.role != ROLE_VERIFICATION:
        return reply(request)
    assert len(request.messages) == 2
    value = json.loads(request.messages[1].content)
    assert ROLE_INPUT_FIELD not in value and "source_resources" not in value
    claim_checks = [{"claim_id": item["claim_id"], "status": CLAIM_UNCERTAIN, "reason": "Synthetic uncertainty.",
        "evidence_refs": item["original"]["evidence_refs"], "sop_refs": item["original"]["sop_refs"],
        "digital_twin_refs": item["original"]["digital_twin_refs"]}
        for item in json.loads(value["claim_material_json"])]
    return FakeReply(completion_text=json.dumps({"schema_id": "neutral_verifier_response", "basis": value["context"]["basis"], "claim_checks": claim_checks}))


async def test_neutral_five_roles_actual_one_verifier_and_original_prefix(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=build_neutral_role_runner, reply_factory=neutral_reply)
    history = await producer.run("execution")
    assert history.completion.acceptance.outcome == HUMAN_HANDOFF
    assert history.provider_calls == 6 and history.handler_calls == 1
    assert history.acceptance.context.counts.agent_call_count == 5
    assert history.completion.final_provider_calls == 6
    assert storage.state.routing_metadata.retrieval_count == 1
    assert [r.context.role for r in adapter.received].count("verification") == 1
    restored = await producer.inspect_structure("execution")
    assert restored == history and len(adapter.received) == 6


async def test_neutral_finish_cas_keeps_original_basis_and_no_verifier_replay(monkeypatch):
    import pytest

    from incident_platform.persistence.decisions import final_decision_commands
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.roles import (
        finish_fixed_role_run,
        role_tool_store,
    )
    from incident_platform.persistence.roles.finish_fixed_role_run import (
        FiveRoleFinishStore,
        NeutralRoleFinishStore,
        SeparateVerifierFinishRequest,
    )
    from incident_platform.state.final_state import IncidentDecisionState

    producer, storage, _, adapter = await installed(monkeypatch, profile=profile(),
        producer_type=build_neutral_role_runner, reply_factory=neutral_reply)
    history = await producer.run("execution")
    for module in (finish_fixed_role_run, final_decision_commands):
        monkeypatch.setattr(module, "write_transaction", role_tool_store.write_transaction)
        monkeypatch.setattr(module, "read_transaction", role_tool_store.read_transaction)
    monkeypatch.setattr(final_decision_commands, "_current", role_tool_store._current)
    with pytest.raises(PersistenceError, match="selector differs"):
        FiveRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    commands = NeutralRoleFinishStore(producer, clock=lambda: "2026-01-01T00:00:00.000000Z")
    selected = SeparateVerifierFinishRequest(schema_id=RoleRecordKind.SEPARATE_VERIFIER_FINISH_REQUEST,
        service_id=history.execution.service_id,
        execution_id=history.execution.execution_id, completion_sequence=len(history.events) - 1,
        completion_hash=history.last_hash)
    outcome = await commands.submit(selected)
    assert outcome.disposition == DECISION_COMMITTED and isinstance(storage.state, IncidentDecisionState)
    assert storage.state.active_basis == history.basis
    assert storage.state.state_version == history.basis.state_version + 1
    assert history.acceptance.context.basis.state == history.basis
    assert len(storage.rows["decision_outbox"]) == 1
    assert await commands.outcome(selected) == outcome
    assert await commands.submit(selected) == outcome
    assert len(adapter.received) == 6


def test_database_setup_creates_one_test_environment_with_matching_settings(monkeypatch):
    import sys

    from sop_evaluation_test_setup import setup

    from incident_platform.tools.source_settings import state_source_profile

    original = full_profile
    produced = []
    def factory():
        pair = original()
        produced.append(pair)
        return pair
    monkeypatch.setattr(sys.modules[__name__], "full_profile", factory)
    read_setup, selected = model_settings_with_test_setup()
    assert len(produced) == 1 and read_setup is produced[0][0]
    assert selected.model == produced[0][1].model
    _, _, selection = setup(state=read_setup.state)
    assert selected.source_profile == state_source_profile({"synthetic-sop": selection}, {})
    assert selected.schema_id == RoleRecordKind.SEPARATE_VERIFIER_PROFILE
    assert profile().model_dump_json() == selected.model_dump_json()
