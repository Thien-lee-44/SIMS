"""Check role admission and atomic response writes in PostgreSQL."""

import json
from copy import deepcopy
from itertools import count

import pytest
from output_test_data import make_test_output
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_storage_test_data import saved_state_bytes
from test_associations import register_record
from test_fixed_workflow import response
from test_role_sessions import episode_profile, hypothesis

from incident_platform.agents.responses import RoleProposal
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.state_session import role_actor
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.persistence.associations import SopResolverIdentity
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.role_episode_producer import RoleEpisodeRunner
from incident_platform.persistence.tool_commands import source_changes
from incident_platform.sop.evaluation import load_sop_evaluation_json
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.loader import parse_incident_state


async def installed(store, replies):
    value, profile = episode_profile()
    for raw in value.sources.records.values():
        await register_record(store, strict_json_loads(raw))
    await store.register_source("episode-sop", next(iter(value.sources.sops.values())))
    state = parse_incident_state(value.state)
    await store.register_incident(saved_state_bytes(state, "episode-initial", None))
    sources = SourceObservationStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            value.sources.resolver_id, value.sources.source_rules
        ),
        dt_verification=None,
    )
    adapter = FakeInferenceAdapter(replies)
    sequence = count()
    producer = RoleEpisodeRunner(
        sources,
        service_id="episode-store",
        profile=profile,
        adapter=adapter,
        new_call_id=lambda: "call-" + str(next(sequence)),
        clock=lambda: "2026-01-01T00:00:00.000000Z",
    )
    await producer.start("execution", state.run_id, state.incident_id, "trace")
    return producer, sources, value, adapter, state


@pytest.mark.parametrize("valid", [True, False])
async def test_original_multi_delta_response_is_atomic_without_rebase(store, valid):
    value = make_test_output()
    first = hypothesis(value, "one")
    later = deepcopy(value)
    if valid:
        later.state["state_version"] += 1
    second = hypothesis(later, "two")
    replies = [
        FakeReply(
            completion_text=json.dumps(
                response(
                    0,
                    value,
                    proposals=[
                        first.model_dump(mode="json"),
                        second.model_dump(mode="json"),
                    ],
                )
            )
        )
    ]
    producer, _, _, adapter, initial = await installed(store, replies)
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    if not valid:
        with pytest.raises(PersistenceError):
            await producer.consume("execution", result.call_id, "consume")
        assert await store.current_state(initial.run_id, initial.incident_id) == initial
        async with store.engine.connect() as connection:
            assert (
                await connection.execute(text("SELECT count(*) FROM state_deltas"))
            ).scalar_one() == 0
        return
    history = await producer.consume("execution", result.call_id, "consume")
    assert history.basis.state_version == initial.state_version + 2
    assert await producer.consume("execution", result.call_id, "consume") == history
    assert tuple(
        [
            (await store.receipt(r)).delta
            for r in history.consumption.proposal_receipt_ids
        ]
    ) == (first.delta, second.delta)
    assert len(adapter.received) == 1


@pytest.mark.parametrize("stale_second", [False, True])
async def test_scope_proposed_after_admission_counts_one_role_step(
    store, stale_second
):
    value = make_test_output()
    replies = [
        FakeReply(completion_text=json.dumps(response(i, value))) for i in range(2)
    ]
    # The retrieval response is prepared only after the actual new State and source receipt exist.
    producer, sources, value, adapter, initial = await installed(store, replies)
    for ordinal in range(2):
        await producer.admit_next("execution")
        result = await producer.invoke("execution", source_receipt_ids=())
        await producer.consume("execution", result.call_id, "consume-" + str(ordinal))
    admitted = await producer.admit_next("execution")
    current = await store.current_state(initial.run_id, initial.incident_id)
    assert (
        current.routing_metadata.retrieval_count == 1
        and current.state_version == initial.state_version + 1
    )
    original = load_sop_evaluation_json(
        next(iter(value.sources.history.evaluations.values()))
    )
    produced = await sources.observe_sop(
        "updated_map_source",
        "updated_procedure_check",
        original.input.model_copy(update={"state": bind_incident_state(current)}),
    )
    changes = source_changes(current, produced.artifact, "sop_applicability")
    assert changes
    delta = StateDelta.model_validate(
        {
            "schema_id": "state_delta",
            "delta_id": "source-proposal",
            "run_id": current.run_id,
            "incident_id": current.incident_id,
            "from_state_version": current.state_version,
            "to_state_version": current.state_version + 1,
            "actor": role_actor(ROLE_SET[2]),
            "cause": "Test input for the evidence review role.",
            "created_at": "2026-01-01T00:00:00.000000Z",
            "change_rule": "update_open_incident",
            "references": {
                "evidence_refs": [],
                "sop_refs": [],
                "digital_twin_refs": [],
            },
            "changes": changes,
        }
    )
    proposal = RoleProposal(
        delta=delta,
        gate={"kind": "sop_applicability", "evaluation": produced.reference},
    )
    proposals = [proposal.model_dump(mode="json")]
    if stale_second:
        second = deepcopy(proposals[0])
        second["delta"].update(
            delta_id="second-source-proposal",
            from_state_version=current.state_version + 1,
            to_state_version=current.state_version + 2,
        )
        proposals.append(second)
    document = response(
        2, value, basis=admitted.basis.model_dump(mode="json"), proposals=proposals
    )
    # Replace only the installed scripted test adapter; keep the same provider identity.
    next_adapter = FakeInferenceAdapter(
        [FakeReply(completion_text=json.dumps(document))]
    )
    producer._adapter = next_adapter
    result = await producer.invoke(
        "execution", source_receipt_ids=(produced.receipt_id,)
    )
    if stale_second:
        from incident_platform.state.transition import StateTransitionError

        with pytest.raises(StateTransitionError):
            await producer.consume("execution", result.call_id, "consume-source")
        assert await store.current_state(initial.run_id, initial.incident_id) == current
        async with store.engine.connect() as connection:
            assert (
                await connection.execute(text("SELECT count(*) FROM state_deltas"))
            ).scalar_one() == 1
            assert (
                await connection.execute(
                    text("SELECT count(*) FROM accepted_delta_artifacts")
                )
            ).scalar_one() == 0
        return
    history = await producer.consume("execution", result.call_id, "consume-source")
    final = await store.current_state(initial.run_id, initial.incident_id)
    assert (
        final.routing_metadata.retrieval_count == 1
        and final.state_version == initial.state_version + 2
    )
    accepted = await store.accepted_artifact(
        history.consumption.proposal_receipt_ids[0]
    )
    assert accepted.artifact == produced.artifact and accepted.receipt.delta == delta
    assert (await producer.inspect("execution")).basis == history.basis
    assert len(adapter.received) + len(next_adapter.received) == 3


@pytest.mark.parametrize("phase", ["reservation", "observation", "consumption"])
async def test_unknown_commit_recovers_saved_progress_without_another_model_call(
    store, monkeypatch, phase
):
    value = make_test_output()
    selected = hypothesis(value)
    producer, _, _, adapter, initial = await installed(
        store,
        [
            FakeReply(
                completion_text=json.dumps(
                    response(0, value, proposals=[selected.model_dump(mode="json")])
                )
            )
        ],
    )
    await producer.admit_next("execution")
    if phase == "consumption":
        result = await producer.invoke("execution", source_receipt_ids=())
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        count = (
            await transaction.connection.execute(
                text("SELECT count(*) FROM role_episode_events")
            )
        ).scalar_one()
        await original(transaction)
        if not lost and (phase != "observation" or count == 3):
            lost = True
            raise TimeoutError("Synthetic lost acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        if phase in {"reservation", "observation"}:
            await producer.invoke("execution", source_receipt_ids=())
        else:
            await producer.consume("execution", result.call_id, "consume")
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    history = await producer.inspect("execution")
    if phase == "reservation":
        assert history.reservation is not None and not adapter.received
        with pytest.raises(PersistenceError):
            await producer.invoke("execution", source_receipt_ids=())
    elif phase == "observation":
        assert (
            history.result is not None and history.result.result.status == CALL_COMPLETED
        )
        completed = await producer.consume(
            "execution", history.result.result.call_id, "consume"
        )
        assert (
            completed.basis.state_version == initial.state_version + 1
            and len(adapter.received) == 1
        )
    else:
        assert await producer.consume("execution", result.call_id, "consume") == history
        assert history.basis.state_version == initial.state_version + 1
        assert len(adapter.received) == 1
