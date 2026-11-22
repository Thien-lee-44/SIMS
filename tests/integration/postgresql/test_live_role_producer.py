"""Real PostgreSQL ownership definitions; scripted adapters are not model-quality evidence."""

import asyncio

import pytest
from full_output_fixtures import fixture
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.persistence.associations import SopResolverIdentity
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.role_live_execution import OwnedRoleProducer
from incident_platform.sop.evaluation import load_sop_evaluation_json
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state
from persistence_fixtures import counter_delta, snapshot_bytes
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_associations import register_record
from test_fixed_workflow import script
from test_owned_role_execution import Observations, owned_profile


async def live_case(store, replies=None):
    value = fixture()
    for raw in value.sources.records.values():
        await register_record(store, strict_json_loads(raw))
    await store.retain_source("owned-role-sop", next(iter(value.sources.sops.values())))
    state = parse_incident_state(value.state)
    await store.register_incident(snapshot_bytes(state, "initial", None))
    sources = SourceObservationStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            value.sources.resolver_id, value.sources.resolver_rules_version
        ),
        dt_verification=None,
    )
    original = load_sop_evaluation_json(
        next(iter(value.sources.history.evaluations.values()))
    )
    receipt = await sources.observe_sop(
        "owned-role-source", "owned-role-evaluation", original.input
    )
    view = await sources.load_verified_view(
        (receipt.receipt_id,), bind_incident_state(state), position="current"
    )
    produced = view.evaluation_owner.load(receipt.reference)
    assert produced is not None
    # Only the scripted reply builder needs this test-local source index. Read
    # exact bytes from the independently verified production owner; this does
    # not append/promote an evaluation into the application's canonical history.
    assert load_sop_evaluation_json(produced) == receipt.artifact
    value.sources.history.evaluations[receipt.reference.evaluation_id] = produced
    for claim in (
        *value.output["assessment"]["claims"],
        *value.output["proposed_actions"],
    ):
        for citation in claim["sop_refs"]:
            citation["evaluation"] = receipt.reference.model_dump(mode="json")
    value.context_update(sop_evaluations=[receipt.reference])
    value, profile = owned_profile(value)
    adapter = FakeInferenceAdapter(
        replies if replies is not None else [script(value)[3], script(value)[4]]
    )
    ids = iter(["owned-planning-call", "owned-verifier-call", "forbidden-third-call"])
    producer = OwnedRoleProducer(
        sources,
        owner_id="synthetic-live-owner",
        profile=profile,
        adapter=adapter,
        new_call_id=lambda: next(ids),
    )
    await producer.start(
        "live-execution", state.run_id, state.incident_id, "live-trace"
    )
    value.context_update(
        counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0}
    )
    return producer, value, adapter, receipt, state


async def test_live_owned_prefix_and_verifier_tail_commit_once_without_terminal_state(
    store,
):
    producer, value, adapter, receipt, state = await live_case(store)
    await producer.invoke("live-execution", "planning")
    recorder = Observations()
    result = await producer.accept(
        "live-execution",
        value.context,
        source_receipt_ids=(receipt.receipt_id,),
        recorder=recorder,
    )
    assert result.acceptance.outcome == "accepted_recommendation"
    assert result.acceptance.observation.context.counts.agent_call_count == 1
    assert result.final_provider_calls == len(adapter.received) == 2
    assert (
        len(recorder.values) == 1
        and result.assessment.observation.output == recorder.values[0].output
    )
    restarted = OwnedRoleProducer(
        producer._sources,
        owner_id="synthetic-live-owner",
        profile=producer._journal.profile,
        adapter=adapter,
        new_call_id=lambda: "never-dispatched",
    )
    retained = await restarted.inspect("live-execution")
    assert (
        retained.completed == result
        and retained.execution.basis == bind_incident_state(state)
    )
    assert await store.current_state(state.run_id, state.incident_id) == state
    with pytest.raises(PersistenceError, match="never reassess"):
        await restarted.accept(
            "live-execution",
            value.context,
            source_receipt_ids=(receipt.receipt_id,),
            recorder=recorder,
        )
    assert len(adapter.received) == 2
    async with store.engine.connect() as connection:
        assert (
            await connection.execute(text("SELECT count(*) FROM terminal_outbox"))
        ).scalar_one() == 0


async def test_lost_reservation_commit_ack_never_redispatches_provider(
    store, monkeypatch
):
    producer, _, adapter, _, _ = await live_case(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        rows = (
            await transaction.connection.execute(
                text("SELECT count(*) FROM owned_role_events")
            )
        ).scalar_one()
        await original(transaction)
        if rows == 1 and not lost:
            lost = True
            raise TimeoutError("Synthetic lost reservation acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await producer.invoke("live-execution", "planning")
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    assert (await producer.inspect("live-execution")).pending is not None
    with pytest.raises(PersistenceError):
        await producer.invoke("live-execution", "planning")
    assert not adapter.received


async def test_cancelled_live_call_retains_original_result_and_blocks_continuation(
    store,
):
    producer, _, adapter, _, _ = await live_case(store, replies=[FakeReply(hang=True)])
    task = asyncio.create_task(producer.invoke("live-execution", "planning"))
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    history = await producer.inspect("live-execution")
    assert history.results[0].status == "cancelled" and history.provider_calls == 1
    assert history.completed is None
    with pytest.raises(PersistenceError):
        await producer.invoke("live-execution", "planning")
    assert len(adapter.received) == 1


async def test_verifier_result_cannot_publish_after_actual_state_head_changes(store):
    producer, value, adapter, receipt, state = await live_case(store)
    await producer.invoke("live-execution", "planning")
    original = adapter.generate
    entered, release = asyncio.Event(), asyncio.Event()

    async def paused(request):
        entered.set()
        await release.wait()
        return await original(request)

    adapter.generate = paused
    task = asyncio.create_task(
        producer.accept(
            "live-execution",
            value.context,
            source_receipt_ids=(receipt.receipt_id,),
            recorder=Observations(),
        )
    )
    await entered.wait()
    delta = counter_delta(state.state_version, delta_id="concurrent-live-change")
    await store.commit_delta(
        bind_incident_state(state), delta, receipt_id="concurrent-live-receipt"
    )
    release.set()
    with pytest.raises(PersistenceError):
        await task
    history = await producer.inspect("live-execution")
    assert history.completed is None and history.provider_calls == 2
    assert history.acceptance.context.basis.state == bind_incident_state(state)
