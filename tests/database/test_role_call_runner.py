"""Save and check the original role calls in PostgreSQL with scripted replies."""

import asyncio

import pytest
from output_test_data import make_test_output
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_storage_test_data import counter_delta, saved_state_bytes
from test_associations import register_record
from test_fixed_workflow import script
from test_role_history_store import Observations, build_role_settings

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import CALL_CANCELLED
from incident_platform.persistence.associations import SopResolverIdentity
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.role_calls import RoleCallRunner
from incident_platform.sop.evaluation import load_sop_evaluation_json
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state


async def prepare_model_run(store, replies=None):
    value = make_test_output()
    for raw in value.sources.records.values():
        await register_record(store, strict_json_loads(raw))
    await store.register_source("role_procedure", next(iter(value.sources.sops.values())))
    state = parse_incident_state(value.state)
    await store.register_incident(saved_state_bytes(state, "initial", None))
    sources = SourceObservationStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            value.sources.resolver_id, value.sources.source_rules
        ),
        dt_verification=None,
    )
    original = load_sop_evaluation_json(
        next(iter(value.sources.history.evaluations.values()))
    )
    receipt = await sources.observe_sop(
        "saved_role_source", "role_sop_check", original.input
    )
    view = await sources.load_verified_view(
        (receipt.receipt_id,), bind_incident_state(state), position="current"
    )
    produced = view.evaluation_reader.load(receipt.reference)
    assert produced is not None
    # Only the reply builder reads this test source index. Read
    # the original bytes from the checked source record. The test reply uses
    # those bytes without creating a second source record.
    assert load_sop_evaluation_json(produced) == receipt.artifact
    value.sources.history.evaluations[receipt.reference.evaluation_id] = produced
    for claim in (
        *value.output["assessment"]["claims"],
        *value.output["proposed_actions"],
    ):
        for citation in claim["sop_refs"]:
            citation["evaluation"] = receipt.reference.model_dump(mode="json")
    value.context_update(sop_evaluations=[receipt.reference])
    value, profile = build_role_settings(value)
    adapter = FakeInferenceAdapter(
        replies if replies is not None else [script(value)[3], script(value)[4]]
    )
    ids = iter(["saved-planning-call", "saved-verifier-call", "forbidden-third-call"])
    producer = RoleCallRunner(
        sources,
        service_id="sample-model-run-store",
        profile=profile,
        adapter=adapter,
        new_call_id=lambda: next(ids),
    )
    await producer.start(
        "active-test-execution", state.run_id, state.incident_id, "role-test-trace"
    )
    value.context_update(
        counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0}
    )
    return producer, value, adapter, receipt, state


async def test_role_and_verifier_results_are_saved_once_before_final_commit(
    store,
):
    producer, value, adapter, receipt, state = await prepare_model_run(store)
    await producer.invoke("active-test-execution", "planning")
    recorder = Observations()
    result = await producer.accept(
        "active-test-execution",
        value.context,
        source_receipt_ids=(receipt.receipt_id,),
        recorder=recorder,
    )
    assert result.acceptance.outcome == ACCEPTED_RECOMMENDATION
    assert result.acceptance.observation.context.counts.agent_call_count == 1
    assert result.final_provider_calls == len(adapter.received) == 2
    assert (
        len(recorder.values) == 1
        and result.assessment.observation.output == recorder.values[0].output
    )
    restarted = RoleCallRunner(
        producer._sources,
        service_id="sample-model-run-store",
        profile=producer._history_store.profile,
        adapter=adapter,
        new_call_id=lambda: "never-dispatched",
    )
    saved = await restarted.inspect("active-test-execution")
    assert (
        saved.completed == result
        and saved.execution.basis == bind_incident_state(state)
    )
    assert await store.current_state(state.run_id, state.incident_id) == state
    with pytest.raises(PersistenceError, match="use the saved output check") as blocked:
        await restarted.accept(
            "active-test-execution",
            value.context,
            source_receipt_ids=(receipt.receipt_id,),
            recorder=recorder,
        )
    assert blocked.value.code == "ROLE_OUTPUT_ALREADY_CHECKED"
    assert len(adapter.received) == 2
    async with store.engine.connect() as connection:
        document, checksum = (
            await connection.execute(text("SELECT document, storage_sha256 FROM role_runs"))
        ).one()
        assert strict_json_loads(document) == saved.execution.model_dump(mode="json")
        assert saved.execution.service_id == producer._history_store.service_id
        assert hash_bytes(document) == checksum
        assert (
            await connection.execute(text("SELECT count(*) FROM decision_outbox"))
        ).scalar_one() == 0


async def test_lost_reservation_commit_ack_never_redispatches_provider(
    store, monkeypatch
):
    producer, _, adapter, _, _ = await prepare_model_run(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        rows = (
            await transaction.connection.execute(
                text("SELECT count(*) FROM role_run_events")
            )
        ).scalar_one()
        await original(transaction)
        if rows == 1 and not lost:
            lost = True
            raise TimeoutError("Synthetic lost reservation acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await producer.invoke("active-test-execution", "planning")
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    assert (await producer.inspect("active-test-execution")).call_without_result is not None
    with pytest.raises(PersistenceError):
        await producer.invoke("active-test-execution", "planning")
    assert not adapter.received


async def test_cancelled_model_call_keeps_its_result_and_blocks_the_next_call(
    store,
):
    producer, _, adapter, _, _ = await prepare_model_run(store, replies=[FakeReply(hang=True)])
    task = asyncio.create_task(producer.invoke("active-test-execution", "planning"))
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    history = await producer.inspect("active-test-execution")
    assert history.results[0].status == CALL_CANCELLED and history.provider_calls == 1
    assert history.completed is None
    with pytest.raises(PersistenceError):
        await producer.invoke("active-test-execution", "planning")
    assert len(adapter.received) == 1


async def test_verifier_result_cannot_publish_after_actual_state_head_changes(store):
    producer, value, adapter, receipt, state = await prepare_model_run(store)
    await producer.invoke("active-test-execution", "planning")
    original = adapter.generate
    entered, release = asyncio.Event(), asyncio.Event()

    async def paused(request):
        entered.set()
        await release.wait()
        return await original(request)

    adapter.generate = paused
    task = asyncio.create_task(
        producer.accept(
            "active-test-execution",
            value.context,
            source_receipt_ids=(receipt.receipt_id,),
            recorder=Observations(),
        )
    )
    await entered.wait()
    delta = counter_delta(state.state_version, delta_id="concurrent-state-change")
    await store.commit_delta(
        bind_incident_state(state), delta, receipt_id="concurrent-state-receipt"
    )
    release.set()
    with pytest.raises(PersistenceError):
        await task
    history = await producer.inspect("active-test-execution")
    assert history.completed is None and history.provider_calls == 2
    assert history.acceptance.context.basis.state == bind_incident_state(state)
