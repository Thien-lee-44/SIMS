"""Check PostgreSQL state repair and compare rebuilt states after 100 restarts."""

import asyncio
import json
import os
import random
import subprocess
import sys
from dataclasses import replace
from typing import (
    Any,  # Existing heterogeneous State/Delta test data composition and fault injection.
)

import pytest
from conftest import Database
from incident_platform.common.content_hash import hash_bytes
from incident_platform.evidence.model import EvidenceKind
from incident_platform.ingestion.service import validated_evidence_identity
from incident_platform.persistence import PersistenceError, PostgresStore
from incident_platform.persistence.records import document_bytes
from incident_platform.persistence.schema import state_deltas
from incident_platform.state import (
    StateRebuilder,
    StateReplayError,
    apply_state_delta,
    parse_incident_state,
)
from incident_platform.state.binding import bind_incident_state
from incident_state_test_data import delta, initial_state, ref
from sqlalchemy import event, insert, text
from state_storage_test_data import evidence, saved_state_bytes
from test_state_transactions import count


async def committed_history(
    store: PostgresStore, *, label: str = "test", length: int = 4
) -> list[Any]:
    initial = initial_state().model_dump(mode="json")
    initial.update(run_id=f"recovery-{label}", incident_id=f"incident-{label}")
    state = parse_incident_state(initial)
    states = [state]
    await store.register_incident(saved_state_bytes(state, f"initial-{label}", None))
    for version in range(length):
        command = delta(
            version,
            [{"op": "increment_routing_counter", "counter": "retrieval"}],
            run_id=state.run_id,
            incident_id=state.incident_id,
        )
        await store.commit_delta(
            bind_incident_state(state), command, receipt_id=f"receipt-{label}-{version}"
        )
        state = apply_state_delta(state, command)
        states.append(state)
    return states


async def set_current_state_for_test(store: PostgresStore, state: Any | None, target: Any) -> None:
    async with store.engine.begin() as connection:
        if state is None:
            await connection.execute(
                text(
                    "DELETE FROM incident_heads WHERE run_id=:run AND incident_id=:incident"
                ),
                {"run": target.run_id, "incident": target.incident_id},
            )
        else:
            await connection.execute(
                text(
                    "UPDATE incident_heads SET state_version=:version WHERE run_id=:run AND incident_id=:incident"
                ),
                {
                    "version": state.state_version,
                    "run": target.run_id,
                    "incident": target.incident_id,
                },
            )


@pytest.mark.parametrize("missing", [False, True])
async def test_repair_restores_the_current_state_without_adding_history(
    store: PostgresStore, missing: bool
) -> None:
    states = await committed_history(store)
    target = bind_incident_state(states[-1])
    observed = None if missing else bind_incident_state(states[1])
    await set_current_state_for_test(store, None if missing else states[1], target)
    counts = {
        name: await count(store, name)
        for name in (
            "state_deltas",
            "state_versions",
            "commit_receipts",
            "saved_incident_states",
        )
    }
    for _ in range(2):
        restored = await store.repair_current_state(
            target, saved_state_id="initial-test", expected_current_state=observed
        )
        assert bind_incident_state(restored) == target
        assert await store.current_state(target.run_id, target.incident_id) == restored
    assert counts == {name: await count(store, name) for name in counts}


async def test_state_repair_rejects_an_old_target_or_a_changed_current_state(
    store: PostgresStore,
) -> None:
    states = await committed_history(store)
    target = bind_incident_state(states[-1])
    await set_current_state_for_test(store, states[2], target)
    with pytest.raises(PersistenceError, match="current state changed before repair"):
        await store.repair_current_state(
            target,
            saved_state_id="initial-test",
            expected_current_state=bind_incident_state(states[1]),
        )
    assert await store.current_state(target.run_id, target.incident_id) == states[2]
    with pytest.raises(PersistenceError, match="committed tip"):
        await store.repair_current_state(
            bind_incident_state(states[3]),
            saved_state_id="initial-test",
            expected_current_state=bind_incident_state(states[2]),
        )
    foreign = bind_incident_state(states[0]).model_copy(update={"run_id": "foreign"})
    with pytest.raises(PersistenceError, match="belongs to a different run or incident"):
        await store.repair_current_state(
            target, saved_state_id="initial-test", expected_current_state=foreign
        )
    assert await store.current_state(target.run_id, target.incident_id) == states[2]


@pytest.mark.parametrize(
    "fault", ["gap", "duplicate", "invalid-edge", "missing saved state"]
)
async def test_state_repair_leaves_the_current_state_unchanged_when_history_is_invalid(
    store: PostgresStore, monkeypatch: Any, fault: str
) -> None:
    states = await committed_history(store)
    target = bind_incident_state(states[-1])
    await set_current_state_for_test(store, states[0], target)
    original = await store.load_history("initial-test", target)
    if fault == "gap":
        damaged = replace(original, deltas=original.deltas[1:])
    elif fault == "duplicate":
        damaged = replace(original, deltas=(original.deltas[0], *original.deltas))
    elif fault == "invalid-edge":
        damaged = replace(
            original,
            deltas=(
                original.deltas[0].model_copy(update={"to_state_version": 3}),
                *original.deltas[1:],
            ),
        )
    else:
        damaged = replace(original, records=())

    async def faulty_history(*args: Any) -> Any:
        return damaged

    monkeypatch.setattr(store, "load_history", faulty_history)
    with pytest.raises(StateReplayError):
        await store.repair_current_state(
            target,
            saved_state_id="initial-test",
            expected_current_state=bind_incident_state(states[0]),
        )
    assert await store.current_state(target.run_id, target.incident_id) == states[0]
    assert await count(store, "state_deltas") == 4
    assert await count(store, "state_versions") == 5


async def test_concurrent_repairs_have_one_consistent_tip(store: PostgresStore) -> None:
    states = await committed_history(store)
    target, observed = bind_incident_state(states[-1]), bind_incident_state(states[0])
    await set_current_state_for_test(store, states[0], target)
    results = await asyncio.gather(
        *(
            store.repair_current_state(
                target, saved_state_id="initial-test", expected_current_state=observed
            )
            for _ in range(2)
        )
    )
    assert all(bind_incident_state(state) == target for state in results)
    assert await count(store, "state_versions") == 5


async def test_replayed_histories_match_saved_state_hashes_after_restart(
    database: Database,
) -> None:
    store = database.store
    rng = random.Random(74)
    targets = []
    total_deltas = 0
    for case in range(100):
        raw = initial_state().model_dump(mode="json")
        raw.update(
            run_id=f"random-recovery-{case}", incident_id=f"random-incident-{case}"
        )
        state = parse_incident_state(raw)
        states = [state]
        root = f"random-initial-{case}"
        positive = f"random-positive-{case}"
        length = rng.randint(3, 12)
        save_at_version = rng.randint(1, length - 1)
        await store.register_incident(saved_state_bytes(state, root, None))
        for version in range(length):
            changes: list[Any] = [
                {
                    "op": "increment_routing_counter",
                    "counter": rng.choice(("retrieval", "replan")),
                }
            ]
            references: dict[str, Any] = {
                "evidence_refs": [],
                "sop_refs": [],
                "digital_twin_refs": [],
            }
            if rng.choice((False, True)):
                accepted = evidence(
                    f"evidence-{case}-{version}",
                    run_id=state.run_id,
                    value=rng.choice((False, True)),
                    kind=EvidenceKind.WITH_SOURCE,
                )
                await store.register(
                    accepted, validated_evidence_identity(accepted.record)[1]
                )
                reference = ref(accepted.record.evidence_id, state.run_id)
                changes.append({"op": "add_evidence_ref", "evidence_ref": reference})
                references["evidence_refs"] = [reference]
            command = delta(
                version,
                changes,
                run_id=state.run_id,
                incident_id=state.incident_id,
                references=references,
                delta_id=f"random-delta-{case}-{version}",
            )
            await store.commit_delta(
                bind_incident_state(state),
                command,
                receipt_id=f"random-receipt-{case}-{version}",
            )
            state = apply_state_delta(state, command)
            states.append(state)
            if state.state_version == save_at_version:
                await store.save_state(
                    saved_state_bytes(state, positive, command.delta_id)
                )
        total_deltas += length
        target = bind_incident_state(state)
        for saved_state in (root, positive):
            view = await store.load_history(saved_state, target)
            result = StateRebuilder(view).rebuild(saved_state, target)
            assert bind_incident_state(result.state) == target
        stale = rng.choice(states[:-1])
        await set_current_state_for_test(store, stale, target)
        repaired = await store.repair_current_state(
            target,
            saved_state_id=rng.choice((root, positive)),
            expected_current_state=bind_incident_state(stale),
        )
        assert bind_incident_state(repaired) == target
        targets.append({"binding": target.model_dump(mode="json"), "saved_state_id": root})
    assert await count(store, "state_deltas") == total_deltas
    assert await count(store, "state_versions") == total_deltas + 100
    await store.close()
    child = r"""
import asyncio,json,os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.state import StateRebuilder
from incident_platform.state.binding import bind_incident_state,parse_state_binding
async def run():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],connect_args={"server_settings":{"search_path":os.environ["TEST_DB_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        for item in json.loads(os.environ["RECOVERY_TARGETS"]):
            target=parse_state_binding(item["binding"])
            state=await store.current_state(target.run_id,target.incident_id)
            assert bind_incident_state(state)==target
            view=await store.load_history(item["saved_state_id"],target)
            assert bind_incident_state(StateRebuilder(view).rebuild(item["saved_state_id"],target).state)==target
            for ref in state.evidence_refs:
                assert (await store.evidence(ref.run_id,ref.evidence_id)).record.evidence_id==ref.evidence_id
        print("100/100 restart and replay hashes matched")
    finally:
        await store.close()
asyncio.run(run())
"""
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", child],
        env={
            **os.environ,
            "TEST_DB_SCHEMA": database.schema,
            "RECOVERY_TARGETS": json.dumps(targets),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.stdout.strip() == "100/100 restart and replay hashes matched"


async def test_state_repair_and_first_delta_lock_can_finish_without_deadlock(
    store: PostgresStore,
) -> None:
    state = initial_state()
    await store.register_incident(saved_state_bytes(state, "lock-order-root", None))
    target = bind_incident_state(state)
    about_to_lock_head = asyncio.Event()

    def observe(
        connection: Any,
        cursor: Any,
        statement: str,
        parameters: Any,
        context: Any,
        executemany: bool,
    ) -> None:
        if "FROM incident_heads" in statement and "FOR UPDATE" in statement:
            about_to_lock_head.set()

    repair = None
    async with store.engine.connect() as writer:
        transaction = await writer.begin()
        await writer.execute(text("SELECT * FROM incident_heads FOR UPDATE"))
        event.listen(store.engine.sync_engine, "before_cursor_execute", observe)
        try:
            repair = asyncio.create_task(
                store.repair_current_state(
                    target, saved_state_id="lock-order-root", expected_current_state=target
                )
            )
            await asyncio.wait_for(about_to_lock_head.wait(), timeout=5)
            command = delta(
                0, [{"op": "increment_routing_counter", "counter": "retrieval"}]
            )
            raw = document_bytes(command)
            # The real immediate FK takes KEY SHARE on version zero, after the
            # the writer locks the current row and repair locks the anchor for the update.
            await asyncio.wait_for(
                writer.execute(
                    insert(state_deltas).values(
                        run_id=state.run_id,
                        incident_id=state.incident_id,
                        from_state_version=0,
                        to_state_version=1,
                        delta_id=command.delta_id,
                        document=raw,
                        storage_sha256=hash_bytes(raw),
                    )
                ),
                timeout=5,
            )
            await transaction.rollback()
            assert (
                bind_incident_state(await asyncio.wait_for(repair, timeout=5)) == target
            )
        finally:
            event.remove(store.engine.sync_engine, "before_cursor_execute", observe)
            if transaction.is_active:
                await transaction.rollback()
            if repair is not None and not repair.done():
                repair.cancel()
                await asyncio.gather(repair, return_exceptions=True)
    assert await count(store, "state_deltas") == 0
