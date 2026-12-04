"""Check migrations, concurrent writes, rollback and restart on PostgreSQL."""

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace

import httpx
import pytest
from conftest import Database, change_schema
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.errors import RUN_ID_MISMATCH
from incident_platform.evidence.model import EvidenceKind
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    validated_evidence_identity,
)
from incident_platform.ingestion.submission_format import (
    EVIDENCE_SUBMISSIONS_PATH,
    evidence_submission_document,
)
from incident_platform.main import create_app
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    PostgresStore,
    StateCommitReceipt,
)
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    INCIDENT_NOT_REGISTERED,
    STORAGE_INTEGRITY_MISMATCH,
)
from incident_platform.persistence.records import document_bytes
from incident_platform.persistence.schema import (
    IMMUTABLE_TABLES,
    metadata,
    role_episode_executions,
    saved_artifacts,
    state_deltas,
    state_versions,
)
from incident_platform.persistence.transaction import (
    read_transaction,
    write_transaction,
)
from incident_platform.sop.definition_io import parse_sop_definition
from incident_platform.state import (
    StateRebuilder,
    StateVersionConflictError,
    hash_incident_state,
)
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.change_error_codes import DUPLICATE_DELTA_ID
from incident_state_test_data import INCIDENT_ID, RUN_ID, delta, initial_state, ref
from sop_definition_test_data import synthetic_sop_document
from sqlalchemy import delete, event, func, insert, select, text, update
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_storage_test_data import counter_delta, evidence, saved_state_bytes


async def initialize(store: PostgresStore) -> None:
    await store.register_incident(saved_state_bytes(initial_state(), "initial", None))


async def count(store: PostgresStore, table: str) -> int:
    async with store.engine.connect() as connection:
        return int(
            (
                await connection.execute(
                    select(func.count()).select_from(metadata.tables[table])
                )
            ).scalar_one()
        )


async def test_database_setup_can_remove_empty_tables_and_stops_when_data_exists(
    database: Database,
) -> None:
    async with database.store.engine.begin() as connection:
        await connection.run_sync(change_schema, remove=True)
        assert await connection.scalar(text("SELECT to_regclass('role_runs')")) is None
        await connection.run_sync(change_schema)
        assert await connection.scalar(text("SELECT to_regclass('role_runs')::text")) == "role_runs"
        assert await connection.scalar(text("SELECT to_regclass('role_run_events')::text")) == "role_run_events"

    await initialize(database.store)
    with pytest.raises(DBAPIError, match="The incident store still contains saved data"):
        async with database.store.engine.begin() as connection:
            await connection.run_sync(change_schema, remove=True)
    assert await count(database.store, "state_versions") == 1


async def test_building_readings_upgrade_keeps_incident_and_report(store: PostgresStore) -> None:
    async with store.engine.begin() as connection:
        await connection.run_sync(change_schema, remove=True, revision="create_incident_store")
        assert await connection.scalar(text("SELECT to_regclass('building_observations')")) is None

    await initialize(store)
    accepted = evidence("room_report", kind=EvidenceKind.WITH_SOURCE)
    await store.register(accepted, validated_evidence_identity(accepted.record)[1])
    incident = await store.current_state(RUN_ID, INCIDENT_ID)
    saved_report = await store.evidence(RUN_ID, accepted.record.evidence_id)
    assert incident is not None and saved_report is not None

    async with store.engine.begin() as connection:
        await connection.run_sync(change_schema)
        assert await connection.scalar(text("SELECT count(*) FROM building_observations")) == 0

    assert await store.current_state(RUN_ID, INCIDENT_ID) == incident
    assert await store.evidence(RUN_ID, accepted.record.evidence_id) == saved_report


async def test_rebuilding_from_the_start_or_a_saved_state_reaches_the_same_state(
    store: PostgresStore,
) -> None:
    await initialize(store)
    await initialize(store)
    state = initial_state()
    for version in range(5):
        change = counter_delta(version)
        receipt = await store.commit_delta(
            bind_incident_state(state), change, receipt_id=f"receipt-{version}"
        )
        state = await store.state_at(receipt.after)
        assert (await store.receipt(receipt.receipt_id)) == receipt
        if version == 2:
            await store.save_state(
                saved_state_bytes(state, "positive", change.delta_id)
            )
    target = bind_incident_state(state)
    for root in ("initial", "positive"):
        view = await store.load_history(root, target)
        reconstructed = StateRebuilder(view).rebuild(root, target)
        assert reconstructed.state == state
        assert hash_incident_state(reconstructed.state).value == target.state_hash.value
    assert await store.current_state(RUN_ID, INCIDENT_ID) == state
    assert await count(store, "state_deltas") == 5
    assert await count(store, "state_versions") == 6
    assert await store.receipt("absent") is None
    assert await store.current_state("other-run", INCIDENT_ID) is None


async def test_two_writers_race_and_only_one_can_use_the_current_version(
    store: PostgresStore,
) -> None:
    await initialize(store)
    expected = bind_incident_state(initial_state())
    results = await asyncio.gather(
        *(
            store.commit_delta(
                expected,
                counter_delta(0, delta_id=f"competing-{index}"),
                receipt_id=f"receipt-{index}",
            )
            for index in range(2)
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(value, StateCommitReceipt) for value in results) == 1
    stale = [value for value in results if isinstance(value, StateVersionConflictError)]
    assert len(stale) == 1 and stale[0].current_state_version == 1
    assert (
        await count(store, "state_deltas") == await count(store, "commit_receipts") == 1
    )
    assert await count(store, "state_versions") == 2


async def test_retry_after_newer_writes_returns_its_original_write_record(
    store: PostgresStore,
) -> None:
    await initialize(store)
    before = bind_incident_state(initial_state())
    change = counter_delta(0)
    first = await store.commit_delta(before, change, receipt_id="first")
    await store.commit_delta(first.after, counter_delta(1), receipt_id="second")
    assert await store.commit_delta(before, change, receipt_id="first") == first
    with pytest.raises(PersistenceError) as duplicate:
        await store.commit_delta(before, change, receipt_id="another")
    assert duplicate.value.code == DUPLICATE_DELTA_ID
    with pytest.raises(PersistenceError) as conflict:
        await store.commit_delta(
            before, counter_delta(0, delta_id="different"), receipt_id="first"
        )
    assert conflict.value.code == "RECEIPT_ID_CONFLICT"
    assert await count(store, "state_deltas") == 2


async def test_expected_hash_and_scope_are_independently_checked(
    store: PostgresStore,
) -> None:
    await initialize(store)
    before = bind_incident_state(initial_state())
    wrong = before.model_copy(
        update={"state_hash": before.state_hash.model_copy(update={"value": "0" * 64})}
    )
    with pytest.raises(PersistenceError, match="binding differs"):
        await store.commit_delta(wrong, counter_delta(0), receipt_id="bad-hash")
    with pytest.raises(PersistenceError, match="scope/version"):
        await store.commit_delta(
            before.model_copy(update={"run_id": "another-run"}),
            counter_delta(0),
            receipt_id="bad-run",
        )
    assert await count(store, "state_deltas") == 0


async def test_missing_stored_evidence_rolls_back_the_delta_and_state_version(
    store: PostgresStore,
) -> None:
    await initialize(store)
    change = delta(0, [{"op": "add_evidence_ref", "evidence_ref": ref("unsaved_report")}])
    with pytest.raises(PersistenceError) as rejection:
        await store.commit_delta(
            bind_incident_state(initial_state()), change, receipt_id="rollback"
        )
    assert rejection.value.code == "PERSISTENCE_CONSTRAINT_REJECTED"
    assert (
        await count(store, "state_deltas") == await count(store, "commit_receipts") == 0
    )
    assert await count(store, "state_versions") == 1
    assert await store.current_state(RUN_ID, INCIDENT_ID) == initial_state()


async def test_error_after_updating_current_state_rolls_back_every_write(
    store: PostgresStore,
) -> None:
    await initialize(store)

    def fail_receipt(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        many: bool,
    ) -> None:
        if statement.startswith("INSERT INTO commit_receipts"):
            raise RuntimeError("synthetic precommit failure")

    event.listen(store.engine.sync_engine, "before_cursor_execute", fail_receipt)
    try:
        with pytest.raises(RuntimeError, match="synthetic precommit"):
            await store.commit_delta(
                bind_incident_state(initial_state()),
                counter_delta(0),
                receipt_id="rollback",
            )
    finally:
        event.remove(store.engine.sync_engine, "before_cursor_execute", fail_receipt)
    assert await count(store, "state_deltas") == 0
    assert await store.current_state(RUN_ID, INCIDENT_ID) == initial_state()


@pytest.mark.parametrize("cancellation", [False, True])
async def test_committed_state_is_read_after_lost_reply_without_retry(
    store: PostgresStore, monkeypatch: pytest.MonkeyPatch, cancellation: bool
) -> None:
    await initialize(store)
    original = AsyncTransaction.commit
    failure = (
        asyncio.CancelledError()
        if cancellation
        else SQLAlchemyError("synthetic lost acknowledgement")
    )

    async def commit_then_lose_ack(transaction: AsyncTransaction) -> None:
        await original(transaction)
        raise failure

    # Commit to PostgreSQL, then simulate losing the reply.
    with monkeypatch.context() as patch:
        patch.setattr(AsyncTransaction, "commit", commit_then_lose_ack)
        with pytest.raises(
            asyncio.CancelledError if cancellation else CommitOutcomeUnknown
        ) as caught:
            await store.commit_delta(
                bind_incident_state(initial_state()),
                counter_delta(0),
                receipt_id="ambiguous",
            )
    if cancellation:
        assert caught.value is failure
        assert failure.__notes__ == [COMMIT_OUTCOME_UNKNOWN]
    receipt = await store.receipt("ambiguous")
    assert receipt is not None and receipt.after.state_version == 1
    assert await count(store, "state_deltas") == 1


@pytest.mark.parametrize("kind", list(EvidenceKind))
async def test_concurrent_evidence_submissions_accept_one_record_per_run(
    store: PostgresStore, kind: EvidenceKind
) -> None:
    accepted = evidence("synthetic-evidence", kind=kind)
    _, identity = validated_evidence_identity(accepted.record)
    outcomes = await asyncio.gather(
        *(store.register(accepted, identity) for _ in range(8))
    )
    assert [item.status for item in outcomes].count("accepted") == 1
    assert [item.status for item in outcomes].count("duplicate") == 7
    assert (
        await store.evidence(RUN_ID, accepted.record.evidence_id)
        == outcomes[0].saved
    )
    other = evidence(
        accepted.record.evidence_id, run_id="other-run", value=False, kind=kind
    )
    assert (
        await store.register(other, validated_evidence_identity(other.record)[1])
    ).status == "accepted"
    conflict = evidence(accepted.record.evidence_id, value=False, kind=kind)
    assert (
        await store.register(conflict, validated_evidence_identity(conflict.record)[1])
    ).status == "conflict"
    later = accepted.record.model_copy(
        update={"received_at": "2026-10-24T09:30:00.000000Z"}
    )
    assert (
        await store.register(replace(accepted, record=later), identity)
    ).status == "duplicate"
    assert (
        await store.evidence(RUN_ID, accepted.record.evidence_id)
    ).record.received_at == "2026-10-24T09:01:00.000000Z"
    with pytest.raises(PersistenceError) as rejected:
        await store.register(accepted, "forged")
    assert rejected.value.code == "EVIDENCE_IDENTITY_MISMATCH"
    assert await store.evidence(RUN_ID, "absent") is None


async def test_http_ingestion_saves_evidence_without_changing_state(
    store: PostgresStore,
) -> None:
    accepted = evidence("http-evidence")
    app = create_app(EvidenceIngestionService(store).ingest, enable_scenario_ingestion=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        request = evidence_submission_document(accepted.record, accepted.delivery)
        assert (
            await client.post(EVIDENCE_SUBMISSIONS_PATH, json=request)
        ).status_code == 201
        assert (
            await client.post(EVIDENCE_SUBMISSIONS_PATH, json=request)
        ).status_code == 200
    assert await store.evidence(RUN_ID, "http-evidence") is not None
    assert await store.current_state(RUN_ID, INCIDENT_ID) is None


async def test_saved_evidence_keeps_its_source_link(store: PostgresStore) -> None:
    await initialize(store)
    accepted = evidence("synthetic-evidence")
    await store.register(accepted, validated_evidence_identity(accepted.record)[1])
    change = delta(
        0,
        [{"op": "add_evidence_ref", "evidence_ref": ref(accepted.record.evidence_id)}],
    )
    receipt = await store.commit_delta(
        bind_incident_state(initial_state()), change, receipt_id="with-evidence"
    )
    assert (await store.state_at(receipt.after)).evidence_refs[
        0
    ].evidence_id == accepted.record.evidence_id
    assert await count(store, "state_evidence_refs") == 1


@pytest.mark.parametrize("table_name", IMMUTABLE_TABLES)
@pytest.mark.parametrize("operation", ["update", "delete", "truncate"])
async def test_database_rejects_history_mutation_even_for_empty_tables(
    store: PostgresStore, table_name: str, operation: str
) -> None:
    table = metadata.tables[table_name]
    first_column = next(iter(table.columns))
    statement = (
        update(table).values({first_column.name: first_column})
        if operation == "update"
        else delete(table)
        if operation == "delete"
        else text(f"TRUNCATE TABLE {table_name} CASCADE")
    )
    with pytest.raises(DBAPIError) as caught:
        async with store.engine.begin() as connection:
            await connection.execute(statement)
    assert getattr(caught.value.orig, "sqlstate", None) == "55000"


@pytest.mark.parametrize("orphan", ["delta", "version"])
async def test_deferred_constraints_reject_either_half_of_an_orphan_transition(
    store: PostgresStore, orphan: str
) -> None:
    await initialize(store)
    raw = document_bytes(counter_delta(0))
    with pytest.raises(PersistenceError) as caught:
        async with write_transaction(store.engine) as connection:
            if orphan == "delta":
                await connection.execute(
                    insert(state_deltas).values(
                        run_id=RUN_ID,
                        incident_id=INCIDENT_ID,
                        to_state_version=1,
                        from_state_version=0,
                        delta_id="first-state-change",
                        document=raw,
                        storage_sha256=hash_bytes(raw),
                    )
                )
            else:
                await connection.execute(
                    insert(state_versions).values(
                        run_id=RUN_ID,
                        incident_id=INCIDENT_ID,
                        state_version=1,
                        producing_delta_id="missing",
                        state_hash="0" * 64,
                        document=raw,
                        storage_sha256=hash_bytes(raw),
                    )
                )
    assert caught.value.code == "PERSISTENCE_CONSTRAINT_REJECTED"
    assert await count(store, "state_versions") == 1
    assert await count(store, "state_deltas") == 0


async def test_saving_a_recovery_state_requires_its_committed_delta_and_checkpoint(
    store: PostgresStore,
) -> None:
    await initialize(store)
    root = initial_state()
    receipt = await store.commit_delta(
        bind_incident_state(root), counter_delta(0), receipt_id="one"
    )
    state = await store.state_at(receipt.after)
    with pytest.raises(PersistenceError, match="producing Delta"):
        await store.save_state(saved_state_bytes(state, "bad", "not-producing"))
    await store.save_state(
        saved_state_bytes(state, "positive", receipt.delta.delta_id)
    )
    saved = json.loads(saved_state_bytes(state, "positive", receipt.delta.delta_id))
    saved["saved_at"] = "2026-10-25T10:00:00Z"
    with pytest.raises(PersistenceError, match="already names a different saved state"):
        await store.save_state(json.dumps(saved).encode())
    with pytest.raises(PersistenceError, match="version zero"):
        await store.register_incident(
            saved_state_bytes(state, "another", receipt.delta.delta_id)
        )
    forged = root.model_copy(
        update={
            "hypotheses": (
                root.hypotheses[0].model_copy(
                    update={"statement": "A different synthetic initial claim"}
                ),
            )
        }
    )
    with pytest.raises(PersistenceError, match="another committed initial"):
        await store.register_incident(saved_state_bytes(forged, "forged", None))
    assert await count(store, "saved_incident_states") == 2
    assert (await store.load_history("absent", receipt.after)).records == ()


async def test_saving_original_bytes_grants_no_source_access(
    store: PostgresStore,
) -> None:
    sop = synthetic_sop_document()
    raw = json.dumps(sop, indent=3).encode()
    saved = await store.save_artifact("inspection", raw)
    assert saved.document == raw
    assert await store.artifact("inspection") == saved
    assert await store.artifact("absent") is None
    assert await count(store, "source_versions") == 0
    assert not hasattr(store, "history_for")
    await store.register_source("controlled", raw)
    assert await count(store, "source_versions") == 1
    modified = {**sop, "title": "A different meaning under the same source version"}
    with pytest.raises(PersistenceError, match="another saved meaning"):
        await store.register_source("conflicting-source", json.dumps(modified).encode())
    assert await store.artifact("conflicting-source") is None
    with pytest.raises(PersistenceError, match="another saved record"):
        await store.save_artifact("inspection", json.dumps(modified).encode())
    parsed = parse_sop_definition(sop)
    change = delta(
        0,
        [
            {
                "op": "set_sop_applicability",
                "sop_applicability": {
                    "sop_id": parsed.sop_id,
                    "step_set": parsed.step_set,
                    "step_id": parsed.steps[0].step_id,
                    "applicability": "unknown",
                    "reason": "Synthetic source link only.",
                },
            }
        ],
    )
    await initialize(store)
    await store.commit_delta(
        bind_incident_state(initial_state()), change, receipt_id="source-linked"
    )
    assert await count(store, "state_source_refs") == 1


async def test_separate_application_process_reads_committed_history_and_evidence(
    database: Database,
) -> None:
    store = database.store
    await initialize(store)
    accepted = evidence("restart-evidence", kind=EvidenceKind.WITH_SOURCE)
    await store.register(accepted, validated_evidence_identity(accepted.record)[1])
    receipt = await store.commit_delta(
        bind_incident_state(initial_state()),
        counter_delta(0),
        receipt_id="restart-receipt",
    )
    await store.close()
    child = r"""
import asyncio, json, os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.state import StateRebuilder, hash_incident_state
from incident_platform.state.binding import bind_incident_state
async def run():
    engine = create_async_engine(os.environ["TEST_DATABASE_URL"], connect_args={"server_settings": {"search_path": os.environ["TEST_DB_SCHEMA"]}})
    store = PostgresStore(engine)
    try:
        state = await store.current_state(os.environ["TEST_RUN"], os.environ["TEST_INCIDENT"])
        receipt = await store.receipt("restart-receipt")
        evidence = await store.evidence(os.environ["TEST_RUN"], "restart-evidence")
        view = await store.load_history("initial", bind_incident_state(state))
        replay = StateRebuilder(view).rebuild("initial", bind_incident_state(state))
        print(json.dumps({"hash": hash_incident_state(replay.state).value, "receipt": receipt.receipt_id, "evidence_kind": evidence.record.schema_id}))
    finally:
        await store.close()
asyncio.run(run())
"""
    environment = {
        **os.environ,
        "TEST_DB_SCHEMA": database.schema,
        "TEST_RUN": RUN_ID,
        "TEST_INCIDENT": INCIDENT_ID,
    }
    # A separate interpreter has no access to the previous connection pool/memory.
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", child],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == {
        "hash": receipt.after.state_hash.value,
        "receipt": "restart-receipt",
        "evidence_kind": EvidenceKind.WITH_SOURCE,
    }


async def test_repeatable_read_view_does_not_mix_versions_during_another_commit(
    store: PostgresStore,
) -> None:
    await initialize(store)
    async with read_transaction(store.engine) as reader:
        query = text("SELECT state_version FROM incident_heads")
        assert (await reader.execute(query)).scalar_one() == 0
        committed = await store.commit_delta(
            bind_incident_state(initial_state()),
            counter_delta(0),
            receipt_id="concurrent-read",
        )
        assert (await reader.execute(query)).scalar_one() == 0
    assert (
        await store.current_state(RUN_ID, INCIDENT_ID)
    ).state_version == committed.after.state_version
    with pytest.raises(PersistenceError, match="committed storage is unavailable"):
        async with read_transaction(store.engine) as reader:
            await reader.execute(
                text("UPDATE incident_heads SET state_version = state_version")
            )


async def test_concurrent_initial_registration_never_creates_duplicate_roots(
    store: PostgresStore,
) -> None:
    outcomes = await asyncio.gather(
        *(
            store.register_incident(saved_state_bytes(initial_state(), "initial", None))
            for _ in range(4)
        )
    )
    assert all(binding == bind_incident_state(initial_state()) for binding in outcomes)
    assert (
        await count(store, "state_versions")
        == await count(store, "saved_incident_states")
        == 1
    )


async def test_controlled_source_lookup_is_exact_and_generic_retention_does_not_register_it(
    store: PostgresStore,
) -> None:
    raw = json.dumps(synthetic_sop_document()).encode()
    await store.save_artifact("unregistered_source", raw)
    assert await store.source("sop_definition", "synthetic-sop", "sample_steps") is None
    registered_source = await store.register_source("registered_source", raw)
    assert registered_source.document == raw
    assert (
        await store.source("sop_definition", "synthetic-sop", "sample_steps")
        == registered_source
    )
    assert (
        await store.source("sop_definition", "synthetic-sop", "another-version") is None
    )
    with pytest.raises(PersistenceError) as failure:
        await store.source("sop_evaluation", "example", "procedure_review")
    assert failure.value.code == "INVALID_SOURCE_FAMILY"
    with pytest.raises(PersistenceError) as failure:
        await store.register_source(
            "example", document_bytes(evidence("inspection").record)
        )
    assert failure.value.code == "INVALID_SOURCE_FAMILY"


async def test_operator_basis_is_saved_as_a_reference_without_grant_authority(
    store: PostgresStore,
) -> None:
    await initialize(store)
    add = delta(
        0,
        [
            {
                "op": "add_missing_information",
                "missing_information": {
                    "missing_information_id": "synthetic-missing",
                    "question": "Synthetic question?",
                    "required_by": "Old example text",
                    "candidate_source_or_tool_ids": [],
                },
            }
        ],
    )
    first = await store.commit_delta(
        bind_incident_state(initial_state()), add, receipt_id="missing-added"
    )
    resolve = delta(
        1,
        [
            {
                "op": "resolve_missing_information",
                "missing_information_id": "synthetic-missing",
                "resolution_basis": {
                    "kind": "operator",
                    "decision_id": "synthetic-decision",
                },
            }
        ],
        actor={"kind": "operator", "actor_id": "synthetic-operator", "role": None},
    )
    second = await store.commit_delta(
        first.after, resolve, receipt_id="missing-resolved"
    )
    assert (await store.state_at(second.after)).mandatory_missing_information == ()
    async with store.engine.connect() as connection:
        row = (
            (
                await connection.execute(
                    select(metadata.tables["operator_decision_refs"])
                )
            )
            .mappings()
            .one()
        )
    assert (
        row["decision_id"] == "synthetic-decision"
        and row["actor_id"] == "synthetic-operator"
    )
    assert second.delta.changes[0].resolution_basis.kind == "operator"


async def test_digital_twin_source_versions_are_saved_without_permission_promotion(
    store: PostgresStore,
) -> None:
    from test_saved_digital_twin_map import _document

    document = _document()
    raw = json.dumps(document).encode()
    source = await store.register_source("synthetic-dt-source", raw)
    assert (
        await store.source(
            "building_map",
            str(document["map_id"]),
            str(document["map_revision"]),
        )
        == source
    )
    await initialize(store)
    change = delta(
        0,
        [
            {
                "op": "set_digital_twin_context",
                "digital_twin_context": {
                    "map_id": document["map_id"],
                    "map_revision": document["map_revision"],
                    "entity_ids": ["room-1"],
                    "relation_ids": [],
                    "resolution_status": "resolved",
                },
            }
        ],
    )
    await store.commit_delta(
        bind_incident_state(initial_state()), change, receipt_id="dt-linked"
    )
    assert await count(store, "state_source_refs") == 1


async def test_saved_trace_and_run_records_keep_their_exact_bytes(
    store: PostgresStore,
) -> None:
    from pathlib import Path

    from incident_platform.experiments.inputs.evidence_run_records import (
        dump_evidence_run_settings,
    )
    from incident_platform.experiments.storage.run_records import (
        ACTION_TRACE_KIND,
        TraceRecord,
    )
    from incident_platform.scenario.loader import parse_scenario
    from sop_evaluation_test_data import evaluation_document
    from test_raw_evidence_runs import run_record_document
    from test_run_ids_and_hashes import finalized_config, source_doc
    from trace_test_data import trace_doc

    output = (
        Path(__file__).resolve().parents[2]
        / "apps/api/tests/test_data/structured_output/information_required.json"
    ).read_bytes()
    config = json.dumps(
        dump_evidence_run_settings(finalized_config(parse_scenario(source_doc())))
    ).encode()
    actions = TraceRecord(
        schema_id=ACTION_TRACE_KIND, run_id="sample_run", trace_id="sample_trace",
        incident_id="smoke_report", scenario_run={}, reasoning_input=None, calls=(),
    ).model_dump_json().encode()
    for artifact_id, raw, run_id in (
        ("basic_trace", json.dumps(trace_doc(sealed=False)).encode(), "run-1"),
        ("actions", actions, "sample_run"),
        ("output", output, "check_smoke_reports"),
        ("config", config, None),
        ("run", json.dumps(run_record_document()).encode(), "run-1"),
        ("evaluation", json.dumps(evaluation_document()).encode(), None),
    ):
        saved = await store.save_artifact(artifact_id, raw, run_id=run_id)
        read_back = await store.artifact(artifact_id)
        assert read_back == saved
        assert saved.document == raw and saved.storage_sha256 == hash_bytes(raw)
    with pytest.raises(PersistenceError, match="another run"):
        await store.save_artifact("wrong-run", output, run_id="other-run")


async def test_missing_incident_or_version_leaves_history_empty(
    store: PostgresStore,
) -> None:
    before = bind_incident_state(initial_state())
    with pytest.raises(PersistenceError) as absent:
        await store.commit_delta(before, counter_delta(0), receipt_id="no-root")
    assert absent.value.code == INCIDENT_NOT_REGISTERED
    with pytest.raises(PersistenceError) as not_saved:
        await store.state_at(before)
    assert not_saved.value.code == "STATE_NOT_SAVED"
    assert (
        await count(store, "state_deltas") == await count(store, "state_versions") == 0
    )


async def current_execution_artifacts() -> tuple[bytes, ...]:
    from incident_platform.experiments.runs.paired_runner import (
        PairedAttemptLog,
        run_paired_attempt,
    )
    from incident_platform.experiments.storage.paired_records import (
        dump_raw_and_state_record,
        dump_raw_and_state_settings,
    )
    from incident_platform.inference import FakeInferenceAdapter, FakeReply
    from incident_platform.tracing.loader import dump_raw_and_state_trace
    from output_test_data import make_test_output
    from test_batch_runs_with_sources import TRACE_LIMITS, configuration
    from test_raw_evidence_runs import environment

    config = configuration()
    attempt = await run_paired_attempt(
        config,
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
        PairedAttemptLog(),
        trace_limits=TRACE_LIMITS,
    )
    return tuple(
        json.dumps(document, indent=3).encode()
        for document in (
            dump_raw_and_state_settings(config),
            dump_raw_and_state_record(attempt.record),
            dump_raw_and_state_trace(attempt.action_trace),
            make_test_output().output,
        )
    )


async def test_saved_execution_records_keep_original_bytes_and_run_scope(
    store: PostgresStore,
) -> None:
    for raw in await current_execution_artifacts():
        document = json.loads(raw)
        artifact_id = document["schema_id"]
        run_id = document.get("run_id")
        saved = await store.save_artifact(artifact_id, raw, run_id=run_id)
        assert saved.schema_id == document["schema_id"]
        assert saved.run_id == run_id
        assert (await store.artifact(artifact_id)) == saved
        assert saved.document == raw
        assert await store.save_artifact(artifact_id, raw, run_id=run_id) == saved
        if run_id is not None:
            with pytest.raises(PersistenceError) as rejected:
                await store.save_artifact(f"wrong-{artifact_id}", raw, run_id="another-run")
            assert rejected.value.code == RUN_ID_MISMATCH
            assert await store.artifact(f"wrong-{artifact_id}") is None
            # Administrative inspection without a run index remains permitted.
            inspected = await store.save_artifact(f"unscoped-{artifact_id}", raw)
            assert (await store.artifact(inspected.artifact_id)) == inspected
    assert await count(store, "source_versions") == 0
    assert await count(store, "accepted_delta_artifacts") == 0
    assert await count(store, "state_versions") == 0


async def test_saved_execution_readers_reject_wrong_formats(
    store: PostgresStore,
) -> None:
    from incident_platform.contracts.errors import ArtifactRejectedError

    for raw in await current_execution_artifacts():
        document = json.loads(raw)
        document["schema_version"] = "unexpected_format"
        with pytest.raises(ArtifactRejectedError):
            await store.save_artifact("another_format", json.dumps(document).encode())
    assert await count(store, "retained_artifacts") == 0


@pytest.mark.parametrize("index", ["schema_id", "run_id"])
async def test_saved_execution_reads_detect_mismatched_native_indexes(
    store: PostgresStore, index: str
) -> None:
    raw = (await current_execution_artifacts())[1]
    document = json.loads(raw)
    values = {
        "artifact_id": "corrupt-index",
        "run_id": document["run_id"],
        "schema_id": document["schema_id"],
        "document": raw,
        "storage_sha256": hash_bytes(raw),
    }
    values[index] = "report_output" if index == "schema_id" else "another_run"
    # Bypass the application writer to probe corruption detection on a real read.
    async with store.engine.begin() as connection:
        await connection.execute(insert(saved_artifacts).values(**values))
    with pytest.raises(PersistenceError) as rejected:
        await store.artifact("corrupt-index")
    assert rejected.value.code == STORAGE_INTEGRITY_MISMATCH


async def test_role_history_table_rejects_old_record_shape(store: PostgresStore) -> None:
    await initialize(store)
    old = b'{"schema_id":"role_episode_execution","schema_version":"unexpected_format"}'
    with pytest.raises(DBAPIError, match="role_record_without_format_number"):
        async with store.engine.begin() as connection:
            await connection.execute(insert(role_episode_executions).values(
                execution_id="first_role_run",
                run_id=RUN_ID,
                incident_id=INCIDENT_ID,
                state_version=0,
                document=old,
                storage_sha256=hash_bytes(old),
            ))
