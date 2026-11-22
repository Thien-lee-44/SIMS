"""PostgreSQL migration/transaction/concurrency/restart integration (no substitute DB)."""

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace

import httpx
import pytest
from conftest import Database
from incident_platform.ingestion.api import evidence_submission_document
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    validated_evidence_identity,
)
from incident_platform.main import create_app
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    PostgresStore,
    StateCommitReceipt,
)
from incident_platform.persistence.records import document_bytes, storage_digest
from incident_platform.persistence.schema import (
    IMMUTABLE_TABLES,
    metadata,
    state_deltas,
    state_versions,
)
from incident_platform.persistence.transaction import (
    read_transaction,
    write_transaction,
)
from incident_platform.sop.loader import parse_sop_definition
from incident_platform.state import (
    StateReconstructionService,
    StateVersionConflictError,
    hash_incident_state,
)
from incident_platform.state.binding import bind_incident_state
from persistence_fixtures import counter_delta, evidence, snapshot_bytes
from sop_fixtures import synthetic_sop_document
from sqlalchemy import delete, event, func, insert, select, text, update
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_fixtures import INCIDENT_ID, RUN_ID, delta, initial_state, ref


async def initialize(store: PostgresStore) -> None:
    await store.register_incident(snapshot_bytes(initial_state(), "initial", None))


async def count(store: PostgresStore, table: str) -> int:
    async with store.engine.connect() as connection:
        return int(
            (
                await connection.execute(
                    select(func.count()).select_from(metadata.tables[table])
                )
            ).scalar_one()
        )


async def test_full_and_positive_snapshot_reconstruction_match_after_real_commits(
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
            await store.publish_snapshot(
                snapshot_bytes(state, "positive", change.delta_id)
            )
    target = bind_incident_state(state)
    for root in ("initial", "positive"):
        view = await store.load_history(root, target)
        reconstructed = StateReconstructionService(view).reconstruct(root, target)
        assert reconstructed.state == state
        assert hash_incident_state(reconstructed.state).value == target.state_hash.value
    assert await store.current_state(RUN_ID, INCIDENT_ID) == state
    assert await count(store, "state_deltas") == 5
    assert await count(store, "state_versions") == 6
    assert await store.receipt("absent") is None
    assert await store.current_state("other-run", INCIDENT_ID) is None


async def test_two_connections_race_one_version_and_loser_is_stale(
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


async def test_exact_retry_after_newer_commits_returns_original_receipt(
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
    assert duplicate.value.code == "DUPLICATE_DELTA_ID"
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


async def test_missing_canonical_evidence_rolls_back_delta_and_version(
    store: PostgresStore,
) -> None:
    await initialize(store)
    change = delta(0, [{"op": "add_evidence_ref", "evidence_ref": ref("not-retained")}])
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


async def test_failure_after_projection_update_rolls_every_write_back(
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
async def test_real_commit_then_lost_acknowledgement_is_reconciled_without_retry(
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

    # Failure injection happens after a REAL PostgreSQL commit. This tests the
    # ambiguity boundary, not physical network/power-loss behavior.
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
        assert failure.__notes__ == ["COMMIT_OUTCOME_UNKNOWN"]
    receipt = await store.receipt("ambiguous")
    assert receipt is not None and receipt.after.state_version == 1
    assert await count(store, "state_deltas") == 1


@pytest.mark.parametrize("version", ["1.0.0", "2.0.0"])
async def test_canonical_evidence_concurrency_scope_and_reception_semantics(
    store: PostgresStore, version: str
) -> None:
    accepted = evidence("synthetic-evidence", version=version)
    _, identity = validated_evidence_identity(accepted.record)
    outcomes = await asyncio.gather(
        *(store.register(accepted, identity) for _ in range(8))
    )
    assert [item.status for item in outcomes].count("accepted") == 1
    assert [item.status for item in outcomes].count("duplicate") == 7
    assert (
        await store.evidence(RUN_ID, accepted.record.evidence_id)
        == outcomes[0].canonical
    )
    other = evidence(
        accepted.record.evidence_id, run_id="other-run", value=False, version=version
    )
    assert (
        await store.register(other, validated_evidence_identity(other.record)[1])
    ).status == "accepted"
    conflict = evidence(accepted.record.evidence_id, value=False, version=version)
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
    with pytest.raises(PersistenceError, match="registration identity"):
        await store.register(accepted, "forged")
    assert await store.evidence(RUN_ID, "absent") is None


async def test_real_existing_http_ingestion_retains_evidence_without_mutating_state(
    store: PostgresStore,
) -> None:
    accepted = evidence("http-evidence")
    app = create_app(EvidenceIngestionService(store), enable_scenario_ingestion=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        request = evidence_submission_document(accepted.record, accepted.delivery)
        assert (
            await client.post("/v1/internal/evidence-submissions", json=request)
        ).status_code == 201
        assert (
            await client.post("/v1/internal/evidence-submissions", json=request)
        ).status_code == 200
    assert await store.evidence(RUN_ID, "http-evidence") is not None
    assert await store.current_state(RUN_ID, INCIDENT_ID) is None


async def test_committed_evidence_reference_is_retained(store: PostgresStore) -> None:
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
                        delta_id="delta-0001",
                        document=raw,
                        storage_sha256=storage_digest(raw),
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
                        storage_sha256=storage_digest(raw),
                    )
                )
    assert caught.value.code == "PERSISTENCE_CONSTRAINT_REJECTED"
    assert await count(store, "state_versions") == 1
    assert await count(store, "state_deltas") == 0


async def test_snapshot_publication_requires_committed_state_and_exact_checkpoint(
    store: PostgresStore,
) -> None:
    await initialize(store)
    root = initial_state()
    receipt = await store.commit_delta(
        bind_incident_state(root), counter_delta(0), receipt_id="one"
    )
    state = await store.state_at(receipt.after)
    with pytest.raises(PersistenceError, match="producing Delta"):
        await store.publish_snapshot(snapshot_bytes(state, "bad", "not-producing"))
    await store.publish_snapshot(
        snapshot_bytes(state, "positive", receipt.delta.delta_id)
    )
    capture = json.loads(snapshot_bytes(state, "positive", receipt.delta.delta_id))
    capture["captured_at"] = "2026-10-25T10:00:00Z"
    with pytest.raises(PersistenceError, match="another committed capture"):
        await store.publish_snapshot(json.dumps(capture).encode())
    with pytest.raises(PersistenceError, match="version zero"):
        await store.register_incident(
            snapshot_bytes(state, "another", receipt.delta.delta_id)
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
        await store.register_incident(snapshot_bytes(forged, "forged", None))
    assert await count(store, "state_snapshots") == 2
    assert (await store.load_history("absent", receipt.after)).records == ()


async def test_artifact_retention_preserves_original_bytes_without_source_promotion(
    store: PostgresStore,
) -> None:
    sop = synthetic_sop_document()
    raw = json.dumps(sop, indent=3).encode()
    retained = await store.retain_artifact("inspection", raw)
    assert retained.document == raw
    assert await store.artifact("inspection") == retained
    assert await store.artifact("absent") is None
    assert await count(store, "source_versions") == 0
    assert not hasattr(store, "history_for")
    await store.retain_source("controlled", raw)
    assert await count(store, "source_versions") == 1
    modified = {**sop, "title": "A different meaning under the same source version"}
    with pytest.raises(PersistenceError, match="another retained meaning"):
        await store.retain_source("conflicting-source", json.dumps(modified).encode())
    assert await store.artifact("conflicting-source") is None
    with pytest.raises(PersistenceError, match="another retained record"):
        await store.retain_artifact("inspection", json.dumps(modified).encode())
    parsed = parse_sop_definition(sop)
    change = delta(
        0,
        [
            {
                "op": "set_sop_applicability",
                "sop_applicability": {
                    "sop_id": parsed.sop_id,
                    "sop_data_version": parsed.sop_data_version,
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
    accepted = evidence("restart-evidence", version="2.0.0")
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
from incident_platform.state import StateReconstructionService, hash_incident_state
from incident_platform.state.binding import bind_incident_state
async def run():
    engine = create_async_engine(os.environ["TEST_DATABASE_URL"], connect_args={"server_settings": {"search_path": os.environ["TEST_DB_SCHEMA"]}})
    store = PostgresStore(engine)
    try:
        state = await store.current_state(os.environ["TEST_RUN"], os.environ["TEST_INCIDENT"])
        receipt = await store.receipt("restart-receipt")
        evidence = await store.evidence(os.environ["TEST_RUN"], "restart-evidence")
        view = await store.load_history("initial", bind_incident_state(state))
        replay = StateReconstructionService(view).reconstruct("initial", bind_incident_state(state))
        print(json.dumps({"hash": hash_incident_state(replay.state).value, "receipt": receipt.receipt_id, "evidence_version": evidence.record.schema_version}))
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
        "evidence_version": "2.0.0",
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
            store.register_incident(snapshot_bytes(initial_state(), "initial", None))
            for _ in range(4)
        )
    )
    assert all(binding == bind_incident_state(initial_state()) for binding in outcomes)
    assert (
        await count(store, "state_versions")
        == await count(store, "state_snapshots")
        == 1
    )


async def test_controlled_source_lookup_is_exact_and_generic_retention_does_not_register_it(
    store: PostgresStore,
) -> None:
    raw = json.dumps(synthetic_sop_document()).encode()
    await store.retain_artifact("not-canonical-source", raw)
    assert await store.source("sop_definition", "synthetic-sop", "synthetic-r1") is None
    canonical = await store.retain_source("canonical-source", raw)
    assert (
        await store.source("sop_definition", "synthetic-sop", "synthetic-r1")
        == canonical
    )
    assert (
        await store.source("sop_definition", "synthetic-sop", "another-version") is None
    )
    with pytest.raises(PersistenceError, match="SOP or DT"):
        await store.source("sop_evaluation", "synthetic", "r1")
    with pytest.raises(PersistenceError, match="SOP or DT"):
        await store.retain_source(
            "not-source", document_bytes(evidence("inspection").record)
        )


async def test_operator_basis_is_retained_as_a_reference_without_grant_authority(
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
                    "required_by": "Synthetic legacy prose",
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


async def test_digital_twin_source_versions_are_retained_without_permission_promotion(
    store: PostgresStore,
) -> None:
    from test_digital_twin_snapshot import _document

    document = _document()
    raw = json.dumps(document).encode()
    source = await store.retain_source("synthetic-dt-source", raw)
    assert (
        await store.source(
            "dt_snapshot",
            str(document["dt_snapshot_id"]),
            str(document["dt_snapshot_version"]),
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
                    "dt_snapshot_id": document["dt_snapshot_id"],
                    "dt_snapshot_version": document["dt_snapshot_version"],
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


async def test_run_linked_trace_output_and_configuration_bytes_keep_exact_versions(
    store: PostgresStore,
) -> None:
    from pathlib import Path

    from incident_platform.experiments.pilot_records import dump_experiment_config_v2
    from incident_platform.scenario.loader import parse_scenario
    from sop_evaluation_fixtures import evaluation_document
    from test_b1_pilot_runner import run_record_document
    from test_experiment_identities import finalized_config, source_doc
    from trace_fixtures import trace_doc

    output = (
        Path(__file__).resolve().parents[3]
        / "apps/api/tests/fixtures/structured_output/information_required.json"
    ).read_bytes()
    config = json.dumps(
        dump_experiment_config_v2(finalized_config(parse_scenario(source_doc())))
    ).encode()
    for artifact_id, raw, run_id in (
        ("trace", json.dumps(trace_doc(sealed=False)).encode(), "run-1"),
        ("output", output, "run-example-1"),
        ("config", config, None),
        ("run", json.dumps(run_record_document()).encode(), "run-1"),
        ("evaluation-inspection", json.dumps(evaluation_document()).encode(), None),
    ):
        retained = await store.retain_artifact(artifact_id, raw, run_id=run_id)
        assert (await store.artifact(artifact_id)).document == raw
        assert retained.schema_version == (
            "2.0.0" if artifact_id in {"trace", "config"} else "1.0.0"
        )
    with pytest.raises(PersistenceError, match="another run"):
        await store.retain_artifact("wrong-run", output, run_id="other-run")


async def test_absent_incident_and_unretained_version_do_not_create_partial_history(
    store: PostgresStore,
) -> None:
    before = bind_incident_state(initial_state())
    with pytest.raises(PersistenceError) as absent:
        await store.commit_delta(before, counter_delta(0), receipt_id="no-root")
    assert absent.value.code == "INCIDENT_NOT_REGISTERED"
    with pytest.raises(PersistenceError) as not_retained:
        await store.state_at(before)
    assert not_retained.value.code == "STATE_NOT_RETAINED"
    assert (
        await count(store, "state_deltas") == await count(store, "state_versions") == 0
    )


async def current_execution_artifacts() -> tuple[bytes, ...]:
    from full_output_fixtures import fixture
    from incident_platform.experiments.paired_records import (
        dump_experiment_config_v3,
        dump_run_record_v3,
    )
    from incident_platform.experiments.paired_runner import (
        InMemoryAttemptLogV3,
        run_attempt_v3,
    )
    from incident_platform.inference import FakeInferenceAdapter, FakeReply
    from incident_platform.tracing.loader import dump_trace_record_v3
    from test_b1_pilot_runner import environment
    from test_source_bound_batch_runner import TRACE_LIMITS, configuration

    config = configuration()
    attempt = await run_attempt_v3(
        config,
        environment(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
        InMemoryAttemptLogV3(),
        trace_limits=TRACE_LIMITS,
    )
    return tuple(
        json.dumps(document, indent=3).encode()
        for document in (
            dump_experiment_config_v3(config),
            dump_run_record_v3(attempt.record),
            dump_trace_record_v3(attempt.action_trace),
            fixture().output,
        )
    )


async def test_current_execution_versions_retain_original_bytes_and_exact_run_scope(
    store: PostgresStore,
) -> None:
    for raw in await current_execution_artifacts():
        document = json.loads(raw)
        artifact_id = document["schema_id"]
        run_id = document.get("run_id")
        retained = await store.retain_artifact(artifact_id, raw, run_id=run_id)
        assert retained.schema_version == document["schema_version"]
        assert retained.run_id == run_id
        assert (await store.artifact(artifact_id)) == retained
        assert retained.document == raw
        assert await store.retain_artifact(artifact_id, raw, run_id=run_id) == retained
        if run_id is not None:
            with pytest.raises(PersistenceError) as rejected:
                await store.retain_artifact(f"wrong-{artifact_id}", raw, run_id="another-run")
            assert rejected.value.code == "RUN_ID_MISMATCH"
            assert await store.artifact(f"wrong-{artifact_id}") is None
            # Administrative inspection without a run index remains permitted.
            inspected = await store.retain_artifact(f"unscoped-{artifact_id}", raw)
            assert (await store.artifact(inspected.artifact_id)) == inspected
    assert await count(store, "source_versions") == 0
    assert await count(store, "accepted_delta_artifacts") == 0
    assert await count(store, "state_versions") == 0


async def test_current_execution_artifacts_cannot_be_relabelled_as_legacy_readers(
    store: PostgresStore,
) -> None:
    from incident_platform.experiments.records import ExperimentRecordError
    from incident_platform.output.loader import StructuredOutputValidationError
    from incident_platform.tracing.errors import TraceValidationError

    expected_errors = {
        "experiment_config": ExperimentRecordError,
        "run_record": ExperimentRecordError,
        "trace_record": TraceValidationError,
        "structured_output": StructuredOutputValidationError,
    }
    for raw in await current_execution_artifacts():
        document = json.loads(raw)
        document["schema_version"] = (
            "1.0.0" if document["schema_id"] == "structured_output" else "2.0.0"
        )
        with pytest.raises(expected_errors[document["schema_id"]]):
            await store.retain_artifact("relabelled", json.dumps(document).encode())
    assert await count(store, "retained_artifacts") == 0


@pytest.mark.parametrize("index", ["schema_version", "run_id"])
async def test_retained_execution_reads_detect_mismatched_native_indexes(
    store: PostgresStore, index: str
) -> None:
    from incident_platform.persistence.schema import retained_artifacts

    raw = (await current_execution_artifacts())[1]
    document = json.loads(raw)
    values = {
        "artifact_id": "corrupt-index",
        "run_id": document["run_id"],
        "schema_id": document["schema_id"],
        "schema_version": document["schema_version"],
        "document": raw,
        "storage_sha256": storage_digest(raw),
    }
    values[index] = "2.0.0" if index == "schema_version" else "another-run"
    # Bypass the application writer to probe corruption detection on a real read.
    async with store.engine.begin() as connection:
        await connection.execute(insert(retained_artifacts).values(**values))
    with pytest.raises(PersistenceError) as rejected:
        await store.artifact("corrupt-index")
    assert rejected.value.code == "STORAGE_INTEGRITY_MISMATCH"
