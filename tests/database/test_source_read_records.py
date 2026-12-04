"""Save source reads in PostgreSQL and check current sources after restart."""

import asyncio
import json
import os
import subprocess
import sys

import pytest
from conftest import Database
from sop_evaluation_test_setup import Sources
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_storage_test_data import counter_delta
from test_associations import dt_case, sop_case

from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    EvaluationRef,
)
from incident_platform.digital_twin.context import (
    DtContextValidationError,
    dt_context_json_bytes,
)
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    DtVerificationDependencies,
    PersistenceError,
    PostgresStore,
    SopResolverIdentity,
)
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    SOURCE_READ_RECORD_MISMATCH,
    STORAGE_INTEGRITY_MISMATCH,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import document_bytes
from incident_platform.sop.evaluation import hash_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation


def make_source_store(
    store: PostgresStore, dependencies: DtVerificationDependencies | None = None
) -> SourceObservationStore:
    return SourceObservationStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            Sources.resolver_id, Sources.source_rules
        ),
        dt_verification=dependencies,
    )


async def test_repeated_sop_read_returns_its_original_record_and_keeps_history(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    ledger = make_source_store(case.store)
    receipt = await ledger.observe_sop("source-read", "sample-evaluation", case.input)
    assert isinstance(receipt.artifact, SopEvaluation)
    assert receipt.basis == case.input.state
    assert receipt.reference.artifact_hash == hash_sop_evaluation(receipt.artifact)
    assert await ledger.observe_sop("source-read", "sample-evaluation", case.input) == receipt
    assert await case.store.accepted_artifact("source-read") is None
    view = await ledger.load_verified_view(
        ("source-read",), case.input.state, position="current"
    )
    assert view.receipt_ids == ("source-read",) and view.position_at_read == "current"
    assert isinstance(receipt.reference, EvaluationRef)
    assert view.evaluation_reader.load(receipt.reference) is not None
    assert view.sop_reader is not None
    assert (
        view.sop_reader.history_for(case.input.state).evaluation_json(receipt.reference)
        is None
    )
    with pytest.raises(PersistenceError, match="another production request"):
        await ledger.observe_sop("source-read", "different-id", case.input)
    with pytest.raises(PersistenceError):
        await ledger.observe_sop("another-receipt", "sample-evaluation", case.input)


async def test_saved_source_receipt_cannot_be_used_as_current_for_a_new_state(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    ledger = make_source_store(case.store)
    receipt = await ledger.observe_sop("source-read", "sample-evaluation", case.input)
    after = await case.store.commit_delta(
        case.input.state,
        counter_delta(case.state.state_version, delta_id="advance"),
        receipt_id="advance",
    )
    # Idempotent recovery is historical inspection even after the head advances.
    assert await ledger.observe_sop("source-read", "sample-evaluation", case.input) == receipt
    with pytest.raises(PersistenceError, match="current State"):
        await ledger.observe_sop("new", "new-eval", case.input)
    with pytest.raises(PersistenceError, match="current State"):
        await ledger.load_verified_view(
            ("source-read",), case.input.state, position="current"
        )
    historical = await ledger.load_verified_view(
        ("source-read",), case.input.state, position="historical"
    )
    assert (
        historical.basis == case.input.state
        and historical.position_at_read == "historical"
    )
    with pytest.raises(PersistenceError) as caught:
        await ledger.load_verified_view(("source-read",), after.after, position="current")
    assert caught.value.code == SOURCE_READ_RECORD_MISMATCH


async def test_same_receipt_concurrent_production_is_one_original_observation(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    ledger = make_source_store(case.store)
    first, second = await asyncio.gather(
        ledger.observe_sop("same", "same-eval", case.input),
        ledger.observe_sop("same", "same-eval", case.input),
    )
    assert first == second
    async with store.engine.connect() as connection:
        assert (
            await connection.execute(text("SELECT count(*) FROM source_observations"))
        ).scalar_one() == 1


async def test_observation_races_real_state_command_without_rebinding(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    ledger = make_source_store(case.store)
    outcomes = await asyncio.gather(
        ledger.observe_sop("source-read", "sample-evaluation", case.input),
        case.store.commit_delta(
            case.input.state,
            counter_delta(case.state.state_version, delta_id="advance"),
            receipt_id="advance",
        ),
        return_exceptions=True,
    )
    if isinstance(outcomes[0], PersistenceError):
        assert outcomes[0].code == "OBSERVATION_STALE_STATE"
        assert await ledger.receipt("source-read") is None
    else:
        saved = await ledger.receipt("source-read")
        assert saved is not None and saved.basis == case.input.state
    assert not isinstance(outcomes[1], BaseException)


async def test_dt_production_and_reloaded_view_require_both_current_and_recorded_permission(
    store: PostgresStore,
) -> None:
    configured, env, _original, _delta = await dt_case(store)
    dependencies = DtVerificationDependencies(
        env.sources,
        env.policy,
        lambda: "2026-10-24T03:00:10.000Z",
        lambda: "initial-room-context",
    )
    ledger = make_source_store(configured, dependencies)
    receipt = await ledger.observe_dt("map-read", env.query)
    assert isinstance(receipt.reference, DtContextArtifactRef)
    assert receipt.reference.context_id == "initial-room-context"
    # Production never promotes the unrelated externally saved context.
    assert await configured.accepted_artifact("map-read") is None
    view = await ledger.load_verified_view(
        ("map-read",), env.query.state, position="current"
    )
    assert view.context_service is not None
    verified = view.context_service.check_saved_context(receipt.reference)
    assert dt_context_json_bytes(verified) == dt_context_json_bytes(receipt.artifact)
    env.policy.current_denied = True
    with pytest.raises(DtContextValidationError):
        view.context_service.check_saved_context(receipt.reference)
    with pytest.raises(DtContextValidationError):
        await ledger.load_verified_view(
            ("map-read",), env.query.state, position="current"
        )
    historical = await ledger.receipt("map-read")
    assert historical is not None  # Historical inspection, no permission claim.
    assert (historical.receipt_id, historical.basis, historical.reference, historical.request_document) == (
        receipt.receipt_id, receipt.basis, receipt.reference, receipt.request_document,
    )
    assert dt_context_json_bytes(historical.artifact) == dt_context_json_bytes(receipt.artifact)
    env.policy.current_denied = False
    env.policy.recorded = None
    with pytest.raises(DtContextValidationError):
        await ledger.load_verified_view(
            ("map-read",), env.query.state, position="current"
        )


@pytest.mark.parametrize("cancel", [False, True])
async def test_uncertain_actual_commit_requires_receipt_resolution(
    store: PostgresStore,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    case = await sop_case(store)
    ledger = make_source_store(case.store)
    original = AsyncTransaction.commit
    error = (
        asyncio.CancelledError() if cancel else OSError("lost COMMIT acknowledgment")
    )

    async def commit(transaction: AsyncTransaction) -> None:
        await original(transaction)
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(AsyncTransaction, "commit", commit)
        with pytest.raises(
            asyncio.CancelledError if cancel else CommitOutcomeUnknown
        ) as caught:
            await ledger.observe_sop("uncertain", "eval-uncertain", case.input)
        if cancel:
            assert caught.value is error and COMMIT_OUTCOME_UNKNOWN in error.__notes__
    receipt = await ledger.receipt("uncertain")
    assert receipt is not None and receipt.basis == case.input.state
    assert (
        await ledger.observe_sop("uncertain", "eval-uncertain", case.input) == receipt
    )


@pytest.mark.parametrize(
    "column,value",
    [
        ("state_hash", "0" * 64),
        ("native_id", "other"),
        ("hash_value", "0" * 64),
        ("document", b"{}"),
        ("request_document", b"{}"),
    ],
)
async def test_write_record_reader_rejects_corrupt_index_or_bytes(
    store: PostgresStore,
    column: str,
    value: str | bytes,
) -> None:
    case = await sop_case(store)
    ledger = make_source_store(case.store)
    await ledger.observe_sop("source-read", "sample-evaluation", case.input)
    async with store.engine.begin() as connection:
        await connection.execute(
            text("ALTER TABLE source_observations DISABLE TRIGGER immutable_history")
        )
        await connection.execute(
            text(f"UPDATE source_observations SET {column}=:value"), {"value": value}
        )
        await connection.execute(
            text("ALTER TABLE source_observations ENABLE TRIGGER immutable_history")
        )
    with pytest.raises(PersistenceError) as caught:
        await ledger.receipt("source-read")
    assert caught.value.code == STORAGE_INTEGRITY_MISMATCH


async def test_saved_source_document_alone_does_not_create_a_receipt(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    await case.store.save_artifact("imported", document_bytes(case.evaluation))
    ledger = make_source_store(case.store)
    assert await ledger.receipt("imported") is None
    with pytest.raises(PersistenceError) as caught:
        await ledger.load_verified_view(
            ("imported",), case.input.state, position="current"
        )
    assert caught.value.code == SOURCE_READ_RECORD_MISMATCH


async def test_source_observation_survives_restart_without_becoming_accepted(
    database: Database,
) -> None:
    case = await sop_case(database.store)
    receipt = await make_source_store(case.store).observe_sop("restart", "eval-restart", case.input)
    child = r"""
import asyncio,json,os,sys
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import SopResolverIdentity
from incident_platform.persistence.observations import SourceObservationStore
async def run():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],connect_args={"server_settings":{"search_path":os.environ["TEST_DB_SCHEMA"]}})
    try:
        source_store=SourceObservationStore(engine,sop_resolver=SopResolverIdentity(sys.argv[1], sys.argv[2]),dt_verification=None)
        r=await source_store.receipt("restart")
        view=await source_store.load_verified_view(("restart",),r.basis,position="current")
        print(json.dumps({"hash":r.reference.artifact_hash.value,"readable":view.evaluation_reader.load(r.reference) is not None,"in_state_history":view.sop_reader.history_for(r.basis).evaluation_json(r.reference) is not None}))
    finally:
        await engine.dispose()
asyncio.run(run())
"""
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", child, Sources.resolver_id, Sources.source_rules],
        env={**os.environ, "TEST_DB_SCHEMA": database.schema},
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == {
        "hash": receipt.reference.artifact_hash.value,
        "readable": True,
        "in_state_history": False,
    }


@pytest.mark.parametrize("restriction", ["entities", "relations", "complete"])
async def test_narrowed_access_blocks_use_and_keeps_the_original_read_record(
    store: PostgresStore, restriction: str,
) -> None:
    from test_digital_twin_context import _access

    from incident_platform.digital_twin.context_model import (
        AccessScopeHashInput,
        TrustedAccessContext,
    )

    configured, env, _original, _delta = await dt_case(store)
    dependencies = DtVerificationDependencies(env.sources, env.policy,
        lambda: "2026-10-24T03:00:10.000Z", lambda: "current-room-context")
    ledger = make_source_store(configured, dependencies)
    receipt = await ledger.observe_dt("source-read", env.query)
    assert isinstance(env.policy.access, TrustedAccessContext)
    value = env.policy.access.model_dump(mode="json")
    value.pop("identity")
    value.update({"entities": {"permitted_entity_ids": ["asset-1"]},
                  "relations": {"permitted_relation_ids": []},
                  "complete": {"scope_complete": False}}[restriction])
    env.policy.access = _access(AccessScopeHashInput.model_validate(value), decision_id="current-narrow")
    assert await ledger.receipt("source-read") == receipt
    assert await ledger.observe_dt("source-read", env.query) == receipt
    for position in ("current", "historical"):
        with pytest.raises(DtContextValidationError):
            await ledger.load_verified_view(("source-read",), env.query.state, position=position)


async def test_sop_read_rejects_digital_twin_context_outside_current_access(store: PostgresStore) -> None:
    from sop_evaluation_test_setup import setup
    from state_storage_test_data import saved_state_bytes
    from test_digital_twin_context import _access
    from test_sop_use_of_digital_twin import Environment, catalog, sop

    from incident_platform.digital_twin.context_model import (
        AccessScopeHashInput,
        TrustedAccessContext,
    )
    from incident_platform.state.loader import parse_incident_state

    sources, state_doc, inp = setup([], sop=sop())
    state = parse_incident_state(state_doc)
    env = Environment()
    original_ref = env.context(state_doc)
    original = env.service.check_saved_context(original_ref)
    configured = PostgresStore(store.engine, sop_resolver=SopResolverIdentity(
        sources.resolver_id, sources.source_rules))
    await configured.register_incident(saved_state_bytes(state, "initial", None))
    await configured.register_source("sop", next(iter(sources.sops.values())))
    await configured.register_source("dt", document_bytes(env.building_map))
    ledger = make_source_store(configured, DtVerificationDependencies(env.sources, env.policy,
        lambda: "2026-10-24T03:00:10.000Z", lambda: "current-map-context"))
    context = await ledger.observe_dt("map-read", original.query)
    assert isinstance(context.reference, DtContextArtifactRef)
    selection = catalog(inp, env, (context.reference,))
    observed = await ledger.observe_sop("procedure-read", "sop-evaluation", selection)
    access = env.policy.by_query[original.query.query_id]
    assert isinstance(access, TrustedAccessContext)
    value = access.model_dump(mode="json")
    value.pop("identity")
    value["scope_complete"] = False
    env.policy.by_query[original.query.query_id] = _access(AccessScopeHashInput.model_validate(value),
                                                         decision_id="now-incomplete")
    assert await ledger.observe_sop("procedure-read", "sop-evaluation", selection) == observed
    with pytest.raises(DtContextValidationError):
        await ledger.observe_sop("new-sop", "new-evaluation", selection)
    assert await ledger.receipt("new-sop") is None
    with pytest.raises(DtContextValidationError):
        await ledger.load_verified_view(("map-read", "procedure-read"), selection.state, position="current")
