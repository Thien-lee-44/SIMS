"""Actual PostgreSQL ownership, restart and independent current source verification."""

import asyncio
import json
import os
import subprocess
import sys

import pytest
from conftest import Database
from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    EvaluationRef,
)
from incident_platform.digital_twin.context import (
    DtContextValidationError,
    canonical_dt_context_bytes,
)
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    DtVerificationDependencies,
    PersistenceError,
    PostgresStore,
    SopResolverIdentity,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import document_bytes
from incident_platform.sop.evaluation import hash_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from persistence_fixtures import counter_delta
from sop_engine_fixtures import Sources
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_associations import dt_case, sop_case


def owner(
    store: PostgresStore, dependencies: DtVerificationDependencies | None = None
) -> SourceObservationStore:
    return SourceObservationStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            Sources.resolver_id, Sources.resolver_rules_version
        ),
        dt_verification=dependencies,
    )


async def test_sop_production_is_owned_without_canonical_promotion_and_exactly_retryable(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    ledger = owner(case.store)
    receipt = await ledger.observe_sop("owned", "eval-owned", case.input)
    assert isinstance(receipt.artifact, SopEvaluation)
    assert receipt.basis == case.input.state
    assert receipt.reference.artifact_hash == hash_sop_evaluation(receipt.artifact)
    assert await ledger.observe_sop("owned", "eval-owned", case.input) == receipt
    assert await case.store.accepted_artifact("owned") is None
    view = await ledger.load_verified_view(
        ("owned",), case.input.state, position="current"
    )
    assert view.receipt_ids == ("owned",) and view.position_at_read == "current"
    assert isinstance(receipt.reference, EvaluationRef)
    assert view.evaluation_owner.load(receipt.reference) is not None
    assert view.sop_reader is not None
    assert (
        view.sop_reader.history_for(case.input.state).evaluation_json(receipt.reference)
        is None
    )
    with pytest.raises(PersistenceError, match="another production request"):
        await ledger.observe_sop("owned", "different-id", case.input)
    with pytest.raises(PersistenceError):
        await ledger.observe_sop("another-receipt", "eval-owned", case.input)


async def test_historical_receipt_never_becomes_fresh_at_next_state(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    ledger = owner(case.store)
    receipt = await ledger.observe_sop("owned", "eval-owned", case.input)
    after = await case.store.commit_delta(
        case.input.state,
        counter_delta(case.state.state_version, delta_id="advance"),
        receipt_id="advance",
    )
    # Idempotent recovery is historical inspection even after the head advances.
    assert await ledger.observe_sop("owned", "eval-owned", case.input) == receipt
    with pytest.raises(PersistenceError, match="current State"):
        await ledger.observe_sop("new", "new-eval", case.input)
    with pytest.raises(PersistenceError, match="current State"):
        await ledger.load_verified_view(
            ("owned",), case.input.state, position="current"
        )
    historical = await ledger.load_verified_view(
        ("owned",), case.input.state, position="historical"
    )
    assert (
        historical.basis == case.input.state
        and historical.position_at_read == "historical"
    )
    with pytest.raises(PersistenceError, match="another State"):
        await ledger.load_verified_view(("owned",), after.after, position="current")


async def test_same_receipt_concurrent_production_is_one_original_observation(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    ledger = owner(case.store)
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
    ledger = owner(case.store)
    outcomes = await asyncio.gather(
        ledger.observe_sop("owned", "eval-owned", case.input),
        case.store.commit_delta(
            case.input.state,
            counter_delta(case.state.state_version, delta_id="advance"),
            receipt_id="advance",
        ),
        return_exceptions=True,
    )
    if isinstance(outcomes[0], PersistenceError):
        assert outcomes[0].code == "OBSERVATION_STALE_STATE"
        assert await ledger.receipt("owned") is None
    else:
        retained = await ledger.receipt("owned")
        assert retained is not None and retained.basis == case.input.state
    assert not isinstance(outcomes[1], BaseException)


async def test_dt_production_and_reloaded_view_require_both_current_and_recorded_permission(
    store: PostgresStore,
) -> None:
    configured, env, _original, _delta = await dt_case(store)
    dependencies = DtVerificationDependencies(
        env.sources,
        env.policy,
        lambda: "2026-10-24T03:00:10.000Z",
        lambda: "owned-context",
    )
    ledger = owner(configured, dependencies)
    receipt = await ledger.observe_dt("dt-owned", env.query)
    assert isinstance(receipt.reference, DtContextArtifactRef)
    assert receipt.reference.context_id == "owned-context"
    # Production never promotes the unrelated externally retained context.
    assert await configured.accepted_artifact("dt-owned") is None
    view = await ledger.load_verified_view(
        ("dt-owned",), env.query.state, position="current"
    )
    assert view.context_service is not None
    verified = view.context_service.verify_retained(receipt.reference)
    assert canonical_dt_context_bytes(verified) == canonical_dt_context_bytes(receipt.artifact)
    env.policy.current_denied = True
    with pytest.raises(DtContextValidationError):
        view.context_service.verify_retained(receipt.reference)
    with pytest.raises(DtContextValidationError):
        await ledger.load_verified_view(
            ("dt-owned",), env.query.state, position="current"
        )
    historical = await ledger.receipt("dt-owned")
    assert historical is not None  # Historical inspection, no permission claim.
    assert (historical.receipt_id, historical.basis, historical.reference, historical.request_document) == (
        receipt.receipt_id, receipt.basis, receipt.reference, receipt.request_document,
    )
    assert canonical_dt_context_bytes(historical.artifact) == canonical_dt_context_bytes(receipt.artifact)
    env.policy.current_denied = False
    env.policy.recorded = None
    with pytest.raises(DtContextValidationError):
        await ledger.load_verified_view(
            ("dt-owned",), env.query.state, position="current"
        )


@pytest.mark.parametrize("cancel", [False, True])
async def test_uncertain_actual_commit_requires_receipt_resolution(
    store: PostgresStore,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    case = await sop_case(store)
    ledger = owner(case.store)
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
            assert caught.value is error and "COMMIT_OUTCOME_UNKNOWN" in error.__notes__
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
async def test_owned_receipt_rejects_corrupted_storage_index_or_bytes(
    store: PostgresStore,
    column: str,
    value: str | bytes,
) -> None:
    case = await sop_case(store)
    ledger = owner(case.store)
    await ledger.observe_sop("owned", "eval-owned", case.input)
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
        await ledger.receipt("owned")
    assert caught.value.code == "STORAGE_INTEGRITY_MISMATCH"


async def test_generic_retained_artifact_cannot_install_an_owned_view(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    await case.store.retain_artifact("imported", document_bytes(case.evaluation))
    ledger = owner(case.store)
    assert await ledger.receipt("imported") is None
    with pytest.raises(PersistenceError, match="absent"):
        await ledger.load_verified_view(
            ("imported",), case.input.state, position="current"
        )


async def test_owned_observation_survives_separate_interpreter_without_history_promotion(
    database: Database,
) -> None:
    case = await sop_case(database.store)
    receipt = await owner(case.store).observe_sop("restart", "eval-restart", case.input)
    child = r"""
import asyncio,json,os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import SopResolverIdentity
from incident_platform.persistence.observations import SourceObservationStore
async def run():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],connect_args={"server_settings":{"search_path":os.environ["TEST_DB_SCHEMA"]}})
    try:
        owner=SourceObservationStore(engine,sop_resolver=SopResolverIdentity("synthetic-canonical-sources","synthetic-evidence-r1"),dt_verification=None)
        r=await owner.receipt("restart")
        view=await owner.load_verified_view(("restart",),r.basis,position="current")
        print(json.dumps({"hash":r.reference.artifact_hash.value,"owned":view.evaluation_owner.load(r.reference) is not None,"canonical":view.sop_reader.history_for(r.basis).evaluation_json(r.reference) is not None}))
    finally:
        await engine.dispose()
asyncio.run(run())
"""
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", child],
        env={**os.environ, "TEST_DB_SCHEMA": database.schema},
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == {
        "hash": receipt.reference.artifact_hash.value,
        "owned": True,
        "canonical": False,
    }


@pytest.mark.parametrize("restriction", ["entities", "relations", "complete"])
async def test_owned_view_rejects_narrowed_current_proof_but_ack_remains_historical(
    store: PostgresStore, restriction: str,
) -> None:
    from incident_platform.digital_twin.context_model import (
        AccessScopeProjection,
        TrustedAccessContext,
    )
    from test_digital_twin_context import _access

    configured, env, _original, _delta = await dt_case(store)
    dependencies = DtVerificationDependencies(env.sources, env.policy,
        lambda: "2026-10-24T03:00:10.000Z", lambda: "owned-current-proof")
    ledger = owner(configured, dependencies)
    receipt = await ledger.observe_dt("owned", env.query)
    assert isinstance(env.policy.access, TrustedAccessContext)
    value = env.policy.access.model_dump(mode="json")
    value.pop("identity")
    value.update({"entities": {"permitted_entity_ids": ["asset-1"]},
                  "relations": {"permitted_relation_ids": []},
                  "complete": {"scope_complete": False}}[restriction])
    env.policy.access = _access(AccessScopeProjection.model_validate(value), decision_id="current-narrow")
    assert await ledger.receipt("owned") == receipt
    assert await ledger.observe_dt("owned", env.query) == receipt
    for position in ("current", "historical"):
        with pytest.raises(DtContextValidationError):
            await ledger.load_verified_view(("owned",), env.query.state, position=position)


async def test_owned_sop_production_cannot_consume_context_excluded_by_current_scope(store: PostgresStore) -> None:
    from incident_platform.digital_twin.context_model import (
        AccessScopeProjection,
        TrustedAccessContext,
    )
    from incident_platform.state.loader import parse_incident_state
    from persistence_fixtures import snapshot_bytes
    from sop_engine_fixtures import setup
    from test_digital_twin_context import _access
    from test_sop_dt_adapter import Environment, catalog, sop

    sources, state_doc, inp = setup([], sop=sop())
    state = parse_incident_state(state_doc)
    env = Environment()
    original_ref = env.context(state_doc)
    original = env.service.verify_retained(original_ref)
    configured = PostgresStore(store.engine, sop_resolver=SopResolverIdentity(
        sources.resolver_id, sources.resolver_rules_version))
    await configured.register_incident(snapshot_bytes(state, "initial", None))
    await configured.retain_source("sop", next(iter(sources.sops.values())))
    await configured.retain_source("dt", document_bytes(env.snapshot))
    ledger = owner(configured, DtVerificationDependencies(env.sources, env.policy,
        lambda: "2026-10-24T03:00:10.000Z", lambda: "owned-dt-context"))
    context = await ledger.observe_dt("dt-owned", original.query)
    assert isinstance(context.reference, DtContextArtifactRef)
    selection = catalog(inp, env, (context.reference,))
    observed = await ledger.observe_sop("sop-owned", "sop-evaluation", selection)
    access = env.policy.by_query[original.query.query_id]
    assert isinstance(access, TrustedAccessContext)
    value = access.model_dump(mode="json")
    value.pop("identity")
    value["scope_complete"] = False
    env.policy.by_query[original.query.query_id] = _access(AccessScopeProjection.model_validate(value),
                                                         decision_id="now-incomplete")
    assert await ledger.observe_sop("sop-owned", "sop-evaluation", selection) == observed
    with pytest.raises(DtContextValidationError):
        await ledger.observe_sop("new-sop", "new-evaluation", selection)
    assert await ledger.receipt("new-sop") is None
    with pytest.raises(DtContextValidationError):
        await ledger.load_verified_view(("dt-owned", "sop-owned"), selection.state, position="current")
