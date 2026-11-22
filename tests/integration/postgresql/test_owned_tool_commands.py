"""Real PostgreSQL owned source/count commands; collection is not execution evidence."""

import asyncio
import json
import os
import subprocess
import sys

import pytest
from conftest import Database
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    PostgresStore,
)
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.records import document_bytes
from incident_platform.persistence.tool_commands import (
    SourceToolOperation,
    owned_tool_cause,
    resolve_owned_tool_commit,
    source_changes,
)
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.delta import StateDelta, parse_state_delta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import StateVersionConflictError
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_fixtures import delta
from test_associations import sop_case
from test_owned_observations import owner
from test_transactions import count


def command(state: IncidentState, production: SourceObservationReceipt,
            operation: SourceToolOperation = "sop_applicability", *, identity: str = "source-count") -> StateDelta:
    changes = source_changes(state, production.artifact, operation)
    value = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}]).model_dump(mode="json")
    value.update(delta_id=identity, cause=owned_tool_cause(production.receipt_id, operation))
    return parse_state_delta(value)


@pytest.mark.parametrize("operation", ["sop_missing", "sop_applicability"])
async def test_atomic_owned_source_count_and_immutable_idempotent_recovery(
    store: PostgresStore, operation: SourceToolOperation,
) -> None:
    case = await sop_case(store)
    production = await owner(case.store).observe_sop("owned", "original", case.input)
    proposed = command(case.state, production, operation)
    first, second = await asyncio.gather(*(
        case.store.commit_owned_source_tool_delta(case.input.state, proposed,
            observation_receipt_id="owned", receipt_id="accepted", operation=operation)
        for _ in range(2)
    ))
    assert first == second
    proof = await resolve_owned_tool_commit(case.store, "accepted")
    assert proof.receipt == first and proof.production == production and proof.operation == operation
    after = await case.store.current_state(case.state.run_id, case.state.incident_id)
    assert after is not None and after.routing_metadata.retrieval_count == 1
    assert production.basis == first.before and production.basis != first.after
    for table in ("state_deltas", "commit_receipts", "accepted_delta_artifacts", "source_observations"):
        assert await count(case.store, table) == 1
    assert await case.store.commit_owned_source_tool_delta(case.input.state, proposed,
        observation_receipt_id="owned", receipt_id="accepted", operation=operation) == first
    assert await count(case.store, "state_deltas") == 1


async def test_fresh_successful_noop_counts_once_but_original_cannot_be_consumed_again(store: PostgresStore) -> None:
    case = await sop_case(store)
    ledger = owner(case.store)
    first = await ledger.observe_sop("first-production", "first-eval", case.input)
    proposed = command(case.state, first)
    receipt = await case.store.commit_owned_source_tool_delta(case.input.state, proposed,
        observation_receipt_id=first.receipt_id, receipt_id="first-command", operation="sop_applicability")
    with pytest.raises(StateVersionConflictError):
        await case.store.commit_owned_source_tool_delta(case.input.state,
            command(case.state, first, identity="second-consumption"),
            observation_receipt_id=first.receipt_id, receipt_id="illegal-second", operation="sop_applicability")
    state = await case.store.state_at(receipt.after)
    value = case.input.model_dump(mode="json")
    value["state"] = receipt.after.model_dump(mode="json")
    fresh = await ledger.observe_sop("fresh-production", "fresh-eval", EvaluationInput.model_validate(value))
    second = command(state, fresh, identity="fresh-noop")
    assert len(second.changes) == 1  # successful source read, no source-State change
    accepted = await case.store.commit_owned_source_tool_delta(receipt.after, second,
        observation_receipt_id=fresh.receipt_id, receipt_id="second-command", operation="sop_applicability")
    assert (await case.store.state_at(accepted.after)).routing_metadata.retrieval_count == 2
    assert (await resolve_owned_tool_commit(case.store, "first-command")).production == first
    assert (await resolve_owned_tool_commit(case.store, "second-command")).production == fresh


async def test_generic_candidate_retention_or_uninvoked_missing_production_cannot_count(store: PostgresStore) -> None:
    case = await sop_case(store)
    await case.store.retain_artifact("candidate", document_bytes(case.evaluation))
    value = case.delta.model_dump(mode="json")
    value["cause"] = owned_tool_cause("candidate", "sop_missing")
    value["changes"].append({"op": "increment_routing_counter", "counter": "retrieval"})
    with pytest.raises(PersistenceError, match="actual production receipt"):
        await case.store.commit_owned_source_tool_delta(case.input.state, parse_state_delta(value),
            observation_receipt_id="candidate", receipt_id="bad", operation="sop_missing")
    with pytest.raises(PersistenceError, match="source production is not owned"):
        await case.store.owned_production_for(case.evaluation)
    assert await case.store.current_state(case.state.run_id, case.state.incident_id) == case.state
    assert await count(case.store, "state_deltas") == 0


@pytest.mark.parametrize("fault", ["omit", "double", "wrong-source", "wrong-operation"])
async def test_rejected_owned_command_is_atomic(store: PostgresStore, fault: str) -> None:
    case = await sop_case(store)
    original = await owner(case.store).observe_sop("owned", "original", case.input)
    value = command(case.state, original).model_dump(mode="json")
    if fault == "omit":
        value["changes"].pop()
    elif fault == "double":
        value["changes"].append(value["changes"][-1])
    elif fault == "wrong-source":
        value["changes"][0]["sop_applicability"]["applicability"] = "applicable"
    else:
        value["cause"] = owned_tool_cause("owned", "sop_missing")
    with pytest.raises(ValueError):
        await case.store.commit_owned_source_tool_delta(case.input.state, parse_state_delta(value),
            observation_receipt_id="owned", receipt_id="rejected", operation="sop_applicability")
    assert await count(case.store, "state_deltas") == 0
    assert await count(case.store, "accepted_delta_artifacts") == 0
    assert await case.store.current_state(case.state.run_id, case.state.incident_id) == case.state


@pytest.mark.parametrize("cancel", [False, True])
async def test_lost_commit_ack_is_resolved_without_second_retrieval(
    store: PostgresStore, monkeypatch: pytest.MonkeyPatch, cancel: bool,
) -> None:
    case = await sop_case(store)
    production = await owner(case.store).observe_sop("owned", "original", case.input)
    proposed = command(case.state, production)
    original = AsyncTransaction.commit
    error = asyncio.CancelledError() if cancel else OSError("lost COMMIT acknowledgement")

    async def lose_ack(transaction: AsyncTransaction) -> None:
        await original(transaction)
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(AsyncTransaction, "commit", lose_ack)
        with pytest.raises(asyncio.CancelledError if cancel else CommitOutcomeUnknown) as caught:
            await case.store.commit_owned_source_tool_delta(case.input.state, proposed,
                observation_receipt_id="owned", receipt_id="uncertain", operation="sop_applicability")
        if cancel:
            assert caught.value is error and "COMMIT_OUTCOME_UNKNOWN" in error.__notes__
    proof = await resolve_owned_tool_commit(case.store, "uncertain")
    assert proof.production == production
    assert await case.store.commit_owned_source_tool_delta(case.input.state, proposed,
        observation_receipt_id="owned", receipt_id="uncertain", operation="sop_applicability") == proof.receipt
    assert (await case.store.state_at(proof.receipt.after)).routing_metadata.retrieval_count == 1
    assert await count(case.store, "state_deltas") == 1


async def test_separate_process_resolves_actual_command_without_producing_or_counting(database: Database) -> None:
    case = await sop_case(database.store)
    production = await owner(case.store).observe_sop("owned", "original", case.input)
    receipt = await case.store.commit_owned_source_tool_delta(case.input.state, command(case.state, production),
        observation_receipt_id="owned", receipt_id="accepted", operation="sop_applicability")
    script = r'''
import asyncio,json,os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.tool_commands import resolve_owned_tool_commit
async def main():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],hide_parameters=True,
      connect_args={"server_settings":{"search_path":os.environ["TEST_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        proof=await resolve_owned_tool_commit(store,"accepted")
        print(json.dumps({"after":proof.receipt.after.model_dump(mode="json"),
          "source":proof.production.receipt_id,"basis":proof.production.basis.model_dump(mode="json")}))
    finally:
        await store.close()
asyncio.run(main())
'''
    env = dict(os.environ, TEST_DATABASE_URL=database.url, TEST_SCHEMA=database.schema)
    result = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", script], env=env,
        capture_output=True, text=True, check=True, timeout=30)
    assert json.loads(result.stdout) == {"after": receipt.after.model_dump(mode="json"),
        "source": "owned", "basis": receipt.before.model_dump(mode="json")}
    assert await count(case.store, "state_deltas") == 1


@pytest.mark.parametrize("deny", ["all", "relations"])
async def test_dt_source_count_uses_owned_context_and_current_permission(store: PostgresStore, deny: str) -> None:
    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.persistence import DtVerificationDependencies
    from test_associations import dt_case

    configured, env, _context, _legacy = await dt_case(store)
    dependencies = DtVerificationDependencies(env.sources, env.policy,
        lambda: "2026-10-24T03:00:10.000Z", lambda: "owned-dt")
    configured = PostgresStore(store.engine, dt_verification=dependencies)
    ledger = owner(configured, dependencies)
    production = await ledger.observe_dt("owned-dt", env.query)
    state = await configured.state_at(production.basis)
    proposed = command(state, production, "dt_context")
    old_access = env.policy.access
    if deny == "all":
        env.policy.current_denied = True
    else:
        from incident_platform.digital_twin.context_model import (
            AccessScopeProjection,
            TrustedAccessContext,
        )
        from test_digital_twin_context import _access

        assert isinstance(old_access, TrustedAccessContext)
        value = old_access.model_dump(mode="json")
        value.pop("identity")
        value["permitted_relation_ids"] = []
        env.policy.access = _access(AccessScopeProjection.model_validate(value), decision_id="narrow-current")
    with pytest.raises(DtContextValidationError):
        await configured.commit_owned_source_tool_delta(production.basis, proposed,
            observation_receipt_id="owned-dt", receipt_id="accepted-dt", operation="dt_context")
    assert await count(configured, "state_deltas") == 0
    env.policy.current_denied = False
    env.policy.access = old_access
    receipt = await configured.commit_owned_source_tool_delta(production.basis, proposed,
        observation_receipt_id="owned-dt", receipt_id="accepted-dt", operation="dt_context")
    assert (await configured.state_at(receipt.after)).routing_metadata.retrieval_count == 1
    assert (await resolve_owned_tool_commit(configured, "accepted-dt")).production == production


async def test_two_distinct_commands_cannot_consume_one_production_twice(store: PostgresStore) -> None:
    case = await sop_case(store)
    production = await owner(case.store).observe_sop("owned", "original", case.input)
    results = await asyncio.gather(*(
        case.store.commit_owned_source_tool_delta(case.input.state,
            command(case.state, production, identity=f"delta-{i}"),
            observation_receipt_id="owned", receipt_id=f"command-{i}", operation="sop_applicability")
        for i in range(2)
    ), return_exceptions=True)
    assert sum(isinstance(value, StateVersionConflictError) for value in results) == 1
    assert sum(not isinstance(value, BaseException) for value in results) == 1
    assert await count(case.store, "state_deltas") == 1
    assert await count(case.store, "accepted_delta_artifacts") == 1


async def test_legacy_generic_and_source_only_guards_remain_exact(store: PostgresStore) -> None:
    from incident_platform.sop.evaluation import SopEvaluationValidationError
    from incident_platform.sop.evaluation_model import SopEvaluation

    case = await sop_case(store)
    production = await owner(case.store).observe_sop("owned", "original", case.input)
    assert isinstance(production.artifact, SopEvaluation)
    proposed = command(case.state, production, "sop_missing")
    with pytest.raises(SopEvaluationValidationError):
        await case.store.commit_sop_missing_delta(case.input.state, proposed, production.artifact,
                                                 receipt_id="old-source-only")
    assert await count(case.store, "state_deltas") == 0
    # The legacy generic command remains permitted, but does not own a source audit.
    await case.store.commit_delta(case.input.state, proposed, receipt_id="generic")
    assert await count(case.store, "state_deltas") == 1
    assert await case.store.accepted_artifact("generic") is None
    with pytest.raises(PersistenceError, match="actual State receipt"):
        await resolve_owned_tool_commit(case.store, "generic")
    with pytest.raises(PersistenceError, match="another command mode"):
        await case.store.commit_owned_source_tool_delta(case.input.state, proposed,
            observation_receipt_id="owned", receipt_id="generic", operation="sop_missing")
