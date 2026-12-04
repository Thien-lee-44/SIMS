"""Check how PostgreSQL saves source tool calls and counts."""

import asyncio
import json
import os
import subprocess
import sys

import pytest
from conftest import Database
from incident_state_test_data import delta
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_associations import sop_case
from test_source_read_records import make_source_store
from test_state_transactions import count

from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    PostgresStore,
)
from incident_platform.persistence.errors import COMMIT_OUTCOME_UNKNOWN, SOURCE_READ_RECORD_MISMATCH
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.records import document_bytes
from incident_platform.persistence.tool_commands import (
    SourceToolOperation,
    read_saved_tool_result,
    source_changes,
    tool_change_cause,
)
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.delta import StateDelta, parse_state_delta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import StateVersionConflictError


def command(state: IncidentState, production: SourceObservationReceipt,
            operation: SourceToolOperation = "sop_applicability", *, identity: str = "source-count") -> StateDelta:
    changes = source_changes(state, production.artifact, operation)
    value = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}]).model_dump(mode="json")
    value.update(delta_id=identity, cause=tool_change_cause(production.receipt_id, operation))
    return parse_state_delta(value)


@pytest.mark.parametrize("operation", ["sop_missing", "sop_applicability"])
async def test_retry_returns_original_source_commit_and_counts_once(
    store: PostgresStore, operation: SourceToolOperation,
) -> None:
    case = await sop_case(store)
    production = await make_source_store(case.store).observe_sop("procedure-read", "original", case.input)
    proposed = command(case.state, production, operation)
    first, second = await asyncio.gather(*(
        case.store.save_source_tool_change(case.input.state, proposed,
            observation_receipt_id="procedure-read", receipt_id="accepted", operation=operation)
        for _ in range(2)
    ))
    assert first == second
    proof = await read_saved_tool_result(case.store, "accepted")
    assert proof.receipt == first and proof.production == production and proof.operation == operation
    after = await case.store.current_state(case.state.run_id, case.state.incident_id)
    assert after is not None and after.routing_metadata.retrieval_count == 1
    assert production.basis == first.before and production.basis != first.after
    for table in ("state_deltas", "commit_receipts", "accepted_delta_artifacts", "source_observations"):
        assert await count(case.store, table) == 1
    assert await case.store.save_source_tool_change(case.input.state, proposed,
        observation_receipt_id="procedure-read", receipt_id="accepted", operation=operation) == first
    assert await count(case.store, "state_deltas") == 1


async def test_tool_with_no_state_change_counts_once_and_cannot_be_used_twice(store: PostgresStore) -> None:
    case = await sop_case(store)
    ledger = make_source_store(case.store)
    first = await ledger.observe_sop("first-production", "first-eval", case.input)
    proposed = command(case.state, first)
    receipt = await case.store.save_source_tool_change(case.input.state, proposed,
        observation_receipt_id=first.receipt_id, receipt_id="first-command", operation="sop_applicability")
    with pytest.raises(StateVersionConflictError):
        await case.store.save_source_tool_change(case.input.state,
            command(case.state, first, identity="second-consumption"),
            observation_receipt_id=first.receipt_id, receipt_id="illegal-second", operation="sop_applicability")
    state = await case.store.state_at(receipt.after)
    value = case.input.model_dump(mode="json")
    value["state"] = receipt.after.model_dump(mode="json")
    repeat_receipt = await ledger.observe_sop("repeat_procedure_read", "repeat_procedure_check", EvaluationInput.model_validate(value))
    second = command(state, repeat_receipt, identity="procedure_already_saved")
    assert len(second.changes) == 1  # successful source read, no source-State change
    accepted = await case.store.save_source_tool_change(receipt.after, second,
        observation_receipt_id=repeat_receipt.receipt_id, receipt_id="second-command", operation="sop_applicability")
    assert (await case.store.state_at(accepted.after)).routing_metadata.retrieval_count == 2
    assert (await read_saved_tool_result(case.store, "first-command")).production == first
    assert (await read_saved_tool_result(case.store, "second-command")).production == repeat_receipt


async def test_generic_candidate_retention_or_uninvoked_missing_production_cannot_count(store: PostgresStore) -> None:
    case = await sop_case(store)
    await case.store.save_artifact("candidate", document_bytes(case.evaluation))
    value = case.delta.model_dump(mode="json")
    value["cause"] = tool_change_cause("candidate", "sop_missing")
    value["changes"].append({"op": "increment_routing_counter", "counter": "retrieval"})
    with pytest.raises(PersistenceError, match="actual production receipt"):
        await case.store.save_source_tool_change(case.input.state, parse_state_delta(value),
            observation_receipt_id="candidate", receipt_id="bad", operation="sop_missing")
    with pytest.raises(PersistenceError) as missing_receipt:
        await case.store.read_tool_audit_id(case.evaluation)
    assert missing_receipt.value.code == SOURCE_READ_RECORD_MISMATCH
    assert await case.store.current_state(case.state.run_id, case.state.incident_id) == case.state
    assert await count(case.store, "state_deltas") == 0


@pytest.mark.parametrize("fault", ["missing_change", "double", "wrong_source", "wrong_operation"])
async def test_rejected_source_command_leaves_the_state_and_history_unchanged(store: PostgresStore, fault: str) -> None:
    case = await sop_case(store)
    original = await make_source_store(case.store).observe_sop("procedure-read", "original", case.input)
    value = command(case.state, original).model_dump(mode="json")
    if fault == "missing_change":
        value["changes"].pop()
    elif fault == "double":
        value["changes"].append(value["changes"][-1])
    elif fault == "wrong_source":
        value["changes"][0]["sop_applicability"]["applicability"] = "applicable"
    else:
        value["cause"] = tool_change_cause("procedure-read", "sop_missing")
    with pytest.raises(ValueError):
        await case.store.save_source_tool_change(case.input.state, parse_state_delta(value),
            observation_receipt_id="procedure-read", receipt_id="rejected", operation="sop_applicability")
    assert await count(case.store, "state_deltas") == 0
    assert await count(case.store, "accepted_delta_artifacts") == 0
    assert await case.store.current_state(case.state.run_id, case.state.incident_id) == case.state


@pytest.mark.parametrize("cancel", [False, True])
async def test_lost_commit_ack_is_resolved_without_second_retrieval(
    store: PostgresStore, monkeypatch: pytest.MonkeyPatch, cancel: bool,
) -> None:
    case = await sop_case(store)
    production = await make_source_store(case.store).observe_sop("procedure-read", "original", case.input)
    proposed = command(case.state, production)
    original = AsyncTransaction.commit
    error = asyncio.CancelledError() if cancel else OSError("lost COMMIT acknowledgement")

    async def lose_ack(transaction: AsyncTransaction) -> None:
        await original(transaction)
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(AsyncTransaction, "commit", lose_ack)
        with pytest.raises(asyncio.CancelledError if cancel else CommitOutcomeUnknown) as caught:
            await case.store.save_source_tool_change(case.input.state, proposed,
                observation_receipt_id="procedure-read", receipt_id="uncertain", operation="sop_applicability")
        if cancel:
            assert caught.value is error and COMMIT_OUTCOME_UNKNOWN in error.__notes__
    proof = await read_saved_tool_result(case.store, "uncertain")
    assert proof.production == production
    assert await case.store.save_source_tool_change(case.input.state, proposed,
        observation_receipt_id="procedure-read", receipt_id="uncertain", operation="sop_applicability") == proof.receipt
    assert (await case.store.state_at(proof.receipt.after)).routing_metadata.retrieval_count == 1
    assert await count(case.store, "state_deltas") == 1


async def test_separate_process_resolves_actual_command_without_producing_or_counting(database: Database) -> None:
    case = await sop_case(database.store)
    production = await make_source_store(case.store).observe_sop("procedure-read", "original", case.input)
    receipt = await case.store.save_source_tool_change(case.input.state, command(case.state, production),
        observation_receipt_id="procedure-read", receipt_id="accepted", operation="sop_applicability")
    script = r'''
import asyncio,json,os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.tool_commands import read_saved_tool_result
async def main():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],hide_parameters=True,
      connect_args={"server_settings":{"search_path":os.environ["TEST_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        proof=await read_saved_tool_result(store,"accepted")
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
        "source": "procedure-read", "basis": receipt.before.model_dump(mode="json")}
    assert await count(case.store, "state_deltas") == 1


@pytest.mark.parametrize("deny", ["all", "relations"])
async def test_digital_twin_read_counts_only_with_saved_context_and_current_access(store: PostgresStore, deny: str) -> None:
    from test_associations import dt_case

    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.persistence import DtVerificationDependencies

    configured, env, _context, _prior_evaluation = await dt_case(store)
    dependencies = DtVerificationDependencies(env.sources, env.policy,
        lambda: "2026-10-24T03:00:10.000Z", lambda: "map-read")
    configured = PostgresStore(store.engine, dt_verification=dependencies)
    ledger = make_source_store(configured, dependencies)
    production = await ledger.observe_dt("map-read", env.query)
    state = await configured.state_at(production.basis)
    proposed = command(state, production, "dt_context")
    old_access = env.policy.access
    if deny == "all":
        env.policy.current_denied = True
    else:
        from test_digital_twin_context import _access

        from incident_platform.digital_twin.context_model import (
            AccessScopeHashInput,
            TrustedAccessContext,
        )

        assert isinstance(old_access, TrustedAccessContext)
        value = old_access.model_dump(mode="json")
        value.pop("identity")
        value["permitted_relation_ids"] = []
        env.policy.access = _access(AccessScopeHashInput.model_validate(value), decision_id="narrow-current")
    with pytest.raises(DtContextValidationError):
        await configured.save_source_tool_change(production.basis, proposed,
            observation_receipt_id="map-read", receipt_id="accepted-dt", operation="dt_context")
    assert await count(configured, "state_deltas") == 0
    env.policy.current_denied = False
    env.policy.access = old_access
    receipt = await configured.save_source_tool_change(production.basis, proposed,
        observation_receipt_id="map-read", receipt_id="accepted-dt", operation="dt_context")
    assert (await configured.state_at(receipt.after)).routing_metadata.retrieval_count == 1
    assert (await read_saved_tool_result(configured, "accepted-dt")).production == production


async def test_two_distinct_commands_cannot_consume_one_production_twice(store: PostgresStore) -> None:
    case = await sop_case(store)
    production = await make_source_store(case.store).observe_sop("procedure-read", "original", case.input)
    results = await asyncio.gather(*(
        case.store.save_source_tool_change(case.input.state,
            command(case.state, production, identity=f"delta-{i}"),
            observation_receipt_id="procedure-read", receipt_id=f"command-{i}", operation="sop_applicability")
        for i in range(2)
    ), return_exceptions=True)
    assert sum(isinstance(value, StateVersionConflictError) for value in results) == 1
    assert sum(not isinstance(value, BaseException) for value in results) == 1
    assert await count(case.store, "state_deltas") == 1
    assert await count(case.store, "accepted_delta_artifacts") == 1


async def test_source_command_requires_a_saved_read_proof(store: PostgresStore) -> None:
    from incident_platform.sop.evaluation import SopEvaluationValidationError
    from incident_platform.sop.evaluation_model import SopEvaluation

    case = await sop_case(store)
    production = await make_source_store(case.store).observe_sop("procedure-read", "original", case.input)
    assert isinstance(production.artifact, SopEvaluation)
    proposed = command(case.state, production, "sop_missing")
    with pytest.raises(SopEvaluationValidationError):
        await case.store.commit_sop_missing_delta(case.input.state, proposed, production.artifact,
                                                 receipt_id="old-source-only")
    assert await count(case.store, "state_deltas") == 0
    # A generic tool command can run without creating a source access record.
    await case.store.commit_delta(case.input.state, proposed, receipt_id="generic")
    assert await count(case.store, "state_deltas") == 1
    assert await case.store.accepted_artifact("generic") is None
    with pytest.raises(PersistenceError, match="actual State receipt"):
        await read_saved_tool_result(case.store, "generic")
    with pytest.raises(PersistenceError, match="another command mode"):
        await case.store.save_source_tool_change(case.input.state, proposed,
            observation_receipt_id="procedure-read", receipt_id="generic", operation="sop_missing")
