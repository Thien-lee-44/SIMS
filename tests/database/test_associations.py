"""Real source recomputation, atomic typed associations and temporal SOP history."""

import asyncio
import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass

import pytest
from conftest import Database
from incident_platform.digital_twin.context import (
    DtContextValidationError,
    dt_context_json_bytes,
)
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.evidence.model import EvidenceKind
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    validated_evidence_identity,
)
from incident_platform.persistence import (
    DtVerificationDependencies,
    PersistenceError,
    PostgresStore,
    SopResolverIdentity,
)
from incident_platform.persistence.records import document_bytes
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    hash_sop_evaluation,
    parse_sop_evaluation,
    sop_evaluation_json_bytes,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.state import (
    IncidentState,
    StateDelta,
    dump_incident_state,
    parse_incident_state,
)
from incident_platform.state.binding import bind_incident_state
from incident_state_test_data import delta, initial_state, ref
from sop_definition_test_data import (
    Doc,  # Test JSON can contain several value types.
)
from sop_evaluation_test_setup import (
    Sources,
    definition,
    evidence,
    existing_input,
    json_bytes,
    setup,
)
from sqlalchemy import event, text
from state_storage_test_data import counter_delta, saved_state_bytes
from state_storage_test_data import evidence as make_sample_delivery
from test_digital_twin_context import Environment, _environment
from test_digital_twin_state_integration import change as dt_change
from test_sop_state_integration import addition, resolution
from test_state_transactions import count


def installed(store: PostgresStore) -> PostgresStore:
    return PostgresStore(
        store.engine,
        sop_resolver=SopResolverIdentity(
            Sources.resolver_id, Sources.source_rules
        ),
    )


async def register_record(store: PostgresStore, document: Doc) -> None:
    record = load_evidence_json(json_bytes(document))
    accepted = AcceptedEvidence(record, make_sample_delivery(record.evidence_id).delivery)
    await store.register(accepted, validated_evidence_identity(record)[1])


@dataclass
class SopCase:
    store: PostgresStore
    state: IncidentState
    input: EvaluationInput
    evaluation: SopEvaluation
    delta: StateDelta


async def sop_case(store: PostgresStore, *, known_binding: bool = False) -> SopCase:
    sop = definition()
    if known_binding:
        other = deepcopy(sop["steps"][0]["requirements"][0])
        other["requirement_id"] = "req-unanswered"
        other["source_specs"][0]["source_id"] = "absent-source"
        other["source_specs"] = other["source_specs"][:1]
        sop["steps"][0]["requirements"].append(other)
    record = evidence(
        {"samples": [{"flag": True}]} if known_binding else {"samples": [{}]}
    )
    sources, document, inp = setup([record], sop=sop)
    store = installed(store)
    await register_record(store, record)
    await store.register_source("registered-sop", next(iter(sources.sops.values())))
    state = parse_incident_state(document)
    await store.register_incident(saved_state_bytes(state, "initial", None))
    reader = await store.sop_source_reader(inp)
    evaluation = evaluate_sop(
        "eval-open", inp, saved_state=state, source_reader=reader
    )
    command = delta(0, [addition(p) for p in evaluation.missing_item_proposals])
    return SopCase(store, state, inp, evaluation, command)


async def dt_case(
    store: PostgresStore, *, register_source: bool = True
) -> tuple[PostgresStore, Environment, DtContext, StateDelta]:
    state = initial_state()
    env = _environment(state=bind_incident_state(state))
    env.sources.state = state
    context = env.service.retrieve(env.query)
    env.sources.save_context(context)

    def unused_factory() -> str:
        raise AssertionError("saved verification must not generate a clock or ID")

    store = PostgresStore(
        store.engine,
        dt_verification=DtVerificationDependencies(
            env.sources, env.policy, unused_factory, unused_factory
        ),
    )
    await store.register_incident(saved_state_bytes(state, "initial", None))
    if register_source:
        await store.register_source("registered-dt", document_bytes(env.building_map))
    return store, env, context, delta(0, [dt_change(context)])


async def test_sop_acceptance_is_source_recomputed_atomic_and_exactly_retryable(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    store = case.store
    # An imported candidate remains inspection-only, even with identical ID/hash.
    await store.save_artifact(
        "inspection-evaluation", document_bytes(case.evaluation)
    )
    history = (await store.sop_source_reader(case.input)).history_for(case.input.state)
    assert history.for_requirement(case.input.item_bindings[0].requirement_ref) == ()
    assert await store.accepted_artifact("absent") is None
    receipt = await store.commit_sop_missing_delta(
        case.input.state, case.delta, case.evaluation, receipt_id="sop-accepted"
    )
    accepted = await store.accepted_artifact("sop-accepted")
    assert accepted is not None and accepted.receipt == receipt
    assert sop_evaluation_json_bytes(
        accepted.artifact
    ) == sop_evaluation_json_bytes(case.evaluation)
    assert accepted.reference.artifact_hash == hash_sop_evaluation(case.evaluation)
    assert await count(store, "accepted_delta_artifacts") == 1
    assert await count(store, "accepted_sop_item_bindings") == 1
    await store.commit_delta(receipt.after, counter_delta(1), receipt_id="later")
    assert (
        await store.commit_sop_missing_delta(
            case.input.state, case.delta, case.evaluation, receipt_id="sop-accepted"
        )
        == receipt
    )
    assert await store.accepted_artifact("later") is None
    different = parse_sop_evaluation(
        case.evaluation.model_copy(update={"evaluation_id": "different"})
    )
    with pytest.raises(PersistenceError, match="another command mode"):
        await store.commit_sop_missing_delta(
            case.input.state, case.delta, different, receipt_id="sop-accepted"
        )
    with pytest.raises(PersistenceError, match="another command mode"):
        await store.commit_delta(
            case.input.state, case.delta, receipt_id="sop-accepted"
        )


async def test_generic_commit_cannot_be_retroactively_promoted(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    await case.store.commit_delta(case.input.state, case.delta, receipt_id="generic")
    with pytest.raises(PersistenceError) as caught:
        await case.store.commit_sop_missing_delta(
            case.input.state, case.delta, case.evaluation, receipt_id="generic"
        )
    assert caught.value.code == "RECEIPT_MODE_CONFLICT"
    assert await count(store, "accepted_delta_artifacts") == 0


async def test_accepted_source_history_stays_with_its_saved_state_version(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    store = case.store
    opened = await store.commit_sop_missing_delta(
        case.input.state, case.delta, case.evaluation, receipt_id="open"
    )
    answer = evidence({"samples": [{"flag": False}]}, suffix="b", source="synthetic-a")
    await register_record(store, answer)
    added = await store.commit_delta(
        opened.after,
        delta(
            1, [{"op": "add_evidence_ref", "evidence_ref": ref(answer["evidence_id"])}]
        ),
        receipt_id="answer-evidence",
    )
    current = await store.state_at(added.after)
    raw = existing_input(
        case.input, case.evaluation, dump_incident_state(current)
    ).model_dump(mode="json")
    raw["evidence_sources"].append(
        {
            "schema_id": EvidenceKind.RECORD,
            "run_id": current.run_id,
            "evidence_id": answer["evidence_id"],
        }
    )
    inp = EvaluationInput.model_validate(raw)
    reader = await store.sop_source_reader(inp)
    evaluation = evaluate_sop(
        "eval-answer", inp, saved_state=current, source_reader=reader
    )
    item_id = case.input.item_bindings[0].missing_information_id
    closed = await store.commit_sop_missing_delta(
        added.after,
        delta(2, [resolution(item_id, answer["evidence_id"])]),
        evaluation,
        receipt_id="close",
    )
    await store.commit_delta(closed.after, counter_delta(3), receipt_id="newer")
    assert (
        await store.current_state(current.run_id, current.incident_id)
    ).state_version == 4

    # input 0 / accepted 1 is absent at 0, input 2 / accepted 3 is absent at 2.
    for original, state in [(case.evaluation, case.state), (evaluation, current)]:
        detached = await store.sop_source_reader(original.input)
        recomputed = recompute_sop_evaluation(
            original, saved_state=state, source_reader=detached
        )
        assert sop_evaluation_json_bytes(
            recomputed
        ) == sop_evaluation_json_bytes(original)
    history = (await store.sop_source_reader(inp)).history_for(inp.state)
    assert len(history.for_requirement(inp.item_bindings[0].requirement_ref)) == 1
    assert len(history.for_missing_id(item_id)) == 1
    assert (
        history.evaluation_json((await store.accepted_artifact("close")).reference)
        is None
    )
    with pytest.raises(PersistenceError, match="another State"):
        reader.history_for(closed.after)


async def test_every_input_binding_is_indexed_even_when_known_and_not_emitted(
    store: PostgresStore,
) -> None:
    case = await sop_case(store, known_binding=True)
    assert len(case.evaluation.input.item_bindings) == 2
    assert len(case.evaluation.missing_item_links) == 1
    receipt = await case.store.commit_sop_missing_delta(
        case.input.state, case.delta, case.evaluation, receipt_id="mixed"
    )
    inp = EvaluationInput.model_validate(
        {
            **case.input.model_dump(mode="json"),
            "state": receipt.after.model_dump(mode="json"),
        }
    )
    history = (await case.store.sop_source_reader(inp)).history_for(inp.state)
    known = case.input.item_bindings[0]
    assert len(history.for_requirement(known.requirement_ref)) == 1
    assert len(history.for_missing_id(known.missing_information_id)) == 1
    assert await count(store, "accepted_sop_item_bindings") == 2


@pytest.mark.parametrize("tamper", ["question", "source-hash", "resolver", "scope"])
async def test_candidate_claims_cannot_replace_actual_sources_or_full_state(
    store: PostgresStore,
    tamper: str,
) -> None:
    case = await sop_case(store)
    raw = case.evaluation.model_dump(mode="json")
    if tamper == "question":
        raw["missing_item_proposals"][0]["question"] = "Forged question."
    elif tamper == "source-hash":
        raw["input"]["sop_sources"][0]["artifact_hash"]["value"] = "0" * 64
    elif tamper == "resolver":
        raw["input"]["resolver_id"] = "request-selected-resolver"
    else:
        raw["input"]["state"]["run_id"] = "another-run"
    with pytest.raises((SopEvaluationValidationError, PersistenceError)):
        candidate = parse_sop_evaluation(raw)
        await case.store.commit_sop_missing_delta(
            case.input.state, case.delta, candidate, receipt_id="rejected"
        )
    assert await count(store, "accepted_delta_artifacts") == 0
    assert await count(store, "state_deltas") == 0


@pytest.mark.parametrize("kind", ["sop", "dt"])
async def test_late_association_failure_rolls_back_delta_head_receipt_and_all_indexes(
    store: PostgresStore,
    kind: str,
) -> None:
    if kind == "sop":
        case = await sop_case(store)
        configured = case.store

        async def commit() -> None:
            await configured.commit_sop_missing_delta(
                case.input.state, case.delta, case.evaluation, receipt_id="rollback"
            )

        failing_table = "accepted_sop_item_bindings"
    else:
        configured, env, context, command = await dt_case(store)

        async def commit() -> None:
            await configured.commit_dt_context_delta(
                env.query.state,
                command,
                env.sources.save_context(context),
                receipt_id="rollback",
            )

        failing_table = "accepted_delta_artifacts"

    def fail(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        if statement.startswith("INSERT INTO " + failing_table):
            raise RuntimeError("injected association failure")

    event.listen(store.engine.sync_engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(RuntimeError, match="injected association"):
            await commit()
    finally:
        event.remove(store.engine.sync_engine, "before_cursor_execute", fail)
    for name in (
        "state_deltas",
        "commit_receipts",
        "accepted_delta_artifacts",
        "accepted_sop_item_bindings",
    ):
        assert await count(store, name) == 0
    assert await count(store, "state_versions") == 1


async def test_digital_twin_commit_checks_saved_map_and_current_policy(
    store: PostgresStore,
) -> None:
    store, env, context, command = await dt_case(store)
    reference = env.sources.save_context(context)
    # These alternate application source methods must never substitute DB sources.
    env.sources.map_document = None
    env.sources.state = None
    receipt = await store.commit_dt_context_delta(
        env.query.state, command, reference, receipt_id="dt-accepted"
    )
    accepted = await store.accepted_artifact("dt-accepted")
    # Declared graph sets are sorted by their JSON bytes during durable round-trip.
    assert dt_context_json_bytes(accepted.artifact) == dt_context_json_bytes(context)
    assert accepted.reference == reference
    assert accepted.receipt == receipt
    assert await count(store, "accepted_sop_item_bindings") == 0
    assert env.policy.calls == ["authorize", "historical"]
    assert env.sources.calls.count("context") == 1
    # Acknowledgement of exact past acceptance does not issue a current permission.
    env.policy.recorded = None
    env.sources.contexts.clear()
    assert (
        await store.commit_dt_context_delta(
            env.query.state, command, reference, receipt_id="dt-accepted"
        )
        == receipt
    )
    assert env.policy.calls == ["authorize", "historical"]


@pytest.mark.parametrize(
    "missing", ["building_map", "permission", "context", "hash", "state"]
)
async def test_dt_missing_or_wrong_sources_reject_without_partial_commit(
    store: PostgresStore,
    missing: str,
) -> None:
    configured, env, context, command = await dt_case(
        store, register_source=missing != "building_map"
    )
    reference = env.sources.save_context(context)
    if missing == "permission":
        env.policy.recorded = None
    elif missing == "context":
        env.sources.contexts.clear()
    elif missing == "hash":
        reference = reference.model_copy(
            update={
                "artifact_hash": reference.artifact_hash.model_copy(
                    update={"value": "0" * 64}
                )
            }
        )
    elif missing == "state":
        other = initial_state().model_copy(update={"hypotheses": ()})
        env.sources.contexts[context.context_id] = context.model_copy(
            update={
                "query": context.query.model_copy(
                    update={"state": bind_incident_state(other)}
                )
            }
        )
    with pytest.raises(DtContextValidationError):
        await configured.commit_dt_context_delta(
            env.query.state, command, reference, receipt_id="dt-rejected"
        )
    assert await count(store, "state_deltas") == 0
    assert await count(store, "accepted_delta_artifacts") == 0


@pytest.mark.parametrize(
    "target", ["document", "hash_value", "input_hash", "binding-index"]
)
async def test_accepted_content_and_history_indexes_are_revalidated(
    store: PostgresStore,
    target: str,
) -> None:
    case = await sop_case(store)
    receipt = await case.store.commit_sop_missing_delta(
        case.input.state, case.delta, case.evaluation, receipt_id="tamper"
    )
    # Database administrators can corrupt storage; this is a detection probe,
    # never a production bypass of append-only protection.
    async with store.engine.begin() as connection:
        await connection.execute(text("SET LOCAL session_replication_role = replica"))
        if target == "binding-index":
            await connection.execute(text("DELETE FROM accepted_sop_item_bindings"))
        elif target == "input_hash":
            await connection.execute(
                text(
                    "UPDATE state_versions SET state_hash = :hash WHERE state_version = 0"
                ),
                {"hash": "0" * 64},
            )
        elif target == "document":
            await connection.execute(
                text("UPDATE accepted_delta_artifacts SET document = :raw"),
                {"raw": b"corrupt"},
            )
        else:
            await connection.execute(
                text("UPDATE accepted_delta_artifacts SET hash_value = :hash"),
                {"hash": "0" * 64},
            )
    with pytest.raises(PersistenceError):
        if target in {"binding-index", "input_hash"}:
            current_input = EvaluationInput.model_validate(
                {
                    **case.input.model_dump(mode="json"),
                    "state": receipt.after.model_dump(mode="json"),
                }
            )
            await case.store.sop_source_reader(current_input)
        else:
            await case.store.accepted_artifact("tamper")


async def test_verified_association_and_history_survive_a_separate_interpreter_restart(
    database: Database,
) -> None:
    case = await sop_case(database.store)
    receipt = await case.store.commit_sop_missing_delta(
        case.input.state, case.delta, case.evaluation, receipt_id="restart-association"
    )
    await case.store.close()
    child = r"""
import asyncio, json, os, sys
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore, SopResolverIdentity
async def run():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],connect_args={"server_settings":{"search_path":os.environ["TEST_DB_SCHEMA"]}})
    store=PostgresStore(engine,sop_resolver=SopResolverIdentity(sys.argv[1], sys.argv[2]))
    try:
        accepted=await store.accepted_artifact("restart-association")
        inp=accepted.artifact.input
        reader=await store.sop_source_reader(inp)
        history=reader.history_for(inp.state)
        print(json.dumps({"hash":accepted.reference.artifact_hash.value,"position":accepted.receipt.after.state_version,"prior":len(history.for_missing_id(inp.item_bindings[0].missing_information_id))}))
    finally:
        await store.close()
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
        "hash": hash_sop_evaluation(case.evaluation).value,
        "position": receipt.after.state_version,
        "prior": 0,
    }


@pytest.mark.parametrize("scope", ["run_id", "incident_id"])
async def test_accepted_source_history_stays_with_its_run(
    store: PostgresStore,
    scope: str,
) -> None:
    case = await sop_case(store)
    await case.store.commit_sop_missing_delta(
        case.input.state, case.delta, case.evaluation, receipt_id="first-namespace"
    )
    other = parse_incident_state(
        {
            **dump_incident_state(initial_state()),
            scope: "other-namespace",
        }
    )
    await store.register_incident(saved_state_bytes(other, "other-root", None))
    other_input = EvaluationInput.model_validate(
        {
            **case.input.model_dump(mode="json"),
            "state": bind_incident_state(other).model_dump(mode="json"),
            "evidence_sources": [],
        }
    )
    history = (await case.store.sop_source_reader(other_input)).history_for(
        other_input.state
    )
    assert history.for_requirement(case.input.item_bindings[0].requirement_ref) == ()
    assert (
        history.for_missing_id(case.input.item_bindings[0].missing_information_id) == ()
    )


async def test_denied_recorded_permission_never_reads_the_dt_source(
    store: PostgresStore,
) -> None:
    configured, env, context, command = await dt_case(store)
    env.policy.recorded = None
    source_reads = []

    def observe(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        if "JOIN source_versions" in statement:
            source_reads.append(statement)

    event.listen(store.engine.sync_engine, "before_cursor_execute", observe)
    try:
        with pytest.raises(DtContextValidationError):
            await configured.commit_dt_context_delta(
                env.query.state,
                command,
                env.sources.save_context(context),
                receipt_id="denied",
            )
    finally:
        event.remove(store.engine.sync_engine, "before_cursor_execute", observe)
    assert source_reads == []
    assert await count(store, "state_deltas") == 0


async def test_two_typed_commands_race_without_a_detached_association(
    store: PostgresStore,
) -> None:
    from incident_platform.persistence import StateCommitReceipt
    from incident_platform.state import StateVersionConflictError

    case = await sop_case(store)
    outcomes = await asyncio.gather(
        *(
            case.store.commit_sop_missing_delta(
                case.input.state,
                case.delta.model_copy(update={"delta_id": f"typed-{i}"}),
                case.evaluation,
                receipt_id=f"race-{i}",
            )
            for i in range(2)
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(value, StateCommitReceipt) for value in outcomes) == 1
    assert sum(isinstance(value, StateVersionConflictError) for value in outcomes) == 1
    assert await count(store, "commit_receipts") == 1
    assert await count(store, "accepted_delta_artifacts") == 1
    assert await count(store, "accepted_sop_item_bindings") == 1
