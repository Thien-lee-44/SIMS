"""Actual PostgreSQL source-tool commands, immutable n-bound audits and recovery."""

import pytest
from conftest import Database
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.persistence import PostgresStore
from incident_platform.state.delta import parse_state_delta
from incident_platform.state.model import IncidentState
from test_associations import sop_case
from test_owned_observations import owner
from test_owned_tool_commands import command as owned_command
from test_transactions import count


async def test_applicability_command_recomputes_source_and_retains_original_basis(
    store: PostgresStore,
) -> None:
    case = await sop_case(store, known_binding=True)
    production = await owner(case.store).observe_sop("produced", "produced-evaluation", case.input)
    command = owned_command(case.state, production)
    receipt = await case.store.commit_owned_source_tool_delta(case.input.state, command,
        observation_receipt_id=production.receipt_id, operation="sop_applicability", receipt_id="applicability")
    artifact = await case.store.accepted_artifact(receipt.receipt_id)
    assert artifact is not None and artifact.artifact == production.artifact
    assert artifact.artifact.input.state == receipt.before
    assert artifact.artifact.input.state != receipt.after
    assert await count(case.store, "accepted_delta_artifacts") == 1
    assert await case.store.commit_owned_source_tool_delta(case.input.state, command,
        observation_receipt_id=production.receipt_id, operation="sop_applicability", receipt_id="applicability") == receipt
    assert (await case.store.state_at(receipt.after)).routing_metadata.retrieval_count == 1


async def test_applicability_command_rejects_claim_not_from_verified_evaluation(
    store: PostgresStore,
) -> None:
    case = await sop_case(store)
    production = await owner(case.store).observe_sop("produced", "produced-evaluation", case.input)
    document = owned_command(case.state, production).model_dump(mode="json")
    document["changes"][0]["sop_applicability"]["applicability"] = "applicable"
    document["changes"][0]["sop_applicability"]["reason"] = "Not independently recomputed."
    with pytest.raises(ValueError):
        await case.store.commit_owned_source_tool_delta(case.input.state, parse_state_delta(document),
            observation_receipt_id=production.receipt_id, operation="sop_applicability", receipt_id="bad-step")
    assert await count(case.store, "accepted_delta_artifacts") == 0
    assert await case.store.current_state(case.state.run_id, case.state.incident_id) == case.state


async def test_source_tool_application_and_independent_process_recover_original_audit(database: Database) -> None:
    import asyncio
    import json
    import os
    import subprocess
    import sys
    from itertools import count

    from incident_platform.experiments.b2 import evidence_registration_delta
    from incident_platform.experiments.source_tool_model import SourceToolSelection
    from incident_platform.experiments.state_tool_application import (
        StateToolApplication,
        StateToolSources,
    )
    from incident_platform.experiments.tool_state import DurableToolStateSession
    from incident_platform.inference.model import RunContext, ToolDeclaration
    from incident_platform.output.full_validator import ExecutionCounts
    from incident_platform.sop.evaluation_sources import EvaluationInput
    from incident_platform.state.binding import bind_incident_state
    from incident_platform.state.delta import DeltaActor
    from incident_platform.state.loader import parse_incident_state
    from incident_platform.state.model import EvidenceReference
    from incident_platform.tools.model import ToolExecution
    from persistence_fixtures import snapshot_bytes
    from sop_engine_fixtures import evidence, setup
    from test_action_trace_runtime import new_session
    from test_associations import installed, register_record
    from test_common_output3 import raw_setup
    from trace_fixtures import trace_doc

    store = installed(database.store)
    record = evidence({"samples": [{"flag": True}]})
    sources, initial_document, original_input = setup([record])
    initial_document["evidence_refs"] = []
    initial = parse_incident_state(initial_document)
    await register_record(store, record)
    await store.retain_source("tool-sop", next(iter(sources.sops.values())))
    await store.register_incident(snapshot_bytes(initial, "tool-initial", None))
    registration = evidence_registration_delta(
        initial, DeltaActor(kind="service", actor_id="b2-state-builder", role=None),
        EvidenceReference(run_id=initial.run_id, evidence_id=record["evidence_id"]),
        delta_id="tool-registration", created_at="2026-10-24T10:00:00Z",
    )
    registered = await store.commit_delta(bind_incident_state(initial), registration,
                                          receipt_id="tool-registration")
    session = await DurableToolStateSession.recover(
        store, snapshot_id="tool-initial", target=registered.after, receipt_ids=("tool-registration",)
    )

    async def factory(state: IncidentState, contexts: tuple[DtContext, ...]) -> StateToolSources:
        document = original_input.model_dump(mode="json")
        document["state"] = bind_incident_state(state).model_dump(mode="json")
        selection = EvaluationInput.model_validate(document)
        return StateToolSources(await store.sop_source_reader(selection), {"sop-main": selection},
                                None, {}, lambda context: None)

    _env, _output, _context, acceptance, _assessor = raw_setup()
    template = trace_doc(sealed=False)
    template.update(run_id=initial.run_id, incident_id=initial.incident_id)
    ids = count()
    from incident_platform.experiments.owned_tool_sources import (
        SelectedObservationOwner,
    )
    from incident_platform.persistence.associations import SopResolverIdentity
    from incident_platform.persistence.observations import SourceObservationStore
    observations = SourceObservationStore(store.engine, sop_resolver=SopResolverIdentity(
        sources.resolver_id, sources.resolver_rules_version), dt_verification=None)
    app = StateToolApplication(observations=observations,
                               observation_owner=SelectedObservationOwner(observations), session=session, sources=factory, acceptance=acceptance,
                               new_id=lambda: f"tool-owned-{next(ids)}",
                               clock=lambda: "2026-10-24T10:00:00Z", trace=new_session(template))
    counts = ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0)
    for ordinal in range(2):
        turn = await app.prepare(counts)
        state = session.current_state
        definition = turn.registry.resolve(ToolDeclaration(name="source.sop.evaluate", version="1.0.0"))
        assert definition is not None
        result = await definition.handler(RunContext(run_id=state.run_id, incident_id=state.incident_id,
            trace_id="trace-1", state_version=state.state_version, role=None),
            SourceToolSelection(resource_id="sop-main"))
        await app.consume(ToolExecution(f"tool-{ordinal}", "succeeded", result, None, True))
        assert len((await app.prepare(counts)).context.sop_evaluations) == 1
        assert session.current_state.routing_metadata.retrieval_count == ordinal + 1
    target = bind_incident_state(session.current_state)
    assert target.state_version == 3
    assert len(session.history.audit_artifacts) == 2
    from test_transactions import count as count_rows
    assert await count_rows(store, "source_observations") == 4
    assert session.history.audit_artifacts[0].artifact.input.state.state_version == 1
    script = '''
import asyncio,json,os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.experiments.tool_state import recover_tool_history
from incident_platform.state.binding import StateBinding,bind_incident_state
async def main():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],hide_parameters=True,
      connect_args={"server_settings":{"search_path":os.environ["TOOL_TEST_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        history=await recover_tool_history(store,snapshot_id="tool-initial",
          target=StateBinding.model_validate_json(os.environ["TOOL_TEST_TARGET"]),
          receipt_ids=tuple(json.loads(os.environ["TOOL_TEST_RECEIPTS"])))
        print(json.dumps({"target":bind_incident_state(history.current_state).model_dump(mode="json"),
          "audits":[a.artifact.input.state.state_version for a in history.audit_artifacts]}))
    finally:
        await store.close()
asyncio.run(main())
'''
    child_env = dict(os.environ, TEST_DATABASE_URL=database.url, TOOL_TEST_SCHEMA=database.schema,
                     TOOL_TEST_TARGET=target.model_dump_json(),
                     TOOL_TEST_RECEIPTS=json.dumps([r.receipt_id for r in session.history.receipts]))
    process = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", script], env=child_env,
                                      capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(process.stdout) == {"target": target.model_dump(mode="json"), "audits": [1, 2]}


async def test_common_b2_batch_archive_and_owned_restart_do_not_redispatch(database: Database, tmp_path) -> None:
    """Requires real PostgreSQL; simulation supplies model responses, not store authority."""
    from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
    from incident_platform.experiments.common_execution import execute_common_batch
    from incident_platform.experiments.common_plan import FrozenCommonPlan
    from incident_platform.experiments.common_runner import CommonAttemptEnvironment
    from incident_platform.experiments.owned_tool_sources import (
        SelectedObservationOwner,
    )
    from incident_platform.experiments.state_tool_application import (
        StateToolApplication,
        StateToolSources,
    )
    from incident_platform.experiments.output_config_identity import (
        config_hash_v5,
        shared_hash_v5,
    )
    from incident_platform.experiments.output_execution_records import ExperimentConfigV5
    from incident_platform.persistence.associations import SopResolverIdentity
    from incident_platform.persistence.observations import SourceObservationStore
    from incident_platform.sop.evaluation_sources import (
        EvaluationInput,
        EvidenceSourceRef,
    )
    from incident_platform.state.binding import bind_incident_state
    from sop_engine_fixtures import setup
    from test_associations import installed
    from test_b1_pilot_runner import environment
    from test_common_output3 import raw_setup
    from test_common_runner import EngineeringReplies
    from tool_execution_fixtures import configured

    config, _source = configured("B2")
    document = config.model_dump(mode="json")
    document["common_factors"]["inference"]["limits"]["max_input_chars"] = 100_000
    document["common_factors"]["resources"]["inference_limits"]["max_input_chars"] = 100_000
    config = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(config).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(config).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    adapter = EngineeringReplies()
    base = environment(adapter)
    store = installed(database.store)
    sources, _state, selection = setup([])
    await store.retain_source("common-sop", next(iter(sources.sops.values())))
    observations = SourceObservationStore(store.engine, sop_resolver=SopResolverIdentity(
        sources.resolver_id, sources.resolver_rules_version), dt_verification=None)
    _raw, _output, _context, acceptance, assessor = raw_setup()
    assessor.status = "uncertain"

    async def state_application(context, session, trace):
        async def select(state, contexts):
            records = []
            for reference in state.evidence_refs:
                actual = await store.evidence(reference.run_id, reference.evidence_id)
                assert actual is not None
                records.append(actual.record)
            document = selection.model_dump(mode="json")
            document["state"] = bind_incident_state(state).model_dump(mode="json")
            document["evidence_sources"] = [EvidenceSourceRef(schema_id="evidence_record",
                schema_version=record.schema_version, run_id=state.run_id,
                evidence_id=record.evidence_id).model_dump(mode="json") for record in records]
            selected = EvaluationInput.model_validate(document)
            return StateToolSources(await store.sop_source_reader(selected), {"sop-main": selected}, None, {}, lambda value: None)
        return StateToolApplication(session=session, sources=select, observations=observations,
            observation_owner=SelectedObservationOwner(observations), acceptance=acceptance,
            new_id=base.new_id, clock=lambda: base.clock().isoformat(), trace=trace)

    def no_raw(*args):
        raise AssertionError("B2 must use the real State owner")

    env = CommonAttemptEnvironment(base.catalog, lambda: adapter, no_raw, state_application, store,
        base.replay_origin, base.new_id, base.clock, base.monotonic)
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))
    checkpoints = CommonCheckpointStore(tmp_path / "authority", env)
    completed = await execute_common_batch(plan, env, checkpoint_store=checkpoints,
                                            bundle_directory=tmp_path / "bundles")
    attempt = completed.verified.attempts[0]
    assert attempt.record.execution_status == "completed"
    assert attempt.record.state_commit_status == "confirmed_durable"
    assert attempt.observation_receipt_ids and attempt.state_receipt_ids
    assert await count(store, "source_observations") == 2
    assert attempt.record.final_basis.state.state_version == attempt.execution.tool_updates[0].after.state_version
    assert (await store.state_at(attempt.record.final_basis.state)).routing_metadata.retrieval_count == 1
    assert await count(store, "accepted_delta_artifacts") == 1
    assert len(adapter.received) == 2
    restarted = await execute_common_batch(plan, env,
        checkpoint_store=CommonCheckpointStore(tmp_path / "authority", env), bundle_directory=tmp_path / "bundles")
    assert restarted.manifest_sha256 == completed.manifest_sha256
    assert len(adapter.received) == 2
