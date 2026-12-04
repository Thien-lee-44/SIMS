"""Saved run history is checked against the sources selected for that run."""

import json
from dataclasses import replace

import pytest
from test_batch_archive_validation import selected
from test_raw_evidence_workflow import ProcedureSampleReplies, installed

from incident_platform.contracts.baselines import B1, B2
from incident_platform.experiments.runs.run_tool_cases import (
    InMemoryCommonAttemptLog,
    run_common_attempt,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.check_saved_tool_runs import verify_common_attempt
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.inference.model import RunContext
from incident_platform.persistence.errors import SOURCE_READ_RECORD_MISMATCH
from incident_platform.tools.state_source_tools import StateToolApplication
from incident_platform.tools.tool_state import DurableToolStateSession
from incident_platform.tracing.session import TraceSession


@pytest.mark.parametrize("change", ["missing_input", "extra_input", "record_prefix", "raw_state_selector",
    "raw_basis", "context_counts", "payload_scope", "request_bytes", "resource", "source_material"])
async def test_replay_rejects_changed_lookup_inputs_without_dispatch_or_rewriting(change):
    config, _ = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    original = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    attempt = original
    if change == "missing_input":
        inputs = dict(attempt.inputs)
        inputs.pop(next(iter(inputs)))
        attempt = replace(attempt, inputs=inputs)
    elif change == "extra_input":
        attempt = replace(attempt, inputs={**attempt.inputs, "unknown:tool_result": b"{}"})
    elif change == "record_prefix":
        attempt = replace(attempt, stored_evidence=attempt.stored_evidence[:-1])
    elif change == "raw_state_selector":
        attempt = replace(attempt, initial_saved_state_id="unexpected_saved_state")
    elif change == "raw_basis":
        attempt = replace(attempt, record=attempt.record.model_copy(update={"final_basis": None}))
    elif change == "context_counts":
        context = attempt.execution.request_contexts[0]
        context = context.model_copy(update={"counts": context.counts.model_copy(update={"agent_call_count": 1})})
        attempt = replace(attempt, execution=attempt.execution.model_copy(update={
            "request_contexts": (context, *attempt.execution.request_contexts[1:])}))
    elif change == "payload_scope":
        scope = attempt.execution.payload_scopes[0]
        scope = scope.model_copy(update={"sop_steps": attempt.execution.payload_scopes[-1].sop_steps})
        attempt = replace(attempt, execution=attempt.execution.model_copy(update={
            "payload_scopes": (scope, *attempt.execution.payload_scopes[1:])}))
    elif change == "request_bytes":
        key = attempt.execution.requests[0].call_id + ":inference_request"
        attempt = replace(attempt, inputs={**attempt.inputs, key: b"{}"})
    elif change == "resource":
        reference = attempt.execution.tools[0].result_ref
        key = reference.input_id + ":" + reference.representation
        document = json.loads(attempt.inputs[key])
        document["resource_id"] = "not-selected-resource"
        attempt = replace(attempt, inputs={**attempt.inputs, key: json.dumps(document).encode()})
    else:
        attempt = replace(attempt, source_material=())
    calls = assessor.calls
    with pytest.raises(ExportIntegrityError):
        await verify_common_attempt(config, attempt, env)
    assert len(adapter.received) == 2 and assessor.calls == calls
    assert original.record.execution_status == RUN_COMPLETED


async def test_state_recovery_requires_the_saved_write_record():
    from state_command_test_setup import setup_state_commands

    config, env, adapter, store, observations, assessor = setup_state_commands()
    original = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    identity = original.observation_receipt_ids[0]
    saved = observations.records.pop(identity)
    before = assessor.calls
    from incident_platform.persistence import PersistenceError
    with pytest.raises(PersistenceError) as caught:
        await verify_common_attempt(config, original, env)
    assert caught.value.code == SOURCE_READ_RECORD_MISMATCH
    observations.records[identity] = saved
    assert len(adapter.received) == 2 and assessor.calls == before and len(store.audit) == 1


@pytest.mark.parametrize("fault", ["duplicate_ids", "missing_receipt", "foreign_receipt", "wrong_basis",
    "wrong_policy", "missing_evidence", "wrong_position", "raw_basis", "stale_selector", "receipt_selector"])
async def test_restart_rejects_a_changed_source_scope_or_selection(fault):
    from state_command_test_setup import setup_state_commands

    config, env, adapter, store, observations, _assessor = setup_state_commands()
    original_factory = env.state_application
    applications = []
    async def open_state_application(
        context: RunContext, session: DurableToolStateSession, trace: TraceSession
    ) -> StateToolApplication:
        app = await original_factory(context, session, trace)
        applications.append(app)
        return app
    env = replace(env, state_application=open_state_application)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    app = applications[0]
    context = attempt.execution.request_contexts[-1]
    ids = attempt.observation_receipt_ids
    position = "current"
    if fault == "duplicate_ids":
        ids = (*ids, ids[0])
    elif fault == "missing_receipt":
        observations.records.pop(ids[-1])
    elif fault == "foreign_receipt":
        receipt = observations.records[ids[-1]]
        observations.records[ids[-1]] = replace(receipt, basis=receipt.basis.model_copy(update={"incident_id": "other"}))
    elif fault == "wrong_basis":
        context = attempt.execution.request_contexts[0]
    elif fault == "wrong_policy":
        context = context.model_copy(update={"bundle": context.bundle.model_copy(update={"assessor_timeout_ms": 999})})
    elif fault == "missing_evidence":
        context = context.model_copy(update={"evidence_sources": ()})
    elif fault == "wrong_position":
        position = "implicit"
    elif fault == "raw_basis":
        from test_shared_output_acceptance import raw_setup
        context = raw_setup()[2]
    elif fault == "stale_selector":
        source = app._sources
        async def stale(state, contexts):
            selected = await source(state, contexts)
            values = {key: value.model_copy(update={"state": attempt.execution.request_contexts[0].basis.state})
                      for key, value in selected.evaluations.items()}
            return replace(selected, evaluations=values)
        app._sources = stale
    else:
        receipt = observations.records[ids[-1]]
        observations.records[ids[-1]] = replace(receipt, receipt_id="other")
    with pytest.raises((ValueError, TypeError)):
        await app.verified_replay_context(context, ids, position=position)
    assert len(adapter.received) == 2 and len(store.audit) == 1


@pytest.mark.parametrize("fault", ["artifact", "profile", "request_shape", "request_selector", "resource"])
async def test_source_read_requires_the_original_full_request_and_settings(fault):
    from state_command_test_setup import setup_state_commands

    config, env, adapter, store, observations, _assessor = setup_state_commands()
    factory = env.state_application
    apps = []
    async def open_state_application(
        context: RunContext, session: DurableToolStateSession, trace: TraceSession
    ) -> StateToolApplication:
        value = await factory(context, session, trace)
        apps.append(value)
        return value
    env = replace(env, state_application=open_state_application)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    update = attempt.execution.tool_updates[0]
    from incident_platform.tools.source_contracts import SourceToolObservation
    reference = attempt.execution.tools[0].result_ref
    observation = SourceToolObservation.model_validate_json(attempt.inputs[reference.input_id + ":" + reference.representation])
    receipts = tuple(observations.records[i] for i in attempt.observation_receipt_ids)
    receipt = observations.records[update.original_receipt_id]
    profile = config.common_factors.resources.source_profile
    if fault == "artifact":
        receipt = replace(receipt, artifact=receipts[-1].artifact)
    elif fault == "profile":
        profile = profile.model_copy(update={"sop": ()})
    elif fault == "request_shape":
        receipt = replace(receipt, request_document=b"[]")
    elif fault == "request_selector":
        value = json.loads(receipt.request_document)
        value["input"]["targets"] = []
        receipt = replace(receipt, request_document=json.dumps(value).encode())
    else:
        observation = observation.model_copy(update={"resource_id": "not-selected"})
    with pytest.raises((ValueError, TypeError)):
        await apps[0].check_selected_observations(observation, receipt, receipts, profile)
    assert len(adapter.received) == 2 and len(store.audit) == 1


async def test_archive_check_rejects_changes_to_saved_inputs_during_review():
    config, _ = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    original = assessor.assess
    async def changed(*args, **kwargs):
        result = await original(*args, **kwargs)
        attempt.inputs["callback-injected:tool_result"] = b"{}"
        return result
    assessor.assess = changed
    with pytest.raises(ExportIntegrityError, match="saved attempt changed"):
        await verify_common_attempt(config, attempt, env)
    assert len(adapter.received) == 2


@pytest.mark.parametrize("fault", ["duplicate_receipt", "missing_receipt", "foreign_receipt", "failed_tool", "raw_tool", "already_consumed"])
async def test_state_update_requires_a_saved_unused_source_result(fault):
    from state_command_test_setup import setup_state_commands
    from test_shared_output_acceptance import raw_setup

    from incident_platform.tools.model import ToolExecution
    from incident_platform.tools.source_contracts import SourceToolObservation

    config, env, adapter, store, observations, _assessor = setup_state_commands()
    factory, apps = env.state_application, []
    async def open_state_application(
        context: RunContext, session: DurableToolStateSession, trace: TraceSession
    ) -> StateToolApplication:
        app = await factory(context, session, trace)
        apps.append(app)
        return app
    attempt = await run_common_attempt(config, replace(env, state_application=open_state_application), InMemoryCommonAttemptLog())
    app = apps[0]
    ids = attempt.observation_receipt_ids
    if fault == "duplicate_receipt":
        with pytest.raises(ValueError, match="can appear only once"):
            await app.read_source_observations((*ids, ids[0]))
    elif fault in ("missing_receipt", "foreign_receipt"):
        if fault == "missing_receipt":
            observations.records.pop(ids[0])
        else:
            original = observations.records[ids[0]]
            observations.records[ids[0]] = replace(original, basis=original.basis.model_copy(update={"run_id": "other"}))
        with pytest.raises(ValueError, match="The original source receipt is missing or belongs to another run or incident[.]"):
            await app.read_source_observations(ids)
    else:
        observed = attempt.execution.tools[0]
        reference = observed.result_ref
        result = SourceToolObservation.model_validate_json(attempt.inputs[reference.input_id + ":" + reference.representation])
        status = "error" if fault == "failed_tool" else "succeeded"
        if fault == "raw_tool":
            read_setup, *_ = raw_setup()
            result = result.model_copy(update={"artifact": read_setup.evaluation})
        execution = ToolExecution(observed.action_id, status, result, None, True)
        with pytest.raises((ValueError, TypeError)):
            await app.consume(execution)
    assert len(adapter.received) == 2 and len(store.audit) == 1


@pytest.mark.parametrize("fault", ["extra_evidence", "unfinished_execution", "output_bytes", "source_targets", "tool_arguments", "tool_operation"])
async def test_replay_keeps_original_raw_inputs_and_never_promotes_changed_material(fault):
    from incident_platform.tools.source_contracts import SourceToolObservation

    config, _ = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    if fault == "extra_evidence":
        attempt = replace(attempt, stored_evidence=(*attempt.stored_evidence, attempt.stored_evidence[0]))
    elif fault == "unfinished_execution":
        attempt = replace(attempt, unconfirmed_source_read_id="unresolved")
    elif fault == "output_bytes":
        key = next(key for key in attempt.inputs if key.endswith(":structured_output"))
        attempt = replace(attempt, inputs={**attempt.inputs, key: b"{}"})
    elif fault == "source_targets":
        original = env.raw_application
        def changed(*args):
            app = original(*args)
            resource = app._sops["sop-main"]
            app._sops["sop-main"] = resource.model_copy(update={"step_ids": ("other",)})
            return app
        env = replace(env, raw_application=changed)
    else:
        ref = attempt.execution.tools[0].result_ref
        key = ref.input_id + ":" + ref.representation
        result = SourceToolObservation.model_validate_json(attempt.inputs[key])
        if fault == "tool_operation":
            value = result.model_copy(update={"operation": "sop_missing"})
        else:
            value = result.model_copy(update={"resource_id": "unknown"})
        attempt = replace(attempt, inputs={**attempt.inputs, key: value.model_dump_json().encode()})
    with pytest.raises(ExportIntegrityError):
        await verify_common_attempt(config, attempt, env)
    assert len(adapter.received) == 2
    assert assessor.calls == (2 if fault == "output_bytes" else 1)


@pytest.mark.parametrize("fault", ["missing_store", "missing_saved_state", "original_receipt", "refresh_receipt", "refresh_material", "command_operation"])
async def test_recovery_checks_both_original_and_reloaded_state_sources(fault):
    from state_command_test_setup import setup_state_commands

    config, env, adapter, store, _observations, assessor = setup_state_commands()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    update = attempt.execution.tool_updates[0]
    if fault == "missing_store":
        env = replace(env, store=None)
    elif fault == "missing_saved_state":
        attempt = replace(attempt, initial_saved_state_id=None)
    elif fault == "command_operation":
        original = store.read_saved_tool_result
        async def mismatched(identity):
            proof = await original(identity)
            return replace(proof, operation="sop_missing")
        store.read_saved_tool_result = mismatched
    else:
        if fault == "original_receipt":
            update = update.model_copy(update={"original_receipt_id": "not-produced"})
        elif fault == "refresh_receipt":
            update = update.model_copy(update={"refresh_receipt_id": "not-produced"})
        else:
            artifact = update.refresh.artifact.model_copy(update={"evaluation_id": "wrong_evaluation"})
            update = update.model_copy(update={"refresh": update.refresh.model_copy(update={"artifact": artifact})})
        attempt = replace(attempt, execution=attempt.execution.model_copy(update={"tool_updates": (update,)}))
    with pytest.raises(ExportIntegrityError):
        await verify_common_attempt(config, attempt, env)
    assert len(adapter.received) == 2 and assessor.calls == 1 and len(store.audit) == 1


@pytest.mark.parametrize("fault", ["unconfirmed_source_read", "missing_evidence", "duplicate_evidence", "unchecked_reference"])
async def test_state_checks_require_confirmed_writes_and_source_proof(fault):
    from state_command_test_setup import setup_state_commands

    from incident_platform.output.policy import ExecutionCounts
    from incident_platform.persistence import CommitOutcomeUnknown

    config, env, adapter, store, observations, _ = setup_state_commands()
    factory, apps = env.state_application, []
    async def open_state_application(
        context: RunContext, session: DurableToolStateSession, trace: TraceSession
    ) -> StateToolApplication:
        app = await factory(context, session, trace)
        apps.append(app)
        return app
    attempt = await run_common_attempt(config, replace(env, state_application=open_state_application), InMemoryCommonAttemptLog())
    app = apps[0]
    before = (len(store.audit), len(observations.records), len(adapter.received))
    if fault == "unconfirmed_source_read":
        app._begin_observation()
        assert app.unconfirmed_read_id is not None
        with pytest.raises(CommitOutcomeUnknown):
            await app.prepare(ExecutionCounts(retrieval_count=1, replan_count=0, agent_call_count=2))
        with pytest.raises(CommitOutcomeUnknown):
            app._begin_observation()
    elif fault == "unchecked_reference":
        context = attempt.execution.request_contexts[-1]
        ref = context.sop_evaluations[0].model_copy(update={"evaluation_id": "not-produced"})
        with pytest.raises(ValueError, match="must cite the original source receipts"):
            await app.verified_replay_context(context.model_copy(update={"sop_evaluations": (ref,)}),
                attempt.observation_receipt_ids)
    else:
        original = app._session.evidence_records
        async def changed():
            records = await original()
            return records[:-1] if fault == "missing_evidence" else (*records, records[0])
        app._session.evidence_records = changed
        with pytest.raises(ValueError, match="complete incident state evidence"):
            await app.prepare(ExecutionCounts(retrieval_count=1, replan_count=0, agent_call_count=2))
        if fault == "missing_evidence":
            with pytest.raises(ValueError, match="historical source basis"):
                await app.verified_replay_context(attempt.execution.request_contexts[-1],
                    attempt.observation_receipt_ids)
    assert (len(store.audit), len(observations.records), len(adapter.received)) == before


@pytest.mark.parametrize("fault", ["missing", "extra", "changed"])
async def test_state_run_rejects_changes_to_saved_evidence_documents(monkeypatch, fault):
    from state_command_test_setup import setup_state_commands

    from incident_platform.evidence.loader import dump_evidence, parse_evidence
    from incident_platform.tools.tool_state import DurableToolStateSession

    config, env, adapter, store, observations, _ = setup_state_commands()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    before = (len(adapter.received), len(store.audit), len(observations.records))
    original = DurableToolStateSession.evidence_records

    async def different(self):
        records = await original(self)
        if fault == "missing":
            return records[:-1]
        if fault == "extra":
            return (*records, records[0])
        document = dump_evidence(records[0])
        document["source_id"] = "different-source-read"
        return (parse_evidence(document), *records[1:])

    monkeypatch.setattr(DurableToolStateSession, "evidence_records", different)
    with pytest.raises(ExportIntegrityError, match="actual stored evidence differs"):
        await verify_common_attempt(config, attempt, env)
    assert (len(adapter.received), len(store.audit), len(observations.records)) == before


@pytest.mark.parametrize("baseline", [B1, B2])
async def test_saved_ingestion_sequence_reordering_is_not_state_set_equivalence(baseline):
    if baseline == B2:
        from state_command_test_setup import setup_state_commands
        config, env, adapter, _store, _observations, _ = setup_state_commands()
    else:
        config, _plan = selected()
        adapter = ProcedureSampleReplies()
        env, _assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    changed = tuple(reversed(attempt.stored_evidence))
    assert changed != attempt.stored_evidence
    calls = len(adapter.received)
    with pytest.raises(ExportIntegrityError, match="actual scenario ingestion"):
        await verify_common_attempt(config, replace(attempt, stored_evidence=changed), env)
    assert len(adapter.received) == calls
