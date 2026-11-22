"""Normal runtime captures require their exact installed selectors during reconciliation."""

import json
from dataclasses import replace

import pytest
from test_common_archive_boundaries import selected
from test_common_runner import EngineeringReplies, installed

from incident_platform.experiments.common_replay import verify_common_attempt
from incident_platform.experiments.common_runner import InMemoryCommonAttemptLog, run_common_attempt
from incident_platform.experiments.export import ExportIntegrityError


@pytest.mark.parametrize("change", ["missing_input", "extra_input", "canonical_prefix", "raw_state_selector",
    "raw_basis", "context_counts", "payload_scope", "request_bytes", "resource", "source_material"])
async def test_replay_rejects_changed_lookup_inputs_without_dispatch_or_rewriting(change):
    config, _ = selected()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)
    original = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    attempt = original
    if change == "missing_input":
        inputs = dict(attempt.inputs)
        inputs.pop(next(iter(inputs)))
        attempt = replace(attempt, inputs=inputs)
    elif change == "extra_input":
        attempt = replace(attempt, inputs={**attempt.inputs, "unknown:tool_result": b"{}"})
    elif change == "canonical_prefix":
        attempt = replace(attempt, canonical_evidence=attempt.canonical_evidence[:-1])
    elif change == "raw_state_selector":
        attempt = replace(attempt, initial_snapshot_id="unowned-state")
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
    assert original.record.execution_status == "completed"


async def test_state_replay_requires_actual_owned_receipts_not_hash_equivalent_artifacts():
    from common_state_probe import installed_state_probe

    config, env, adapter, store, observations, assessor = installed_state_probe()
    original = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    identity = original.observation_receipt_ids[0]
    retained = observations.records.pop(identity)
    before = assessor.calls
    from incident_platform.persistence import PersistenceError
    with pytest.raises(PersistenceError) as caught:
        await verify_common_attempt(config, original, env)
    assert caught.value.code == "OBSERVATION_NOT_OWNED"
    observations.records[identity] = retained
    assert len(adapter.received) == 2 and assessor.calls == before and len(store.audit) == 1


@pytest.mark.parametrize("fault", ["duplicate_ids", "missing_receipt", "foreign_receipt", "wrong_basis",
    "wrong_policy", "missing_evidence", "wrong_position", "raw_basis", "stale_selector", "receipt_selector"])
async def test_owned_replay_context_rejects_current_scope_and_selector_substitution(fault):
    from common_state_probe import installed_state_probe

    config, env, adapter, store, observations, _assessor = installed_state_probe()
    original_factory = env.state_application
    applications = []
    async def capture(*args):
        app = await original_factory(*args)
        applications.append(app)
        return app
    env = replace(env, state_application=capture)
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
        from test_common_output3 import raw_setup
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
async def test_owned_production_requires_original_complete_request_and_profile(fault):
    from common_state_probe import installed_state_probe

    config, env, adapter, store, observations, _assessor = installed_state_probe()
    factory = env.state_application
    apps = []
    async def capture(*args):
        value = await factory(*args)
        apps.append(value)
        return value
    env = replace(env, state_application=capture)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    update = attempt.execution.tool_updates[0]
    from incident_platform.experiments.source_tool_model import SourceToolObservation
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
        await apps[0].verify_owned_selection(observation, receipt, receipts, profile)
    assert len(adapter.received) == 2 and len(store.audit) == 1


async def test_fresh_assessor_cannot_mutate_original_verification_inputs():
    config, _ = selected()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    original = assessor.assess
    async def changed(*args, **kwargs):
        result = await original(*args, **kwargs)
        attempt.inputs["callback-injected:tool_result"] = b"{}"
        return result
    assessor.assess = changed
    with pytest.raises(ExportIntegrityError, match="original attempt changed"):
        await verify_common_attempt(config, attempt, env)
    assert len(adapter.received) == 2


@pytest.mark.parametrize("fault", ["duplicate_receipt", "missing_receipt", "foreign_receipt", "failed_tool", "raw_tool", "already_consumed"])
async def test_state_application_requires_owned_unconsumed_source_result(fault):
    from common_state_probe import installed_state_probe
    from test_common_output3 import raw_setup

    from incident_platform.experiments.source_tool_model import SourceToolObservation
    from incident_platform.tools.model import ToolExecution

    config, env, adapter, store, observations, _assessor = installed_state_probe()
    factory, apps = env.state_application, []
    async def capture(*args):
        app = await factory(*args)
        apps.append(app)
        return app
    attempt = await run_common_attempt(config, replace(env, state_application=capture), InMemoryCommonAttemptLog())
    app = apps[0]
    ids = attempt.observation_receipt_ids
    if fault == "duplicate_receipt":
        with pytest.raises(ValueError, match="repeat"):
            await app.retained_owned_observations((*ids, ids[0]))
    elif fault in ("missing_receipt", "foreign_receipt"):
        if fault == "missing_receipt":
            observations.records.pop(ids[0])
        else:
            original = observations.records[ids[0]]
            observations.records[ids[0]] = replace(original, basis=original.basis.model_copy(update={"run_id": "other"}))
        with pytest.raises(ValueError, match="actual owned receipt"):
            await app.retained_owned_observations(ids)
    else:
        observed = attempt.execution.tools[0]
        reference = observed.result_ref
        result = SourceToolObservation.model_validate_json(attempt.inputs[reference.input_id + ":" + reference.representation])
        status = "error" if fault == "failed_tool" else "succeeded"
        if fault == "raw_tool":
            fixture, *_ = raw_setup()
            result = result.model_copy(update={"artifact": fixture.evaluation})
        execution = ToolExecution(observed.action_id, status, result, None, True)
        with pytest.raises((ValueError, TypeError)):
            await app.consume(execution)
    assert len(adapter.received) == 2 and len(store.audit) == 1


@pytest.mark.parametrize("fault", ["extra_evidence", "pending", "output_bytes", "source_targets", "tool_arguments", "tool_operation"])
async def test_replay_keeps_original_raw_inputs_and_never_promotes_changed_material(fault):
    from incident_platform.experiments.source_tool_model import SourceToolObservation

    config, _ = selected()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    if fault == "extra_evidence":
        attempt = replace(attempt, canonical_evidence=(*attempt.canonical_evidence, attempt.canonical_evidence[0]))
    elif fault == "pending":
        attempt = replace(attempt, pending_observation_receipt="unresolved")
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


@pytest.mark.parametrize("fault", ["missing_store", "missing_snapshot", "original_receipt", "refresh_receipt", "refresh_material", "command_operation"])
async def test_state_reconciliation_requires_real_original_and_refresh_provenance(fault):
    from common_state_probe import installed_state_probe

    config, env, adapter, store, _observations, assessor = installed_state_probe()
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    update = attempt.execution.tool_updates[0]
    if fault == "missing_store":
        env = replace(env, store=None)
    elif fault == "missing_snapshot":
        attempt = replace(attempt, initial_snapshot_id=None)
    elif fault == "command_operation":
        original = store.resolve_owned_tool_commit
        async def mismatched(identity):
            proof = await original(identity)
            return replace(proof, operation="sop_missing")
        store.resolve_owned_tool_commit = mismatched
    else:
        if fault == "original_receipt":
            update = update.model_copy(update={"original_receipt_id": "not-produced"})
        elif fault == "refresh_receipt":
            update = update.model_copy(update={"refresh_receipt_id": "not-produced"})
        else:
            artifact = update.refresh.artifact.model_copy(update={"evaluation_id": "unowned-refresh"})
            update = update.model_copy(update={"refresh": update.refresh.model_copy(update={"artifact": artifact})})
        attempt = replace(attempt, execution=attempt.execution.model_copy(update={"tool_updates": (update,)}))
    with pytest.raises(ExportIntegrityError):
        await verify_common_attempt(config, attempt, env)
    assert len(adapter.received) == 2 and assessor.calls == 1 and len(store.audit) == 1


@pytest.mark.parametrize("fault", ["pending", "missing_evidence", "duplicate_evidence", "unowned_reference"])
async def test_state_preparation_and_replay_reject_unresolved_or_incomplete_ownership(fault):
    from common_state_probe import installed_state_probe

    from incident_platform.output.full_validator import ExecutionCounts
    from incident_platform.persistence import CommitOutcomeUnknown

    config, env, adapter, store, observations, _ = installed_state_probe()
    factory, apps = env.state_application, []
    async def capture(*args):
        app = await factory(*args)
        apps.append(app)
        return app
    attempt = await run_common_attempt(config, replace(env, state_application=capture), InMemoryCommonAttemptLog())
    app = apps[0]
    before = (len(store.audit), len(observations.records), len(adapter.received))
    if fault == "pending":
        app._pending_observation = "unresolved-original-production"
        with pytest.raises(CommitOutcomeUnknown):
            await app.prepare(ExecutionCounts(retrieval_count=1, replan_count=0, agent_call_count=2))
        with pytest.raises(CommitOutcomeUnknown):
            app._begin_observation()
    elif fault == "unowned_reference":
        context = attempt.execution.request_contexts[-1]
        ref = context.sop_evaluations[0].model_copy(update={"evaluation_id": "not-produced"})
        with pytest.raises(ValueError, match="lack exact owned"):
            await app.verified_replay_context(context.model_copy(update={"sop_evaluations": (ref,)}),
                attempt.observation_receipt_ids)
    else:
        original = app._session.evidence_records
        async def changed():
            records = await original()
            return records[:-1] if fault == "missing_evidence" else (*records, records[0])
        app._session.evidence_records = changed
        with pytest.raises(ValueError, match="complete canonical"):
            await app.prepare(ExecutionCounts(retrieval_count=1, replan_count=0, agent_call_count=2))
        if fault == "missing_evidence":
            with pytest.raises(ValueError, match="historical source basis"):
                await app.verified_replay_context(attempt.execution.request_contexts[-1],
                    attempt.observation_receipt_ids)
    assert (len(store.audit), len(observations.records), len(adapter.received)) == before


@pytest.mark.parametrize("fault", ["missing", "extra", "changed"])
async def test_state_owned_record_multiset_rejects_full_document_changes(monkeypatch, fault):
    from common_state_probe import installed_state_probe

    from incident_platform.evidence.loader import dump_evidence, parse_evidence
    from incident_platform.experiments.tool_state import DurableToolStateSession

    config, env, adapter, store, observations, _ = installed_state_probe()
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
        document["source_id"] = "different-owned-source"
        return (parse_evidence(document), *records[1:])

    monkeypatch.setattr(DurableToolStateSession, "evidence_records", different)
    with pytest.raises(ExportIntegrityError, match="actual stored evidence differs"):
        await verify_common_attempt(config, attempt, env)
    assert (len(adapter.received), len(store.audit), len(observations.records)) == before


@pytest.mark.parametrize("baseline", ["B1", "B2"])
async def test_retained_ingestion_sequence_reordering_is_not_state_set_equivalence(baseline):
    if baseline == "B2":
        from common_state_probe import installed_state_probe
        config, env, adapter, _store, _observations, _ = installed_state_probe()
    else:
        config, _plan = selected()
        adapter = EngineeringReplies()
        env, _assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    changed = tuple(reversed(attempt.canonical_evidence))
    assert changed != attempt.canonical_evidence
    calls = len(adapter.received)
    with pytest.raises(ExportIntegrityError, match="actual scenario ingestion"):
        await verify_common_attempt(config, replace(attempt, canonical_evidence=changed), env)
    assert len(adapter.received) == calls
