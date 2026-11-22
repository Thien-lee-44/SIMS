"""Actual scenario ingestion→raw tool→semantic payload→retained attempt; simulation only."""

import json
from itertools import count

import pytest
from test_b1_pilot_runner import environment
from test_common_output3 import raw_setup
from tool_execution_fixtures import configured

from incident_platform.experiments.common_runner import (
    CommonAttemptEnvironment,
    InMemoryCommonAttemptLog,
    run_common_attempt,
)
from incident_platform.experiments.raw_tool_application import RawSopResource, RawToolApplication
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import ToolRequest
from incident_platform.sop.raw_sources import RawSourceSelection, RawSourceService


def installed(adapter):
    original = environment(adapter)
    fixture, _output, _context, binding, assessor = raw_setup()
    assessor.status = "uncertain"
    ids = count()

    def raw(context, owner, scope):
        selection = RawSourceSelection(scope=scope, sop=fixture.selection.sop,
                                       step_ids=fixture.selection.step_ids, contexts=())
        return RawToolApplication(scope=scope,
            sop_service=RawSourceService(evidence=owner, sources=fixture.sources, contexts=None), context_service=None,
            sop_resources=(RawSopResource("sop-main", selection),), dt_resources=(),
            acceptance=binding, new_id=lambda: f"source-{next(ids)}")

    async def state(*args):
        raise AssertionError("raw path must never initialize State")

    return CommonAttemptEnvironment(original.catalog, lambda: adapter, raw, state, None,
        original.replay_origin, original.new_id, original.clock, original.monotonic), assessor


class EngineeringReplies(FakeInferenceAdapter):
    """Explicit deterministic fixture authoring, not a quality/semantic model."""
    def __init__(self, invalid=False):
        super().__init__([FakeReply(tool_requests=(ToolRequest(name="source.sop.evaluate", version="1.0.0",
            arguments_json='{"resource_id":"sop-main"}'),)), FakeReply(completion_text="{}")])
        self.invalid = invalid

    async def generate(self, request):
        response = await super().generate(request)
        if len(self.received) == 1 or self.invalid:
            return response
        content = json.loads(request.messages[1].content)
        findings = [{k: f[k] for k in ("evaluation_id", "step_id", "requirement_id")}
                    for f in content["available_raw_findings"]]
        # Explicit fake-provider response authoring from the visible current tool
        # continuation, not runtime repair of a model's omitted business fields.
        needs = {item["missing_information_id"]: item for item in
                 content["reasoning_input"].get("current_state", {}).get("mandatory_missing_information", [])}
        from incident_platform.persistence.associations import artifact_identity
        from incident_platform.sop.evaluation import parse_sop_evaluation

        selected = content["reasoning_input"]["output_context"]["sop_evaluations"]
        for entry in content["within_run_tool_transcript"]:
            refresh = entry.get("application_update", {}).get("refresh")
            if refresh and refresh["artifact"]["schema_id"] == "sop_evaluation":
                artifact = parse_sop_evaluation(refresh["artifact"])
                reference = artifact_identity(artifact)[1].model_dump(mode="json")
                if reference not in selected:
                    continue
                for item in refresh["artifact"].get("missing_item_proposals", []):
                    needs[item["missing_information_id"]] = item
        missing = [{**{k: item[k] for k in ("missing_information_id", "question", "required_by")},
                    "evidence_ids": []} for item in needs.values()]
        payload = {"schema_id": "incident_semantic_payload", "schema_version": "1.0.0",
            "assessment": {"summary": "Simulation requires independent assessment.", "claims": [
                {"claim_id": "claim-1", "statement": "The observations require review.",
                 "evidence_ids": [], "sop_refs": [], "digital_twin_refs": []}]},
            "recommended_decision": "human_handoff", "proposed_actions": [],
            "unresolved_conflicts": [], "mandatory_missing_information": missing,
            "raw_source_findings": findings,
            "terminal": {"status": "human_handoff", "reason": "Uncertain simulated assessment.",
                         "operator_decision_requested": "Review the actual observations."}}
        return response.model_copy(update={"completion_text": json.dumps(payload)})


@pytest.mark.parametrize("invalid", [False, True])
async def test_raw_attempt_retains_tools_calls_mapping_and_honest_failures(invalid, tmp_path):
    config, _source = configured()
    from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
    from incident_platform.experiments.output_execution_records import ExperimentConfigV5
    document = config.model_dump(mode="json")
    document["common_factors"]["inference"]["limits"]["max_input_chars"] = 100_000
    document["common_factors"]["resources"]["inference_limits"]["max_input_chars"] = 100_000
    config = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(config).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(config).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    adapter = EngineeringReplies(invalid)
    env, assessor = installed(adapter)
    log = InMemoryCommonAttemptLog()
    attempt = await run_common_attempt(config, env, log)
    assert log.attempts == (attempt,)
    assert len(adapter.received) == len(attempt.execution.calls) == 2
    assert len(attempt.execution.tools) == 1
    assert attempt.record.state_commit_status == "not_applicable"
    assert attempt.initial_snapshot_id is None and not attempt.state_receipt_ids
    assert all(request.context.state_version is None for request in adapter.received)
    assert attempt.canonical_evidence
    assert attempt.execution.payload_adaptation.raw_payload == attempt.execution.calls[-1].completion_text
    from incident_platform.experiments.common_replay import verify_common_attempt
    fresh_calls = await verify_common_attempt(config, attempt, env)
    assert len(adapter.received) == 2
    assert fresh_calls == (0 if invalid else 1)
    from incident_platform.experiments.common_archive import (
        verify_common_export,
        write_common_export,
    )
    from incident_platform.experiments.common_plan import FrozenCommonPlan
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))
    archive = await write_common_export(tmp_path / "bundle", plan=plan, attempts=(attempt,), environment=env,
        export_id="test-export", created_at=env.clock().isoformat())
    inspected = await verify_common_export(tmp_path / "bundle", environment=env, expected_plan=plan)
    assert archive.manifest == inspected.manifest
    assert inspected.attempts[0].record == attempt.record
    assert len(adapter.received) == 2

    if invalid:
        assert attempt.record.execution_status == "failed"
        assert attempt.execution.payload_adaptation.output is None
        assert assessor.calls == 0
    else:
        assert attempt.record.execution_status == "completed"
        assert attempt.record.terminal_outcome == "human_handoff"
        assert attempt.execution.acceptance.result.output is None
        assert attempt.execution.payload_adaptation.output is not None


async def test_changed_source_targets_fail_before_provider_dispatch_under_same_config() -> None:
    from dataclasses import replace

    from incident_platform.experiments.raw_tool_application import (
        RawSopResource,
        RawToolApplication,
    )
    from incident_platform.sop.raw_sources import RawSourceSelection, RawSourceService

    config, _source = configured()
    adapter = EngineeringReplies()
    env, _assessor = installed(adapter)
    fixture, _output, _context, binding, _ = raw_setup()

    def drifted(context, owner, scope):
        selection = RawSourceSelection(scope=scope, sop=fixture.selection.sop,
            step_ids=("different-target",), contexts=())
        return RawToolApplication(scope=scope, sop_service=RawSourceService(evidence=owner,
            sources=fixture.sources, contexts=None), context_service=None,
            sop_resources=(RawSopResource("sop-main", selection),), dt_resources=(),
            acceptance=binding, new_id=lambda: "unused")

    log = InMemoryCommonAttemptLog()
    with pytest.raises(ValueError, match="selector values"):
        await run_common_attempt(config, replace(env, raw_application=drifted), log)
    assert not adapter.received
    assert len(log.attempts) == 1 and log.attempts[0].record.execution_status == "failed"


async def test_installed_checkpoint_restart_verifies_without_redispatch(tmp_path):
    from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
    from incident_platform.experiments.common_execution import execute_common_batch
    from incident_platform.experiments.common_plan import FrozenCommonPlan
    from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
    from incident_platform.experiments.output_execution_records import ExperimentConfigV5
    config, _ = configured()
    document = config.model_dump(mode="json")
    document["common_factors"]["inference"]["limits"]["max_input_chars"] = 100_000
    document["common_factors"]["resources"]["inference_limits"]["max_input_chars"] = 100_000
    config = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(config).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(config).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    adapter = EngineeringReplies()
    env, _ = installed(adapter)
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))
    store = CommonCheckpointStore(tmp_path / "installed-authority", env)
    first = await execute_common_batch(plan, env, checkpoint_store=store, bundle_directory=tmp_path / "bundles")
    assert first.sequence == 2 and len(adapter.received) == 2
    restored = CommonCheckpointStore(tmp_path / "installed-authority", env)
    second = await execute_common_batch(plan, env, checkpoint_store=restored, bundle_directory=tmp_path / "bundles")
    assert second.manifest_sha256 == first.manifest_sha256
    assert len(adapter.received) == 2
    assert second.verified.attempts[0].record == first.verified.attempts[0].record


@pytest.mark.parametrize("mode", ["provider-error", "request-rejected", "timeout"])
async def test_provider_failures_retain_actual_class_and_dispatch(mode) -> None:
    from incident_platform.experiments.common_replay import verify_common_attempt
    from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
    from incident_platform.experiments.output_execution_records import ExperimentConfigV5

    config, _ = configured()
    document = config.model_dump(mode="json")
    if mode == "request-rejected":
        document["common_factors"]["inference"]["limits"]["max_input_chars"] = 1
        document["common_factors"]["resources"]["inference_limits"]["max_input_chars"] = 1
    if mode == "timeout":
        document["common_factors"]["inference"]["timeout_ms"] = 1
    provisional = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(provisional).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(provisional).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    adapter = FakeInferenceAdapter([FakeReply(error=RuntimeError("provider failed"), hang=mode == "timeout")])
    env, assessor = installed(adapter)
    log = InMemoryCommonAttemptLog()
    attempt = await run_common_attempt(config, env, log)
    expected = {"provider-error": "provider_error", "request-rejected": "inference_rejected", "timeout": "timeout"}[mode]
    assert attempt.record.failure_class == expected
    assert attempt.record.execution_status == ("timeout" if mode == "timeout" else "failed")
    assert attempt.record.failure_details["call_status"] == attempt.execution.calls[-1].status
    assert attempt.record.failure_details["error_code"] == attempt.execution.calls[-1].error.code
    assert len(adapter.received) == (0 if mode == "request-rejected" else 1)
    assert not attempt.execution.tools and attempt.execution.acceptance is None
    assert assessor.calls == 0
    assert await verify_common_attempt(config, attempt, env) == 0
    assert len(adapter.received) == (0 if mode == "request-rejected" else 1)


async def test_external_cancellation_retains_original_call_without_final_assessment():
    import asyncio

    from test_common_archive_boundaries import selected

    config, _ = selected()
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    env, assessor = installed(adapter)
    log = InMemoryCommonAttemptLog()
    running = asyncio.create_task(run_common_attempt(config, env, log))
    await adapter.call_started(0).wait()
    running.cancel("original caller cancelled")
    with pytest.raises(asyncio.CancelledError):
        await running
    attempt, = log.attempts
    assert attempt.record.execution_status == "cancelled"
    assert attempt.record.failure_class == "cancelled"
    assert len(attempt.execution.calls) == len(adapter.received) == 1
    assert attempt.execution.calls[0].status == "cancelled"
    assert attempt.execution.acceptance is None and assessor.calls == 0


async def test_retry_requires_explicit_latest_parent_and_allowed_frozen_policy():
    from test_common_archive_boundaries import selected

    from incident_platform.experiments.batch import BatchPreflightError
    from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
    from incident_platform.experiments.output_execution_records import ExperimentConfigV5

    config, _ = selected()
    document = config.model_dump(mode="json")
    document["common_factors"]["inference"]["retry"].update(max_attempts=2, retry_on=["provider_error"])
    provisional = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(provisional).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(provisional).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    adapter = FakeInferenceAdapter([FakeReply(error=RuntimeError("first")), FakeReply(error=RuntimeError("retry"))])
    env, _ = installed(adapter)
    log = InMemoryCommonAttemptLog()
    with pytest.raises(BatchPreflightError, match="parent is unavailable"):
        await run_common_attempt(config, env, log, retry_of_run_id="not-issued")
    first = await run_common_attempt(config, env, log)
    with pytest.raises(BatchPreflightError, match="retry differs"):
        await run_common_attempt(config, env, log)
    second = await run_common_attempt(config, env, log, retry_of_run_id=first.record.run_id)
    assert second.record.retry_of_run_id == first.record.run_id
    assert second.record.run_id != first.record.run_id
    with pytest.raises(BatchPreflightError, match="retry differs"):
        await run_common_attempt(config, env, log, retry_of_run_id=second.record.run_id)
    assert len(adapter.received) == len(log.attempts) == 2
    assert all(attempt.record.failure_class == "provider_error" for attempt in log.attempts)


@pytest.mark.parametrize("bound", ["call", "tool"])
async def test_actual_tool_call_bound_is_operational_failure_not_invalid_model_output(bound):
    from test_common_archive_boundaries import selected

    from incident_platform.experiments.common_replay import verify_common_attempt
    from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
    from incident_platform.experiments.output_execution_records import ExperimentConfigV5

    config, _ = selected()
    document = config.model_dump(mode="json")
    document["common_factors"]["resources"]["max_calls"] = 1
    provisional = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(provisional).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(provisional).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    adapter = EngineeringReplies()
    if bound == "tool":
        original = adapter.generate
        async def too_many(request):
            result = await original(request)
            return result.model_copy(update={"tool_requests": result.tool_requests * 2})
        adapter.generate = too_many
    env, assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    assert attempt.record.failure_class == "runner_error"
    assert attempt.record.failure_details == {"stage": "tools", "status": "bounded", "reason": f"{bound}-bound"}
    assert attempt.execution.acceptance is None and assessor.calls == 0
    assert len(adapter.received) == 1
    assert len(attempt.execution.tools) == (1 if bound == "call" else 0)
    assert await verify_common_attempt(config, attempt, env) == 0
    assert len(adapter.received) == 1


async def test_assessor_infrastructure_failure_is_not_malformed_model_output():
    from test_common_archive_boundaries import selected

    from incident_platform.experiments.common_replay import verify_common_attempt

    config, _ = selected()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)
    original = assessor.assess
    async def unavailable(*args, **kwargs):
        await original(*args, **kwargs)
        raise RuntimeError("independent assessment unavailable")
    assessor.assess = unavailable
    log = InMemoryCommonAttemptLog()
    attempt = await run_common_attempt(config, env, log)
    assert log.attempts == (attempt,)
    assert attempt.record.failure_class == "runner_error"
    assert attempt.record.terminal_outcome is None
    assert attempt.execution.payload_adaptation.output is not None
    assert attempt.execution.acceptance.result.outcome == "failed"
    assert attempt.execution.acceptance.result.verification is None
    assert assessor.calls == 1
    assert await verify_common_attempt(config, attempt, env) == 0
    assert assessor.calls == 1 and len(adapter.received) == 2


async def test_raw_dt_tool_uses_independent_scope_and_replays_without_state(tmp_path):
    from dataclasses import replace

    from raw_source_fixtures import Environment
    from test_common_archive_boundaries import selected

    from incident_platform.digital_twin.raw_context import (
        RawContextPermission,
        RawContextQuery,
        RawContextService,
    )
    from incident_platform.experiments.common_archive import (
        verify_common_export,
        write_common_export,
    )
    from incident_platform.experiments.common_plan import FrozenCommonPlan
    from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
    from incident_platform.experiments.output_execution_records import ExperimentConfigV5
    from incident_platform.experiments.raw_tool_application import RawDtResource

    source = Environment()
    source.context()
    query = source.policy.current.request.query
    config, _ = selected()
    document = config.model_dump(mode="json")
    document["common_factors"]["resources"]["source_profile"] = {
        "sop": [], "digital_twin": [{"resource_id": "dt-main", "query": query.model_dump(mode="json")}]}
    provisional = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(provisional).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(provisional).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    adapter = EngineeringReplies()
    original = adapter.generate
    async def dt_reply(request):
        result = await original(request)
        if len(adapter.received) == 1:
            return result.model_copy(update={"tool_requests": (ToolRequest(name="source.dt.retrieve", version="1.0.0",
                arguments_json='{"resource_id":"dt-main"}'),)})
        return result
    adapter.generate = dt_reply
    env, assessor = installed(adapter)
    _fixture, _output, _context, binding, _ = raw_setup()
    binding = replace(binding, assessor=assessor)
    ids = count()
    def raw(context, owner, scope):
        request = RawContextQuery(scope=scope, query=query)
        grant = RawContextPermission.model_validate({**source.policy.current.model_dump(mode="json"),
            "request": request.model_dump(mode="json")})
        class Policy:
            def authorize(self, selected):
                return grant if selected == request else None
            def resolve_recorded(self, selected):
                return grant if selected == grant else None
        contexts = RawContextService(evidence=owner, sources=source.sources, policy=Policy(),
            clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: f"dt-{next(ids)}")
        return RawToolApplication(scope=scope, sop_service=RawSourceService(evidence=owner, sources=source.sources,
            contexts=contexts), context_service=contexts, sop_resources=(), dt_resources=(RawDtResource("dt-main", request),),
            acceptance=binding, new_id=lambda: f"owned-{next(ids)}")
    env = replace(env, raw_application=raw)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    assert attempt.record.execution_status == "completed" and attempt.record.state_commit_status == "not_applicable"
    assert attempt.execution.request_contexts[-1].dt_contexts
    assert not attempt.state_receipt_ids and not attempt.observation_receipt_ids and not attempt.execution.tool_updates
    assert {material.family for material in attempt.source_material} == {"dt_snapshot"}
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))
    retained = await write_common_export(tmp_path / "dt", plan=plan, attempts=(attempt,), environment=env,
        export_id="raw-owned-dt", created_at=env.clock().isoformat())
    inspected = await verify_common_export(tmp_path / "dt", environment=env, expected_plan=plan)
    assert inspected.content == retained.content and len(adapter.received) == 2


@pytest.mark.parametrize("fault", ["raw_scope", "state_shape", "state_head"])
async def test_installed_application_cannot_replace_the_actual_selected_input_basis(fault):
    from dataclasses import replace
    from types import SimpleNamespace

    from full_output_fixtures import fixture

    from incident_platform.experiments.common_runner import _SelectedApplication
    from incident_platform.output.full_validator import ExecutionCounts
    from incident_platform.state.loader import parse_incident_state

    _environment, _output, context, binding, _ = raw_setup()
    state_value = fixture()
    state = parse_incident_state(state_value.state)
    counts = ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0)
    app = RawToolApplication(scope=context.basis.scope,
        sop_service=_environment.service, context_service=None,
        sop_resources=(), dt_resources=(), acceptance=binding, new_id=lambda: "unused")
    turn = await app.prepare(counts)
    async def prepare(_counts):
        if fault == "state_head":
            return replace(turn, context=turn.context.model_copy(update={"basis":
                state_value.context.basis.model_copy(update={"state": state_value.context.basis.state.model_copy(update={"state_version": 999})})}))
        return turn
    app.prepare = prepare
    async def current():
        return state
    expected = context.basis.scope.model_copy(update={"selection": context.basis.scope.selection.model_copy(update={"selection_id": "other"})})
    selected = _SelectedApplication(app, expected if fault == "raw_scope" else None,
        None if fault != "state_head" else SimpleNamespace(check_current=current))
    with pytest.raises(ValueError, match="installed .* consumer"):
        await selected.prepare(counts)


@pytest.mark.parametrize("before_handler", [False, True])
async def test_cancelled_tool_retains_actual_invocation_and_zero_redispatch(before_handler):
    import asyncio
    from dataclasses import replace

    from test_common_archive_boundaries import selected

    from incident_platform.experiments.common_replay import verify_common_attempt

    config, _ = selected()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)
    original_factory = env.raw_application
    entered = []
    cancellation = asyncio.CancelledError("original source cancellation")
    def changed(*args):
        app = original_factory(*args)
        if before_handler:
            def cancel_permission(*_):
                raise cancellation
            app.authorize = cancel_permission
        else:
            definition = app._registry.resolve(ToolDeclaration(name="source.sop.evaluate", version="1.0.0"))
            async def cancelled_handler(*_):
                entered.append(True)
                raise cancellation
            app._registry._definitions[(definition.declaration.name, definition.declaration.version)] = replace(
                definition, handler=cancelled_handler)
        return app
    from incident_platform.inference.model import ToolDeclaration
    env = replace(env, raw_application=changed)
    log = InMemoryCommonAttemptLog()
    with pytest.raises(asyncio.CancelledError):
        await run_common_attempt(config, env, log)
    attempt, = log.attempts
    assert entered == ([] if before_handler else [True])
    assert attempt.record.execution_status == "cancelled"
    assert attempt.execution.tools[0].status == "cancelled"
    assert attempt.execution.tools[0].handler_invoked is not before_handler
    assert attempt.record.usage.tool_calls.value == 1
    assert attempt.record.usage.retrieval_calls.value == (0 if before_handler else 1)
    assert attempt.execution.acceptance is None and assessor.calls == 0
    assert await verify_common_attempt(config, attempt, env) == 0
    assert len(adapter.received) == 1 and len(log.attempts) == 1


@pytest.mark.parametrize("selected", [True, False])
async def test_scripted_reply_uses_only_current_selected_sop_proposals(selected):
    """Historical transcript is retained, not promoted to current output authority."""
    from sop_engine_fixtures import setup
    from test_inference_port import make_request

    from incident_platform.inference.model import Message
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.sop.evaluator import evaluate_sop
    from incident_platform.state.loader import parse_incident_state

    reader, state_document, inp = setup([])
    state = parse_incident_state(state_document)
    evaluation = evaluate_sop("scripted-current", inp, retained_state=state, source_reader=reader)
    assert evaluation.missing_item_proposals
    reference = artifact_identity(evaluation)[1].model_dump(mode="json")
    open_item = {"missing_information_id": "still-open", "question": "Actual current question?",
                 "required_by": "Current State"}
    transcript = [{"application_update": {"refresh": {"artifact": evaluation.model_dump(mode="json")}}}]
    body = {"available_raw_findings": [], "within_run_tool_transcript": transcript,
            "reasoning_input": {"current_state": {"mandatory_missing_information": [open_item]},
                "output_context": {"sop_evaluations": [reference] if selected else []}}}
    request = make_request().model_copy(update={"messages": (
        Message(role="system", content="Scripted test only"),
        Message(role="user", content=json.dumps(body)),
    )})
    original = request.model_dump_json()
    adapter = EngineeringReplies()
    await adapter.generate(request)
    reply = await adapter.generate(request)
    actual = json.loads(reply.completion_text)["mandatory_missing_information"]
    expected_ids = {"still-open"}
    if selected:
        expected_ids.update(p.missing_information_id for p in evaluation.missing_item_proposals)
    assert {item["missing_information_id"] for item in actual} == expected_ids
    assert request.model_dump_json() == original
    assert len(adapter.received) == 2
