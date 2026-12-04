"""Check the saved records after run failures and restarts."""


import pytest
from test_raw_evidence_workflow import ProcedureSampleReplies, installed
from tool_call_test_setup import configured

from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.tool_run_hashes import (
    hash_tool_comparison_settings,
    hash_tool_run_config,
)
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.paired_execution import (
    UncertainExecutionError,
    _unknown_usage,
)
from incident_platform.experiments.runs.run_tool_cases import (
    InMemoryCommonAttemptLog,
    run_common_attempt,
)
from incident_platform.experiments.runs.tool_run import execute_common_batch
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.output_run_records import SourceToolRunSettings
from incident_platform.experiments.storage.run_records import RUN_COMPLETED, RUN_FAILED
from incident_platform.experiments.storage.tool_run_archive import (
    verify_common_export,
    write_common_export,
)
from incident_platform.experiments.storage.tool_run_checkpoints import CommonCheckpointStore
from incident_platform.tools.model import TOOL_CALL_ERROR, TOOL_CALL_REJECTED
from incident_platform.tracing.errors import INVALID_RESULT


def selected():
    config, _ = configured()
    document = config.model_dump(mode="json")
    for limits in (document["common_factors"]["inference"]["limits"], document["common_factors"]["resources"]["inference_limits"]):
        limits["max_input_chars"] = 100_000
    config = SourceToolRunSettings.model_validate(document)
    document["config_hash"] = hash_tool_run_config(config).model_dump(mode="json")
    document["comparison_inputs_hash"] = hash_tool_comparison_settings(config).model_dump(mode="json")
    config = SourceToolRunSettings.model_validate(document)
    return config, SourceToolRunPlan(policy_version="source-tool-run-plan", configs=(config,))


async def test_archive_check_rejects_changed_assessment_without_rewriting_saved_files(tmp_path):
    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    bundle = tmp_path / "bundle"
    original = await write_common_export(bundle, plan=plan, attempts=(attempt,), environment=env,
        export_id="original", created_at=env.clock().isoformat())
    assessor.status = "unsupported"
    with pytest.raises(ExportIntegrityError, match="the new check does not match the saved result"):
        await verify_common_export(bundle, environment=env, expected_plan=plan)
    assert {p: (bundle / p).read_bytes() for p in original.content} == original.content
    assert len(adapter.received) == 2


async def test_restart_does_not_send_a_committed_request_again(tmp_path):
    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, _ = installed(adapter)
    store = CommonCheckpointStore(tmp_path / "authority", env)
    empty = tmp_path / "empty"
    await write_common_export(empty, plan=plan, attempts=(), environment=env,
        export_id="empty", created_at=env.clock().isoformat())
    parent = await store.commit(empty, plan=plan, parent=None)
    reservation = ReservedAttempt(run_id="original-run", trace_id="original-trace", config_id=config.config_id,
        retry_of_run_id=None, usage=_unknown_usage())
    reserved = tmp_path / "reserved"
    await write_common_export(reserved, plan=plan, attempts=(), environment=env, export_id="reserved",
        created_at=env.clock().isoformat(), checkpoint_sequence=1, parent_manifest_sha256=parent.manifest_sha256,
        in_flight=reservation)
    head = await store.commit(reserved, plan=plan, parent=parent)
    with pytest.raises(UncertainExecutionError):
        await execute_common_batch(plan, env, checkpoint_store=store, bundle_directory=tmp_path / "new")
    assert (await store.latest(plan)).manifest_sha256 == head.manifest_sha256
    assert not adapter.received


async def test_imported_archive_has_no_checkpoint_receipt_authority(tmp_path):
    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, _ = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    await write_common_export(tmp_path / "imported", plan=plan, attempts=(attempt,), environment=env,
        export_id="imported", created_at=env.clock().isoformat())
    empty_checkpoint_store = CommonCheckpointStore(tmp_path / "new-authority", env)
    assert await empty_checkpoint_store.latest(plan) is None
    with pytest.raises(Exception, match="full unexecuted plan"):
        await empty_checkpoint_store.commit(tmp_path / "imported", plan=plan, parent=None)
    assert len(adapter.received) == 2


async def test_checkpoint_checks_each_exact_attempt_once_per_locked_read_not_per_prefix(tmp_path):
    from dataclasses import replace

    first, _ = selected()
    value = first.model_dump(mode="json")
    value.update(config_id="second-original", repetition_index=2)
    second = SourceToolRunSettings.model_validate(value)
    value["config_hash"] = hash_tool_run_config(second).model_dump(mode="json")
    second = SourceToolRunSettings.model_validate(value)
    plan = SourceToolRunPlan(policy_version="source-tool-run-plan", configs=(first, second))
    env, assessor = installed(ProcedureSampleReplies())
    adapters = []

    def factory():
        adapter = ProcedureSampleReplies()
        adapters.append(adapter)
        return adapter

    env = replace(env, adapter_factory=factory)
    checkpoint_store = CommonCheckpointStore(tmp_path / "authority", env)
    result = await execute_common_batch(plan, env, checkpoint_store=checkpoint_store, bundle_directory=tmp_path / "bundles")
    assert result.sequence == 4
    before = assessor.calls
    inspected = await checkpoint_store.latest(plan)
    assert assessor.calls - before == inspected.verified.output_reviews_during_check == 2
    assert len(adapters) == 2 and sum(len(a.received) for a in adapters) == 4
    # A new operation cannot use the prior successful assessment as authority.
    assessor.status = "unsupported"
    with pytest.raises(ExportIntegrityError, match="the new check does not match the saved result"):
        await checkpoint_store.latest(plan)
    assert len(adapters) == 2 and sum(len(a.received) for a in adapters) == 4


@pytest.mark.parametrize("fault", ["sequence", "parent", "rewritten_source", "missing_reservation", "different_run"])
async def test_checkpoint_progression_never_erases_or_replaces_dispatch_reservation(fault, tmp_path):
    from dataclasses import replace

    from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
    from incident_platform.experiments.storage.tool_run_checkpoints import _progress

    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, _ = installed(adapter)
    store = CommonCheckpointStore(tmp_path / "authority", env)
    empty_path = tmp_path / "empty"
    empty = await write_common_export(empty_path, plan=plan, attempts=(), environment=env,
        export_id="empty", created_at=env.clock().isoformat())
    parent = await store.commit(empty_path, plan=plan, parent=None)
    reservation = ReservedAttempt(run_id="reserved-run", trace_id="reserved-trace", config_id=config.config_id,
        retry_of_run_id=None, usage=_unknown_usage())
    reserved_path = tmp_path / "reserved"
    reserved = await write_common_export(reserved_path, plan=plan, attempts=(), environment=env,
        export_id="reserved", created_at=env.clock().isoformat(), checkpoint_sequence=1,
        parent_manifest_sha256=parent.manifest_sha256, in_flight=reservation)
    candidate = reserved
    if fault == "sequence":
        candidate = replace(reserved, manifest=reserved.manifest.model_copy(update={"checkpoint_sequence": 3}))
    elif fault == "parent":
        candidate = replace(reserved, manifest=reserved.manifest.model_copy(update={"parent_manifest_sha256": "0" * 64}))
    elif fault == "rewritten_source":
        path = next(p for p in empty.content if p.startswith("sources/"))
        candidate = replace(reserved, content={**reserved.content, path: b"different source"})
    elif fault == "missing_reservation":
        candidate = replace(reserved, manifest=reserved.manifest.model_copy(update={"in_flight": None}))
    else:
        parent = await store.commit(reserved_path, plan=plan, parent=parent)
        attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
        candidate = replace(reserved, attempts=(attempt,), manifest=reserved.manifest.model_copy(update={
            "checkpoint_sequence": 2, "parent_manifest_sha256": parent.manifest_sha256, "in_flight": None}))
    with pytest.raises(CheckpointConflictError):
        _progress(parent, candidate)
    assert (await store.latest(plan)).manifest_sha256 == parent.manifest_sha256
    assert len(adapter.received) == (2 if fault == "different_run" else 0)


async def test_restart_keeps_the_rejected_tool_handoff_without_new_calls(tmp_path):
    from incident_platform.inference.model import SourceToolKind, ToolRequest

    config, plan = selected()
    adapter = ProcedureSampleReplies()
    original = adapter.generate
    async def rejection(request):
        result = await original(request)
        if len(adapter.received) == 1:
            return result.model_copy(update={"tool_requests": (ToolRequest(name=SOP_CHECK_TOOL,
                source_kind=SourceToolKind.INCIDENT, arguments_json='{"resource_id":"unknown"}'),)})
        return result
    adapter.generate = rejection
    env, _ = installed(adapter)
    authority = CommonCheckpointStore(tmp_path / "authority", env)
    result = await execute_common_batch(plan, env, checkpoint_store=authority, bundle_directory=tmp_path / "bundles")
    attempt, = result.verified.attempts
    assert attempt.record.execution_status == RUN_COMPLETED
    assert attempt.execution.tools[0].status == TOOL_CALL_REJECTED
    assert attempt.record.usage.retrieval_calls.value == 0
    resumed = await execute_common_batch(plan, env, checkpoint_store=authority, bundle_directory=tmp_path / "bundles")
    assert resumed.manifest_sha256 == result.manifest_sha256 and len(adapter.received) == 2
    from dataclasses import replace

    from incident_platform.experiments.storage.check_tool_run_history import (
        check_common_observations,
    )
    original_tool = attempt.execution.tools[0]
    for patch in ({"status": "error"}, {"error_code": INVALID_RESULT}, {"handler_invoked": True}):
        changed = replace(attempt, execution=attempt.execution.model_copy(update={
            "tools": (original_tool.model_copy(update=patch),)}))
        with pytest.raises(ExportIntegrityError):
            check_common_observations(config, changed)


async def test_raw_invoked_source_error_is_saved_without_success_or_retrieval_reset(tmp_path):
    from dataclasses import replace

    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    original = env.raw_application
    def unavailable(*args):
        app = original(*args)
        def fail(*args):
            raise ValueError("source temporarily unavailable")
        app._service.evaluate = fail
        return app
    env = replace(env, raw_application=unavailable)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    assert attempt.record.execution_status == RUN_FAILED and attempt.execution.acceptance is None
    assert attempt.execution.tools[0].status == TOOL_CALL_ERROR and attempt.execution.tools[0].handler_invoked
    assert attempt.record.failure_class == "runner_error"
    assert attempt.record.failure_details["reason"] == attempt.execution.tools[0].error_code
    assert attempt.record.usage.retrieval_calls.value == 1 and assessor.calls == 0
    path = tmp_path / "failed"
    saved = await write_common_export(path, plan=plan, attempts=(attempt,), environment=env,
        export_id="failed", created_at=env.clock().isoformat())
    inspected = await verify_common_export(path, environment=env, expected_plan=plan)
    assert inspected.content == saved.content
    assert inspected.output_reviews_during_check == 0 and len(adapter.received) == 1


async def test_pre_dispatch_application_failure_remains_an_inspectable_original_attempt(tmp_path):
    from dataclasses import replace

    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    error = RuntimeError("installed source application unavailable")
    def fail(*args):
        raise error
    env = replace(env, raw_application=fail)
    log = InMemoryCommonAttemptLog()
    with pytest.raises(RuntimeError) as caught:
        await run_common_attempt(config, env, log)
    assert caught.value is error
    attempt, = log.attempts
    assert attempt.record.failure_class == "runner_error"
    assert not attempt.execution.requests and not attempt.execution.calls and not adapter.received
    assert attempt.execution.acceptance is None and assessor.calls == 0
    saved = await write_common_export(tmp_path / "failure", plan=plan, attempts=log.attempts,
        environment=env, export_id="failed-before-provider", created_at=env.clock().isoformat())
    assert saved.output_reviews_during_check == 0 and saved.attempts[0].record == attempt.record
