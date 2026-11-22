"""Normal runtime failure/restart boundaries; no stored verdict grants acceptance."""


import pytest
from test_common_runner import EngineeringReplies, installed
from tool_execution_fixtures import configured

from incident_platform.experiments.common_archive import verify_common_export, write_common_export
from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
from incident_platform.experiments.common_execution import execute_common_batch
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import InMemoryCommonAttemptLog, run_common_attempt
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.output_config_identity import config_hash_v5, shared_hash_v5
from incident_platform.experiments.output_execution_records import ExperimentConfigV5
from incident_platform.experiments.paired_execution import UncertainExecutionError, _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt


def selected():
    config, _ = configured()
    document = config.model_dump(mode="json")
    for limits in (document["common_factors"]["inference"]["limits"], document["common_factors"]["resources"]["inference_limits"]):
        limits["max_input_chars"] = 100_000
    config = ExperimentConfigV5.model_validate(document)
    document["config_hash"] = config_hash_v5(config).model_dump(mode="json")
    document["shared_factors_fingerprint"] = shared_hash_v5(config).model_dump(mode="json")
    config = ExperimentConfigV5.model_validate(document)
    return config, FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))


async def test_fresh_assessment_change_cannot_rewrite_original_archive_or_dispatch(tmp_path):
    config, plan = selected()
    adapter = EngineeringReplies()
    env, assessor = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    bundle = tmp_path / "bundle"
    original = await write_common_export(bundle, plan=plan, attempts=(attempt,), environment=env,
        export_id="original", created_at=env.clock().isoformat())
    assessor.status = "unsupported"
    with pytest.raises(ExportIntegrityError, match="fresh independent acceptance"):
        await verify_common_export(bundle, environment=env, expected_plan=plan)
    assert {p: (bundle / p).read_bytes() for p in original.content} == original.content
    assert len(adapter.received) == 2


async def test_committed_reservation_never_authorizes_automatic_redispatch(tmp_path):
    config, plan = selected()
    adapter = EngineeringReplies()
    env, _ = installed(adapter)
    store = CommonCheckpointStore(tmp_path / "authority", env)
    empty = tmp_path / "empty"
    await write_common_export(empty, plan=plan, attempts=(), environment=env,
        export_id="empty", created_at=env.clock().isoformat())
    parent = await store.commit(empty, plan=plan, parent=None)
    pending = ReservedAttempt(run_id="original-run", trace_id="original-trace", config_id=config.config_id,
        retry_of_run_id=None, usage=_unknown_usage())
    reserved = tmp_path / "reserved"
    await write_common_export(reserved, plan=plan, attempts=(), environment=env, export_id="reserved",
        created_at=env.clock().isoformat(), checkpoint_sequence=1, parent_manifest_sha256=parent.manifest_sha256,
        in_flight=pending)
    head = await store.commit(reserved, plan=plan, parent=parent)
    with pytest.raises(UncertainExecutionError):
        await execute_common_batch(plan, env, checkpoint_store=store, bundle_directory=tmp_path / "new")
    assert (await store.latest(plan)).manifest_sha256 == head.manifest_sha256
    assert not adapter.received


async def test_imported_archive_has_no_checkpoint_receipt_authority(tmp_path):
    config, plan = selected()
    adapter = EngineeringReplies()
    env, _ = installed(adapter)
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    await write_common_export(tmp_path / "imported", plan=plan, attempts=(attempt,), environment=env,
        export_id="imported", created_at=env.clock().isoformat())
    empty_owner = CommonCheckpointStore(tmp_path / "new-authority", env)
    assert await empty_owner.latest(plan) is None
    with pytest.raises(Exception, match="full unexecuted plan"):
        await empty_owner.commit(tmp_path / "imported", plan=plan, parent=None)
    assert len(adapter.received) == 2


async def test_checkpoint_checks_each_exact_attempt_once_per_locked_read_not_per_prefix(tmp_path):
    from dataclasses import replace

    first, _ = selected()
    value = first.model_dump(mode="json")
    value.update(config_id="second-original", repetition_index=2)
    second = ExperimentConfigV5.model_validate(value)
    value["config_hash"] = config_hash_v5(second).model_dump(mode="json")
    second = ExperimentConfigV5.model_validate(value)
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(first, second))
    env, assessor = installed(EngineeringReplies())
    adapters = []

    def factory():
        adapter = EngineeringReplies()
        adapters.append(adapter)
        return adapter

    env = replace(env, adapter_factory=factory)
    owner = CommonCheckpointStore(tmp_path / "authority", env)
    result = await execute_common_batch(plan, env, checkpoint_store=owner, bundle_directory=tmp_path / "bundles")
    assert result.sequence == 4
    before = assessor.calls
    inspected = await owner.latest(plan)
    assert assessor.calls - before == inspected.verified.offline_assessments == 2
    assert len(adapters) == 2 and sum(len(a.received) for a in adapters) == 4
    # A new operation cannot use the prior successful assessment as authority.
    assessor.status = "unsupported"
    with pytest.raises(ExportIntegrityError, match="fresh independent acceptance"):
        await owner.latest(plan)
    assert len(adapters) == 2 and sum(len(a.received) for a in adapters) == 4


@pytest.mark.parametrize("fault", ["sequence", "parent", "rewritten_source", "missing_reservation", "different_run"])
async def test_checkpoint_progression_never_erases_or_replaces_dispatch_reservation(fault, tmp_path):
    from dataclasses import replace

    from incident_platform.experiments.common_checkpoint import _progress
    from incident_platform.experiments.paired_checkpoint import CheckpointConflictError

    config, plan = selected()
    adapter = EngineeringReplies()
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


async def test_rejected_tool_handoff_can_archive_and_restart_without_redispatch(tmp_path):
    from incident_platform.inference.model import ToolRequest

    config, plan = selected()
    adapter = EngineeringReplies()
    original = adapter.generate
    async def rejection(request):
        result = await original(request)
        if len(adapter.received) == 1:
            return result.model_copy(update={"tool_requests": (ToolRequest(name="source.sop.evaluate",
                version="1.0.0", arguments_json='{"resource_id":"unknown"}'),)})
        return result
    adapter.generate = rejection
    env, _ = installed(adapter)
    authority = CommonCheckpointStore(tmp_path / "authority", env)
    result = await execute_common_batch(plan, env, checkpoint_store=authority, bundle_directory=tmp_path / "bundles")
    attempt, = result.verified.attempts
    assert attempt.record.execution_status == "completed"
    assert attempt.execution.tools[0].status == "rejected"
    assert attempt.record.usage.retrieval_calls.value == 0
    resumed = await execute_common_batch(plan, env, checkpoint_store=authority, bundle_directory=tmp_path / "bundles")
    assert resumed.manifest_sha256 == result.manifest_sha256 and len(adapter.received) == 2
    from dataclasses import replace

    from incident_platform.experiments.common_observations import check_common_observations
    original_tool = attempt.execution.tools[0]
    for patch in ({"status": "error"}, {"error_code": "INVALID_RESULT"}, {"handler_invoked": True}):
        changed = replace(attempt, execution=attempt.execution.model_copy(update={
            "tools": (original_tool.model_copy(update=patch),)}))
        with pytest.raises(ExportIntegrityError):
            check_common_observations(config, changed)


async def test_raw_invoked_source_error_is_retained_without_success_or_retrieval_reset(tmp_path):
    from dataclasses import replace

    config, plan = selected()
    adapter = EngineeringReplies()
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
    assert attempt.record.execution_status == "failed" and attempt.execution.acceptance is None
    assert attempt.execution.tools[0].status == "error" and attempt.execution.tools[0].handler_invoked
    assert attempt.record.failure_class == "runner_error"
    assert attempt.record.failure_details["reason"] == attempt.execution.tools[0].error_code
    assert attempt.record.usage.retrieval_calls.value == 1 and assessor.calls == 0
    path = tmp_path / "failed"
    retained = await write_common_export(path, plan=plan, attempts=(attempt,), environment=env,
        export_id="failed", created_at=env.clock().isoformat())
    inspected = await verify_common_export(path, environment=env, expected_plan=plan)
    assert inspected.content == retained.content
    assert inspected.offline_assessments == 0 and len(adapter.received) == 1


async def test_pre_dispatch_application_failure_remains_an_inspectable_original_attempt(tmp_path):
    from dataclasses import replace

    config, plan = selected()
    adapter = EngineeringReplies()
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
    retained = await write_common_export(tmp_path / "failure", plan=plan, attempts=log.attempts,
        environment=env, export_id="failed-before-provider", created_at=env.clock().isoformat())
    assert retained.offline_assessments == 0 and retained.attempts[0].record == attempt.record
