"""One real raw native8 failure path with scripted replies, never model evidence.

The full pair/matrix belongs to planning tests. This single-cell engineering
fixture exercises actual ingestion, source2 dispatch, private checkpoints,
failed-output archival and read-only restart without any State or provider I/O.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from observed_native_fixtures import ROOT, observed_plan_pair, observed_template
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from test_observed_runtime_installation import install_private_doubles, private_config

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.digital_twin.raw_context import RawDtContext
from incident_platform.experiments import observed_campaign_checkpoint as checkpoint_module
from incident_platform.experiments import observed_native_plan as plan_module
from incident_platform.experiments.observed_campaign_runner import OwnedObservedCampaignProducer
from incident_platform.experiments.observed_native_records import (
    ObservedNativePlan,
    freeze_observed_config,
)
from incident_platform.experiments.observed_planning_diagnostics import retained_planning_rejection
from incident_platform.experiments.observed_runtime_installation import install_observed_campaign
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import ToolRequest
from incident_platform.output.common_model import BoundRawBasis
from incident_platform.sop import development_profile
from incident_platform.sop.location_models import RawSopEvaluationV2


@pytest.mark.parametrize(("repeat_tool", "dt_tool"), [(False, False), (True, False), (False, True)],
                         ids=["malformed-output", "tool-round-bound", "dt-context-publication"])
async def test_actual_raw_failure_keeps_owned_source_and_call_inventory_after_restart(
    tmp_path, monkeypatch, repeat_tool: bool, dt_tool: bool,
) -> None:
    if dt_tool:
        case = plan_module.load_dev30_catalog(ROOT)[0]
        with monkeypatch.context() as local:
            local.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
            pair = plan_module.build_observed_plans(ROOT, observed_template())
    else:
        pair = observed_plan_pair()
    config = next(value for value in pair[0].configs if value.configuration == "B1")
    # This tests source success followed by malformed model output, not a source
    # deadline. Actual owned fixture reads exceeded the inherited synthetic 1s
    # limit (retained TIMEOUT trace: 11050ms). Freeze an explicit engineering-only
    # bound; live profiles and the complete comparison matrix stay unchanged.
    document = config.model_dump(mode="json")
    document["common_factors"]["resources"]["tool_timeout_ms"] = 60000
    document["common_factors"]["resources"]["tool_limits"]["max_timeout_ms"] = 60000
    document["common_factors"]["resources"]["tool_limits"]["max_attempts"] = 1
    config = freeze_observed_config(document)
    assert config.common_factors.inference.retry.max_attempts == 1
    plan = ObservedNativePlan(schema_id="observed_native_plan", schema_version="1.0.0", configs=(config,))
    runtime = private_config(tmp_path, (plan,))
    install_private_doubles(monkeypatch)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    installed = await install_observed_campaign(plan=plan, repository_root=ROOT, authority_directory=authority,
        bundle_directory=bundles, runtime_config=runtime)

    def no_state(*args, **kwargs):
        pytest.fail("raw native8 path attempted State construction or canonical State access")

    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state", no_state)
    monkeypatch.setattr("incident_platform.state.model.IncidentState.model_validate", no_state)
    for method in ("current_state", "state_at", "register_incident", "commit_delta", "load_history"):
        monkeypatch.setattr("incident_platform.persistence.store.PostgresStore." + method, no_state)
    for owner, methods in ((AsyncEngine, ("connect", "begin")), (AsyncConnection, ("execute", "stream"))):
        for method in methods:
            monkeypatch.setattr(owner, method, no_state)
    tool_name, resource = ("source.dt.retrieve", "dt-location-0") if dt_tool else ("source.sop.evaluate", "sop-main")
    tool_reply = FakeReply(tool_requests=(ToolRequest(name=tool_name, version="2.0.0",
                                                       arguments_json=json.dumps({"resource_id": resource})),))
    second_reply = tool_reply if repeat_tool else FakeReply(completion_text="scripted-invalid-output-not-json")
    adapter = FakeInferenceAdapter((tool_reply, second_reply), provider=config.common_factors.model.provider,
       supported_settings=frozenset({"temperature", "top_p", "max_output_tokens", "seed"}))
    actual = replace(installed, environment=replace(installed.environment, adapter_factory=lambda _: adapter))
    writer = OwnedObservedCampaignProducer(actual, authority_directory=authority, bundle_directory=bundles)
    hot_read_count = cold_reads = 0
    previous_head = None
    original_chain = checkpoint_module._private_chain
    original_read = checkpoint_module.ObservedCheckpointStore._read
    original_hot_commit = checkpoint_module.ObservedCheckpointStore._commit_current

    def chain(*args, **kwargs):
        nonlocal hot_read_count
        hot_read_count += 1
        return original_chain(*args, **kwargs)

    async def read(store, *args, **kwargs):
        nonlocal cold_reads
        cold_reads += 1
        return await original_read(store, *args, **kwargs)

    async def commit_current(store, path, *, plan, parent):
        nonlocal previous_head
        previous_head = parent
        return await original_hot_commit(store, path, plan=plan, parent=parent)

    if dt_tool:
        monkeypatch.setattr(checkpoint_module, "_private_chain", chain)
        monkeypatch.setattr(checkpoint_module.ObservedCheckpointStore, "_read", read)
        monkeypatch.setattr(checkpoint_module.ObservedCheckpointStore, "_commit_current", commit_current)
    completed = await writer.run(resume=False)
    if dt_tool:
        assert cold_reads == 1 and hot_read_count == 0  # Genesis checks an empty store.
        assert previous_head is not None
        read_store = writer._store()
        with pytest.raises(CheckpointConflictError, match="stale/foreign parent"):
            read_store.require_current_head(plan, previous_head)
        current = completed.directory / completed.verified.manifest.config_refs[0]
        authentic = current.read_bytes()
        current.write_bytes(authentic + b"\n")
        with pytest.raises(CheckpointConflictError, match="current checkpoint bytes changed"):
            read_store.require_current_head(plan, completed)
        current.write_bytes(authentic)
    assert completed.verified.manifest.in_flight is None
    assert len(completed.verified.attempts) == 1 and len(adapter.received) == 2
    attempt = completed.verified.attempts[0]
    assert attempt.record.execution_status == "failed"
    if repeat_tool:
        assert attempt.record.failure_class == "inference_rejected"
        assert attempt.record.failure_details == {"stage": "reasoning", "code": "ROLE_TOOL_ROUND_BOUND"}
        assert attempt.calls[-1].result is not None and attempt.calls[-1].result.tool_requests == tool_reply.tool_requests
    else:
        assert attempt.record.failure_class == "invalid_output"
        assert attempt.record.failure_details is not None
        assert attempt.record.failure_details["code"] == "MODEL_PLANNING_OUTPUT_INVALID"
        stored = attempt.record.failure_details["planning_rejection"]
        assert stored == {"reason": "json_syntax", "path": ""}
        assert retained_planning_rejection(stored) == {"reason": "json_syntax", "path": []}
    assert attempt.record.state_commit_status == "not_applicable"
    assert isinstance(attempt.record.final_basis, BoundRawBasis)
    assert attempt.acceptance is None and not attempt.journals and not attempt.terminal_artifacts
    assert len(attempt.source_receipts) == 1 and len(attempt.tools) == 1
    artifact = attempt.source_receipts[0].observation.artifact
    if dt_tool:
        assert isinstance(artifact, RawDtContext)
    else:
        assert isinstance(artifact, RawSopEvaluationV2) and len(artifact.steps) == 8
    assert attempt.tools[0].status == "succeeded" and attempt.tools[0].handler_invoked
    assert attempt.record.usage.agent_calls.value == 2 and attempt.record.usage.llm_calls.value == 2
    assert attempt.record.usage.input_tokens.value is None and attempt.record.usage.output_tokens.value is None
    assert attempt.record.usage.provider_cost.amount is None
    first = json.loads(adapter.received[0].messages[1].content)
    second = json.loads(adapter.received[1].messages[1].content)
    assert "raw_evidence" in first and "state" not in first and "case_id" not in first
    assert first["source_observations"] == [] and len(second["source_observations"]) == 1
    assert all(request.context.state_version is None and request.context.role is None for request in adapter.received)

    # Reopen the genuine original private raw/source/native owners. The built-in
    # inspection adapter factory refuses inference and does not read its key.
    inspection = await install_observed_campaign(plan=plan, repository_root=ROOT, authority_directory=authority,
        bundle_directory=bundles, runtime_config=runtime, inspection_only=True)
    producer = OwnedObservedCampaignProducer(inspection, authority_directory=authority,
        bundle_directory=bundles)
    semantic_installs = fresh_dt_reads = 0
    drift = False
    original_install = development_profile._install_development_source_profile
    original_read_bytes = type(ROOT).read_bytes

    def count_install(root):
        nonlocal semantic_installs
        installed_profile = original_install(root)
        semantic_installs += 1
        return installed_profile

    def read_bytes(path):
        nonlocal fresh_dt_reads
        raw = original_read_bytes(path)
        if path == ROOT / "digital_twin/seed/dev-campus/r1.json":
            fresh_dt_reads += 1
            if drift and semantic_installs == 1:
                return raw + b"\n"
        return raw

    if dt_tool:
        monkeypatch.setattr(development_profile, "_install_development_source_profile", count_install)
        monkeypatch.setattr(type(ROOT), "read_bytes", read_bytes)
    witness_hits = []
    original_witness = checkpoint_module._prior_cold_original

    def witness(*args, **kwargs):
        value = original_witness(*args, **kwargs)
        witness_hits.append(value is not None)
        return value

    if dt_tool:
        monkeypatch.setattr(checkpoint_module, "_prior_cold_original", witness)
    reopened = await producer.inspect()
    assert reopened is not None
    assert reopened.verified.attempts[0].record == attempt.record
    assert reopened.verified.attempts[0].calls == attempt.calls
    assert reopened.verified.attempts[0].source_receipts == attempt.source_receipts
    assert len(adapter.received) == 2
    if dt_tool:
        # First publication still uses the existing full origin fallback;
        # settled publication uses the prior private completed observation.
        assert True in witness_hits and False in witness_hits
        assert previous_head is not None and previous_head.verified.manifest.in_flight is not None
        path = previous_head.directory / "manifest.json"
        unchanged = path.read_bytes()
        with checkpoint_module._use_cold_origin(writer.authority, plan, previous_head):
            different = replace(attempt, record=attempt.record.model_copy(update={
                "failure_details": {"stage": "reasoning", "code": "SUBSTITUTED"},
            }))
            with pytest.raises(CheckpointConflictError, match="differs from original completion"):
                await checkpoint_module.verify_private_observed_origin(authority, plan, config, different)
            path.write_bytes(unchanged + b"\n")
            try:
                with pytest.raises(CheckpointConflictError, match="prior cold origin receipt or payload changed"):
                    await checkpoint_module.verify_private_observed_origin(authority, plan, config, attempt)
            finally:
                path.write_bytes(unchanged)
        assert semantic_installs == 1 and fresh_dt_reads > 1
        semantic_installs = 0
        drift = True
        with pytest.raises(RawSourceError) as caught:
            await producer.inspect()
        assert caught.value.code == "PROFILE_SOURCE_MISMATCH"
        assert semantic_installs == 1
        drift = False
        assert hot_read_count > 0  # A cold inspect still validates the full chain.
        first_receipt = json.loads((writer.authority / "00000000.commit").read_bytes())
        genesis_config = Path(first_receipt["directory"]) / completed.verified.manifest.config_refs[0]
        genesis_config.write_bytes(genesis_config.read_bytes() + b"\n")
        with pytest.raises(CheckpointConflictError, match="original archive inventory differs"):
            await producer.inspect()
    await installed.close()
    await inspection.close()
