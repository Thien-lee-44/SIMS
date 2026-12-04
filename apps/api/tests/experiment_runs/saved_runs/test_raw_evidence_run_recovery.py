"""Read a saved raw evidence result without starting another attempt."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from test_workflow_runtime_setup import install_private_doubles, private_config
from workflow_plan_setup import ROOT, observed_plan_pair, observed_template

from incident_platform.contracts.baselines import B1
from incident_platform.contracts.raw_evidence import PROFILE_SOURCE_MISMATCH, RawSourceError
from incident_platform.contracts.reply_check_codes import MODEL_PLANNING_OUTPUT_INVALID
from incident_platform.contracts.source_operations import DIGITAL_TWIN_SOURCE_TOOL, SOP_CHECK_TOOL
from incident_platform.digital_twin.raw_context import RawDtContext
from incident_platform.experiments.inputs import build_plan as plan_module
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedNativePlan,
    add_run_settings_hashes,
)
from incident_platform.experiments.runs.plan_errors import read_saved_plan_error
from incident_platform.experiments.runs.run_selected_cases import run_selected_cases
from incident_platform.experiments.runs.set_up_case import install_observed_campaign
from incident_platform.experiments.storage.archive import ObservedNativeAttempt
from incident_platform.experiments.storage.campaign_results import (
    read_campaign_attempts,
    save_case_attempt,
    start_campaign,
)
from incident_platform.experiments.storage.run_records import NO_STATE_TO_SAVE, RUN_FAILED
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import SourceToolKind, ToolRequest
from incident_platform.output.reference_output import RawEvidenceScopeBasis
from incident_platform.persistence.errors import ROLE_TOOL_ROUND_LIMIT_REACHED
from incident_platform.sop import source_profile as source_profile
from incident_platform.sop.location_models import RawCaseSopEvaluation


@pytest.mark.parametrize(("repeat_tool", "dt_tool"), [(False, False), (True, False), (False, True)],
                         ids=["malformed-output", "tool_round_limit", "dt-context-publication"])
async def test_saved_raw_failure_keeps_checked_sources_and_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repeat_tool: bool,
    dt_tool: bool,
) -> None:
    if dt_tool:
        case = plan_module.load_comparison_cases(ROOT)[0]
        with monkeypatch.context() as temporary_patch:
            temporary_patch.setattr(plan_module, "load_comparison_cases", lambda _root: (case,))
            pair = plan_module.build_observed_plans(ROOT, observed_template())
    else:
        pair = observed_plan_pair()
    config = next(value for value in pair[0].configs if value.configuration == B1)
    # This tests source success followed by malformed model output, not a source
    # These test data reads previously took 11 s. Give the test enough time to check recovery.
    document = config.model_dump(mode="json")
    document["common_factors"]["resources"]["tool_timeout_ms"] = 60000
    document["common_factors"]["resources"]["tool_limits"]["max_timeout_ms"] = 60000
    document["common_factors"]["resources"]["tool_limits"]["max_attempts"] = 1
    config = add_run_settings_hashes(document)
    assert config.common_factors.inference.retry.max_attempts == 1
    plan = ObservedNativePlan(schema_id="comparison_plan", configs=(config,))
    runtime = private_config(tmp_path, (plan,))
    install_private_doubles(monkeypatch)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    installed = await install_observed_campaign(plan=plan, repository_root=ROOT, authority_directory=authority,
        bundle_directory=bundles, runtime_config=runtime)

    def no_state(*args, **kwargs):
        pytest.fail("A B1 run tried to build or load incident state.")

    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state", no_state)
    monkeypatch.setattr("incident_platform.state.model.IncidentState.model_validate", no_state)
    for method in ("current_state", "state_at", "register_incident", "commit_delta", "load_history"):
        monkeypatch.setattr("incident_platform.persistence.state_store.PostgresStore." + method, no_state)
    for database_class, methods in ((AsyncEngine, ("connect", "begin")), (AsyncConnection, ("execute", "stream"))):
        for method in methods:
            monkeypatch.setattr(database_class, method, no_state)
    tool_name, resource = (DIGITAL_TWIN_SOURCE_TOOL, "dt-location-0") if dt_tool else (SOP_CHECK_TOOL, "sop-main")
    tool_reply = FakeReply(tool_requests=(ToolRequest(name=tool_name, source_kind=SourceToolKind.CASE,
                                                       arguments_json=json.dumps({"resource_id": resource})),))
    second_reply = tool_reply if repeat_tool else FakeReply(completion_text="scripted-invalid-output-not-json")
    adapter = FakeInferenceAdapter((tool_reply, second_reply), provider=config.common_factors.model.provider,
       supported_settings=frozenset({"temperature", "top_p", "max_output_tokens", "seed"}))
    actual = replace(installed, environment=replace(installed.environment, adapter_factory=lambda _: adapter))
    results = tmp_path / "results"
    start_campaign(results, (config,))

    async def keep_result(_config: ObservedNativeConfig, _result: ObservedNativeAttempt) -> None:
        return None

    attempt, = await run_selected_cases(
        installations={config.dt_condition: actual}, on_result=keep_result,
        requested_condition=config.dt_condition, baseline_ids=frozenset({B1}),
        case_ids=frozenset({config.scenario.scenario_instance_id}),
        save_attempt=lambda attempt: save_case_attempt(results, attempt),
    )
    assert len(adapter.received) == 2
    assert attempt.record.execution_status == RUN_FAILED
    if repeat_tool:
        assert attempt.record.failure_class == "inference_rejected"
        assert attempt.record.failure_details == {"stage": "reasoning", "code": ROLE_TOOL_ROUND_LIMIT_REACHED}
        assert attempt.calls[-1].result is not None and attempt.calls[-1].result.tool_requests == tool_reply.tool_requests
    else:
        assert attempt.record.failure_class == "invalid_output"
        assert attempt.record.failure_details is not None
        assert attempt.record.failure_details["code"] == MODEL_PLANNING_OUTPUT_INVALID
        stored = attempt.record.failure_details["planning_rejection"]
        assert stored == {"reason": "json_syntax", "path": ""}
        assert read_saved_plan_error(stored) == {"reason": "json_syntax", "path": []}
    assert attempt.record.state_commit_status == NO_STATE_TO_SAVE
    assert isinstance(attempt.record.final_basis, RawEvidenceScopeBasis)
    assert attempt.acceptance is None and not attempt.role_history_files and not attempt.decision_files
    assert len(attempt.source_receipts) == 1 and len(attempt.tools) == 1
    artifact = attempt.source_receipts[0].observation.artifact
    if dt_tool:
        assert isinstance(artifact, RawDtContext)
    else:
        assert isinstance(artifact, RawCaseSopEvaluation) and len(artifact.steps) == 8
    assert attempt.tools[0].status == "succeeded" and attempt.tools[0].handler_invoked
    assert attempt.record.usage.agent_calls.value == 2 and attempt.record.usage.llm_calls.value == 2
    assert attempt.record.usage.input_tokens.value is None and attempt.record.usage.output_tokens.value is None
    assert attempt.record.usage.provider_cost.amount is None
    first = json.loads(adapter.received[0].messages[1].content)
    second = json.loads(adapter.received[1].messages[1].content)
    assert "raw_evidence" in first and "state" not in first and "case_id" not in first
    assert first["source_observations"] == [] and len(second["source_observations"]) == 1
    assert all(request.context.state_version is None and request.context.role is None for request in adapter.received)

    # Reopen the original evidence, source and execution services. The built-in
    # inspection adapter factory refuses inference and does not read its key.
    inspection = await install_observed_campaign(plan=plan, repository_root=ROOT, authority_directory=authority,
        bundle_directory=bundles, runtime_config=runtime, inspection_only=True)
    chosen, restored = read_campaign_attempts(results, (plan,))
    saved, = restored
    assert chosen == (config.config_id,)
    assert (saved.record, saved.calls, saved.source_receipts) == (
        attempt.record, attempt.calls, attempt.source_receipts,
    )
    assert inspection.check_recorded_attempt is not None
    await inspection.check_recorded_attempt(config, saved)
    assert len(adapter.received) == 2

    if dt_tool:
        original_read = type(ROOT).read_bytes

        def changed_map(path: Path) -> bytes:
            raw = original_read(path)
            if path == ROOT / "digital_twin/seed/campus_buildings.json":
                return raw + b"\n"
            return raw

        monkeypatch.setattr(type(ROOT), "read_bytes", changed_map)
        with pytest.raises(RawSourceError) as caught:
            await inspection.check_recorded_attempt(config, saved)
        assert caught.value.code == PROFILE_SOURCE_MISMATCH
    await installed.close()
    await inspection.close()
