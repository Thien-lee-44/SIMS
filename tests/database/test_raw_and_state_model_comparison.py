"""Four comparison runs with scripted replies and the B2 source services."""

import json
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from typing import NoReturn

import pytest
from conftest import Database
from scripted_model_runs import save_scripted_inputs
from test_raw_evidence_workflow import ProcedureSampleReplies

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.incident_reply import (
    ADD_INCIDENT_DETAILS_TO_REPLY,
    HUMAN_HANDOFF,
    INCIDENT_ANSWER_FIELDS,
)
from incident_platform.experiments.inputs.model_tool_settings import (
    build_model_tool_plan,
    installed_sources,
    installed_tool_settings_id,
    transport_registry,
)
from incident_platform.experiments.inputs.reasoning_input import (
    RUN_INPUT_INCIDENT_STATE,
    RUN_INPUT_RAW_EVIDENCE,
)
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.model_tool_setup import installed_environment
from incident_platform.experiments.runs.run_tool_cases import (
    CommonAttemptEnvironment,
    common_source,
)
from incident_platform.experiments.runs.tool_run import execute_common_batch
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
from incident_platform.experiments.storage.publish_files import (
    load_final_result,
)
from incident_platform.experiments.storage.run_records import NO_STATE_TO_SAVE, RUN_COMPLETED
from incident_platform.experiments.storage.tool_run_archive import verify_common_export
from incident_platform.experiments.storage.tool_run_checkpoints import (
    CommonCheckpointStore,
)
from incident_platform.inference.model import (
    SETTING_NAMES,
    AdapterResponse,
    EffectiveSetting,
    InferenceRequest,
)
from incident_platform.inference.transformers_tool_adapter import MODEL
from incident_platform.inference.transformers_tool_messages import TransformersToolCodec
from incident_platform.inference.transformers_tool_settings import (
    native_rendering_identity,
)
from incident_platform.output.model import OutputKind
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.state.model import IncidentState
from incident_platform.state.rebuild import StateRebuilder
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED
from incident_platform.tools.source_contracts import SOURCE_TOOL_DECLARATIONS
from incident_platform.tools.tool_state import DurableToolStateSession

ROOT = Path(__file__).resolve().parents[2]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


class ScriptedProfile(ProcedureSampleReplies):
    """Same selected identity as the existing smoke; never a model execution claim."""

    provider = MODEL.provider

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        result = await super().generate(request)
        return result.model_copy(update={
            "resolved_model": MODEL,
            "effective_settings": tuple(EffectiveSetting(
                name=name, requested=request.settings.requested(name),
                effective=request.settings.requested(name),
                status="not_requested" if request.settings.requested(name) is None else "applied",
                reason=None,
            ) for name in SETTING_NAMES),
        })


def prohibit_state(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("B1 must not create incident state or access the database.")


async def test_paired_selected_profile_keeps_preflight_outputs_and_restart(
    database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, catalog = build_model_tool_plan(ROOT, "compare_reports_and_state")
    # Check that both conditions use matching settings after loading the plan.
    plan = SourceToolRunPlan.model_validate_json(plan.model_dump_json())
    write_json(tmp_path / "plan.json", plan.model_dump(mode="json"))
    write_json(tmp_path / "rendering-identity.json",
           native_rendering_identity(transport_registry(), SOURCE_TOOL_DECLARATIONS))
    pairs = []
    for left, right in zip(plan.configs[::2], plan.configs[1::2], strict=True):
        assert (left.configuration, right.configuration) == (B1, B2)
        assert left.common_factors == right.common_factors
        assert left.common_factors.resources.response_contract == INCIDENT_ANSWER_FIELDS
        assert left.common_factors.resources.response_adapter == ADD_INCIDENT_DETAILS_TO_REPLY
        assert left.comparison_inputs_hash == right.comparison_inputs_hash
        assert left.configuration_specific.reasoning_input == RUN_INPUT_RAW_EVIDENCE
        assert right.configuration_specific.reasoning_input == RUN_INPUT_INCIDENT_STATE
        assert left.common_factors.evaluation.status == "unresolved"
        pairs.append({
            "scenario_id": left.scenario.scenario_id,
            "config_ids": [left.config_id, right.config_id],
            "declared_common_factors_equal": True,
            "comparison_inputs_hash": left.comparison_inputs_hash.model_dump(mode="json"),
            "comparison_status": "unverified",
            "reasons": [left.common_factors.evaluation.reason,
                        "real model/worker execution is not measured by a scripted provider"],
        })

    def environment(adapter: ScriptedProfile) -> CommonAttemptEnvironment:
        original = installed_environment(root=ROOT, plan=plan, catalog=catalog,
            store=database.store, python=Path("unused"), model_files=Path("unused"))
        return replace(original, adapter_factory=lambda: adapter)

    # Actual installed source/config/replay identity checks precede any dispatch.
    preflight_environment = environment(ScriptedProfile())
    for config in plan.configs:
        common_source(config, preflight_environment)
        assert config.common_factors.inference.settings.settings_id == installed_tool_settings_id()
    write_json(tmp_path / "preflight.json", {
        "scope": "comparison_with_test_replies",
        "checks": ["SourceToolRunPlan cross-cell values/prompt/source/randomization",
                   "Check the linked source files and saved run inputs",
                   "installed native settings identity"],
        "identity_checks_passed": True, "pairs": pairs,
        "provider_calls": 0, "worker_runtime_verified": False,
        "quality_metrics": "not_computed", "sop_dt_scores": "not_computed",
    })
    for source in installed_sources(ROOT):
        await preflight_environment.store.register_source("test-procedure-" + source.sop.sop_id, source.sop_bytes)
    await preflight_environment.store.register_source(
        "test-campus-map", (ROOT / "digital_twin/seed/campus_buildings.json").read_bytes())

    outcomes = []
    for config in plan.configs:
        directory = tmp_path / config.config_id
        directory.mkdir()
        cell = SourceToolRunPlan(policy_version=plan.policy_version, configs=(config,))
        adapter = ScriptedProfile()
        env = environment(adapter)
        with monkeypatch.context() as guard:
            if config.configuration == B1:
                # Keep the existing raw smoke's independent no-hidden-State guard.
                guard.setattr(database.store.engine.sync_engine.pool, "connect", prohibit_state)
                for method in ("__init__", "model_validate", "model_construct", "model_validate_json"):
                    guard.setattr(IncidentState, method, prohibit_state)
                guard.setattr(DurableToolStateSession, "__init__", prohibit_state)
                guard.setattr(StateRebuilder, "rebuild", prohibit_state)
                env = replace(env, state_application=prohibit_state)
                for method in ("register_incident", "current_state", "state_at", "commit_delta",
                               "save_source_tool_change"):
                    guard.setattr(PostgresStore, method, prohibit_state)
            completed = await execute_common_batch(cell, env,
                checkpoint_store=CommonCheckpointStore(directory / "authority", env),
                bundle_directory=directory / "bundles")
            attempt = completed.verified.attempts[0]
            assert attempt.record.execution_status == RUN_COMPLETED
            assert attempt.record.final_outcome == HUMAN_HANDOFF
            assert attempt.execution.acceptance.result.output is None
            assert attempt.execution.payload_adaptation is not None
            assert attempt.execution.payload_adaptation.reply_rule == ADD_INCIDENT_DETAILS_TO_REPLY
            assert attempt.execution.payload_adaptation.output is not None
            assert attempt.execution.payload_adaptation.output.schema_id == OutputKind.WITH_CONTEXT
            assert "schema_version" not in attempt.execution.payload_adaptation.output.model_dump()
            assert len(attempt.execution.calls) == len(adapter.received) == 2
            assert len(attempt.execution.tools) == 1
            assert attempt.execution.tools[0].status == TOOL_CALL_SUCCEEDED
            assert load_final_result(
                completed.directory, expected_kind="model-tool-run", expected_entry="manifest.json",
            ) is not None
            assert all(
                not (path / FINAL_RESULT_NAME).exists()
                for path in (directory / "bundles").iterdir() if path != completed.directory
            )
            unmarked = copytree(
                completed.directory, directory / "saved_without_index",
                ignore=lambda _path, names: [name for name in names if name == FINAL_RESULT_NAME],
            )
            original = await verify_common_export(unmarked, environment=env, expected_plan=cell)
            assert original.content == completed.verified.content
            assert original.attempts[0].record.final_outcome == attempt.record.final_outcome
            if config.configuration == B1:
                assert not attempt.state_receipt_ids and not attempt.observation_receipt_ids
                assert attempt.record.state_commit_status == NO_STATE_TO_SAVE
            else:
                assert attempt.state_receipt_ids and attempt.observation_receipt_ids
                assert attempt.record.state_commit_status == "confirmed_durable"
            save_scripted_inputs(directory / "native-inputs.json", producer="paired_profile_test",
                case=config.scenario.scenario_id, operations=("sop.evaluate",),
                requests=tuple(adapter.received))
            codec = TransformersToolCodec(transport_registry(), SOURCE_TOOL_DECLARATIONS)
            for request, call in zip(attempt.execution.requests, attempt.execution.calls, strict=True):
                assert request.model == call.resolved_model == MODEL
                assert request.settings == config.common_factors.inference.settings
                assert codec.payload(request) == codec.payload(
                    InferenceRequest.model_validate_json(request.model_dump_json()))
            # A new run instance uses the installed sources and the same database.
            # A new adapter exposes any unexpected call after restart.
            restart_adapter = ScriptedProfile()
            reopened_environment = environment(restart_adapter)
            if config.configuration == B1:
                reopened_environment = replace(reopened_environment, state_application=prohibit_state)
            restarted = await execute_common_batch(cell, reopened_environment,
                checkpoint_store=CommonCheckpointStore(directory / "authority", reopened_environment),
                bundle_directory=directory / "bundles")
            assert restarted.manifest_sha256 == completed.manifest_sha256
            assert not restart_adapter.received
            outcomes.append({
                "config_id": config.config_id, "configuration": config.configuration,
                "run_id": attempt.record.run_id, "manifest_sha256": completed.manifest_sha256,
                "scripted_dispatches": len(adapter.received), "restart_dispatches": 0,
                "restart_manifest_sha256": restarted.manifest_sha256,
                "state_commit_status": attempt.record.state_commit_status,
                "final_outcome": attempt.record.final_outcome,
                "same_model_input_after_reload": True,
            })
            write_json(tmp_path / "outcomes.json", outcomes)
    assert len(outcomes) == 4
