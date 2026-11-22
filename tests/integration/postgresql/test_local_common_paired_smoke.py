"""Four selected-profile cells with scripted replies and actual B2 source owners."""

import json
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest
from conftest import Database
from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
from incident_platform.experiments.common_execution import execute_common_batch
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import (
    CommonAttemptEnvironment,
    common_source,
)
from incident_platform.experiments.local_common_environment import installed_environment
from incident_platform.experiments.local_common_profile import (
    DECLARATIONS,
    frozen_plan,
    installed_sources,
    profile_settings_version,
    transport_registry,
)
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.local_tool_codec import LocalToolCodec
from incident_platform.inference.local_tool_identity import native_rendering_identity
from incident_platform.inference.local_tool_transformers import MODEL
from incident_platform.inference.model import (
    SETTING_NAMES,
    AdapterResponse,
    EffectiveSetting,
    InferenceRequest,
)
from incident_platform.persistence.store import PostgresStore
from incident_platform.state.model import IncidentState
from incident_platform.state.reconstruction import StateReconstructionService
from local_common_dry_fixtures import retain_scripted_inputs
from test_common_runner import EngineeringReplies

ROOT = Path(__file__).resolve().parents[3]


def retain(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


class ScriptedProfile(EngineeringReplies):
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
    raise AssertionError("raw B1 must not construct State or access the database")


async def test_paired_selected_profile_retains_preflight_outputs_and_restart(
    database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, catalog = frozen_plan(ROOT, "simulated-native-paired-105-r1")
    # Run the existing cross-cell validator on serialized frozen inputs, not just hashes.
    plan = FrozenCommonPlan.model_validate_json(plan.model_dump_json())
    retain(tmp_path / "plan.json", plan.model_dump(mode="json"))
    retain(tmp_path / "rendering-identity.json",
           native_rendering_identity(transport_registry(), DECLARATIONS))
    pairs = []
    for left, right in zip(plan.configs[::2], plan.configs[1::2], strict=True):
        assert (left.configuration, right.configuration) == ("B1", "B2")
        assert left.common_factors == right.common_factors
        assert left.shared_factors_fingerprint == right.shared_factors_fingerprint
        assert left.configuration_specific.reasoning_input == "raw_evidence"
        assert right.configuration_specific.reasoning_input == "canonical_incident_state"
        assert left.common_factors.evaluation.status == "unresolved"
        pairs.append({
            "scenario_id": left.scenario.scenario_id,
            "config_ids": [left.config_id, right.config_id],
            "declared_common_factors_equal": True,
            "shared_factors_fingerprint": left.shared_factors_fingerprint.model_dump(mode="json"),
            "comparison_status": "unverified",
            "reasons": [left.common_factors.evaluation.reason,
                        "real model/worker execution is not measured by a scripted provider"],
        })

    def environment(adapter: ScriptedProfile) -> CommonAttemptEnvironment:
        original = installed_environment(root=ROOT, plan=plan, catalog=catalog,
            store=database.store, python=Path("unused"), snapshot=Path("unused"))
        return replace(original, adapter_factory=lambda: adapter)

    # Actual installed source/config/replay identity checks precede any dispatch.
    preflight_environment = environment(ScriptedProfile())
    for config in plan.configs:
        common_source(config, preflight_environment)
        assert config.common_factors.inference.settings.settings_version == profile_settings_version()
    retain(tmp_path / "preflight.json", {
        "scope": "simulated_selected_profile_engineering",
        "checks": ["FrozenCommonPlan cross-cell values/prompt/source/randomization",
                   "common_source/verify_identities_v5 installed source/config/replay origin",
                   "installed native settings identity"],
        "identity_checks_passed": True, "pairs": pairs,
        "live_model_calls": 0, "worker_runtime_verified": False,
        "quality_metrics": "not_computed", "sop_dt_scores": "not_computed",
    })
    for source in installed_sources(ROOT):
        await preflight_environment.store.retain_source("local-" + source.sop.sop_id, source.sop_bytes)
    await preflight_environment.store.retain_source(
        "local-dt", (ROOT / "digital_twin/seed/dev-campus/r1.json").read_bytes())

    outcomes = []
    for config in plan.configs:
        directory = tmp_path / config.config_id
        directory.mkdir()
        cell = FrozenCommonPlan(policy_version=plan.policy_version, configs=(config,))
        adapter = ScriptedProfile()
        env = environment(adapter)
        with monkeypatch.context() as guard:
            if config.configuration == "B1":
                # Keep the existing raw smoke's independent no-hidden-State guard.
                guard.setattr(database.store.engine.sync_engine.pool, "connect", prohibit_state)
                for method in ("__init__", "model_validate", "model_construct", "model_validate_json"):
                    guard.setattr(IncidentState, method, prohibit_state)
                guard.setattr(DurableToolStateSession, "__init__", prohibit_state)
                guard.setattr(StateReconstructionService, "reconstruct", prohibit_state)
                env = replace(env, state_application=prohibit_state)
                for method in ("register_incident", "current_state", "state_at", "commit_delta",
                               "commit_owned_source_tool_delta"):
                    guard.setattr(PostgresStore, method, prohibit_state)
            completed = await execute_common_batch(cell, env,
                checkpoint_store=CommonCheckpointStore(directory / "authority", env),
                bundle_directory=directory / "bundles")
            attempt = completed.verified.attempts[0]
            assert attempt.record.execution_status == "completed"
            assert attempt.record.terminal_outcome == "human_handoff"
            assert attempt.execution.acceptance.result.output is None
            assert len(attempt.execution.calls) == len(adapter.received) == 2
            assert len(attempt.execution.tools) == 1
            assert attempt.execution.tools[0].status == "succeeded"
            if config.configuration == "B1":
                assert not attempt.state_receipt_ids and not attempt.observation_receipt_ids
                assert attempt.record.state_commit_status == "not_applicable"
            else:
                assert attempt.state_receipt_ids and attempt.observation_receipt_ids
                assert attempt.record.state_commit_status == "confirmed_durable"
            retain_scripted_inputs(directory / "native-inputs.json", producer="paired_profile_test",
                case=config.scenario.scenario_id, operations=("sop.evaluate",),
                requests=tuple(adapter.received))
            codec = LocalToolCodec(transport_registry(), DECLARATIONS)
            for request, call in zip(attempt.execution.requests, attempt.execution.calls, strict=True):
                assert request.model == call.resolved_model == MODEL
                assert request.settings == config.common_factors.inference.settings
                assert codec.payload(request) == codec.payload(
                    InferenceRequest.model_validate_json(request.model_dump_json()))
            # Fresh composition uses installed originals and the still-live DB owners.
            # A fresh adapter makes accidental restart dispatch fail the count assertion.
            restart_adapter = ScriptedProfile()
            fresh = environment(restart_adapter)
            if config.configuration == "B1":
                fresh = replace(fresh, state_application=prohibit_state)
            restarted = await execute_common_batch(cell, fresh,
                checkpoint_store=CommonCheckpointStore(directory / "authority", fresh),
                bundle_directory=directory / "bundles")
            assert restarted.manifest_sha256 == completed.manifest_sha256
            assert not restart_adapter.received
            outcomes.append({
                "config_id": config.config_id, "configuration": config.configuration,
                "run_id": attempt.record.run_id, "manifest_sha256": completed.manifest_sha256,
                "scripted_dispatches": len(adapter.received), "restart_dispatches": 0,
                "restart_manifest_sha256": restarted.manifest_sha256,
                "state_commit_status": attempt.record.state_commit_status,
                "terminal_outcome": attempt.record.terminal_outcome,
                "native_projection_roundtrip_equal": True,
            })
            retain(tmp_path / "outcomes.json", outcomes)
    assert len(outcomes) == 4
