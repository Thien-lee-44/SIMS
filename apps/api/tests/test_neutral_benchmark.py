"""Runnable scenario→owned calls→neutral acceptance→archive; scripted, no quality claims."""

import json
from dataclasses import replace

from neutral_benchmark_fixtures import configured
from test_common_runner import EngineeringReplies, installed

from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.benchmark_runner import BenchmarkEnvironment
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_context import common_policy_version, parse_common_policy
from incident_platform.output.neutral_verifier import NeutralVerifierProfile, verifier_identity


class NeutralEngineeringReplies(EngineeringReplies):
    async def generate(self, request):
        if request.context.role != "verification":
            return await super().generate(request)
        value = json.loads(request.messages[1].content)
        judgments = [{"claim_id": claim["claim_id"], "status": "uncertain", "reason": "Scripted unknown, not model quality.",
            "evidence_refs": claim["original"]["evidence_refs"], "sop_refs": claim["original"]["sop_refs"],
            "digital_twin_refs": claim["original"]["digital_twin_refs"]} for claim in json.loads(value["claim_material_json"])]
        self._replies.append(FakeReply(completion_text=json.dumps({"schema_id": "neutral_verifier_response", "schema_version": "1.0.0",
            "basis": value["context"]["basis"], "judgments": judgments})))
        return await FakeInferenceAdapter.generate(self, request)


def selected_config(flag="B1"):
    config, source = configured(flag)
    document = config.model_dump(mode="json")
    common = document["common_factors"]
    common["inference"]["limits"]["max_input_chars"] = 100000
    common["resources"]["inference_limits"]["max_input_chars"] = 100000
    common["verifier"]["limits"]["max_input_chars"] = 100000
    document["configuration_specific"]["resources"]["inference_limits"]["max_input_chars"] = 100000
    common["acceptance"]["assessor_timeout_ms"] = 60000
    common["acceptance"]["assessor"] = verifier_identity(NeutralVerifierProfile.model_validate(common["verifier"])).model_dump(mode="json")
    common["validator"]["version"] = common_policy_version(parse_common_policy(common["acceptance"]))
    config = ExperimentConfigV6.model_validate(document)
    config = ExperimentConfigV6.model_validate(config.model_copy(update={"config_hash": config_hash_v6(config),
        "shared_factors_fingerprint": shared_hash_v6(config)}))
    return config, source


def raw_environment(config, adapter):
    original, legacy_assessor = installed(adapter)
    factory = original.raw_application

    class NeverCalled:
        async def assess(self, claims):
            raise AssertionError("legacy in-process assessor must not execute")

    def raw(context, owner, scope):
        app = factory(context, owner, scope)
        app._binding = CommonAcceptanceBinding(config.common_factors.acceptance,
            config.common_factors.acceptance.assessor, NeverCalled(), app._binding.sources)
        return app

    async def roles(context):
        raise AssertionError("raw B1 must not construct State/role owners")

    environment = BenchmarkEnvironment(replace(original, raw_application=raw), roles)
    return environment, legacy_assessor


async def test_actual_raw_scenario_archive_and_restart_have_one_neutral_tail(tmp_path, monkeypatch):
    config, _source = selected_config()
    adapter = NeutralEngineeringReplies()
    environment, legacy_assessor = raw_environment(config, adapter)
    import sys

    from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

    from incident_platform.experiments.tool_state import DurableToolStateSession
    from incident_platform.persistence import PostgresStore
    from incident_platform.state.model import IncidentState
    from incident_platform.state.reconstruction import StateReconstructionService
    from incident_platform.state.snapshot import StateSnapshot

    def prohibited(*args, **kwargs):
        raise AssertionError("this raw filesystem fixture attempted State or database access")

    for model in (IncidentState, StateSnapshot):
        for name in ("__init__", "model_validate", "model_construct", "model_validate_json"):
            monkeypatch.setattr(model, name, prohibited)
    monkeypatch.setattr(StateReconstructionService, "reconstruct", prohibited)
    monkeypatch.setattr(DurableToolStateSession, "__init__", prohibited)
    for name in ("__init__", "register_incident", "current_state", "state_at", "commit_delta", "load_history"):
        monkeypatch.setattr(PostgresStore, name, prohibited)
    # Selected fixture-specific tripwire, not a ban on legitimate raw DB evidence stores.
    monkeypatch.setattr(AsyncEngine, "connect", prohibited)
    monkeypatch.setattr(AsyncEngine, "begin", prohibited)
    monkeypatch.setattr(AsyncConnection, "execute", prohibited)
    for name, module in tuple(sys.modules.items()):
        if name.startswith("incident_platform."):
            for function in ("apply_state_delta", "parse_incident_state"):
                if hasattr(module, function):
                    monkeypatch.setattr(module, function, prohibited)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-benchmark-owner")
    result = await owner.execute()
    attempt, = result.verified.attempts
    assert attempt.record.execution_status == "completed", attempt.record.failure_details
    assert attempt.record.terminal_outcome == "human_handoff"
    assert attempt.record.state_commit_status == "not_applicable" and not attempt.terminal_actions
    assert len(adapter.received) == 3 and attempt.record.usage.llm_calls.value == 3
    assert [request.context.role for request in adapter.received].count("verification") == 1
    assert attempt.execution.acceptance.context.counts.agent_call_count == 2
    assert all(request.context.state_version is None for request in adapter.received)
    assert legacy_assessor.calls == 0
    before = len(adapter.received)
    restarted = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="synthetic-benchmark-owner")
    assert (await restarted.execute()).manifest_sha256 == result.manifest_sha256
    assert len(adapter.received) == before
    assert attempt.recovery.source_material
