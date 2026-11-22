"""A small real owner fixture, no provider or audit/archive for in-memory origins."""

from dataclasses import replace
from pathlib import Path

import pytest
from observed_native_fixtures import ROOT, observed_template
from test_observed_runtime_installation import install_private_doubles, private_config

from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_final_only import run_final_only
from incident_platform.experiments.observed_native_records import ObservedNativePlan, freeze_observed_config
from incident_platform.experiments.observed_runtime_installation import install_observed_campaign
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import ToolRequest
from incident_platform.sop import development_profile


async def test_final_only_runs_owned_matched_b1_without_intermediate_campaign_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    with monkeypatch.context() as local:
        local.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
        pair = planner.build_observed_plans(ROOT, observed_template())
    plans = []
    for plan in pair:
        b1 = next(cfg for cfg in plan.configs if cfg.configuration == "B1")
        document = b1.model_dump(mode="json")
        resources = document["common_factors"]["resources"]
        resources["tool_timeout_ms"] = 60_000
        resources["tool_limits"]["max_timeout_ms"] = 60_000
        resources["tool_limits"]["max_attempts"] = 1
        plans.append(ObservedNativePlan.model_validate(plan.model_copy(update={
            "configs": (freeze_observed_config(document),),
        })))

    install_private_doubles(monkeypatch)
    runtime = private_config(tmp_path, tuple(plans))
    installations, adapters = {}, {}
    try:
        for plan in plans:
            config = plan.configs[0]
            condition = config.dt_condition
            authority = tmp_path / condition / "private"
            installation = await install_observed_campaign(plan=plan, repository_root=ROOT,
                authority_directory=authority, bundle_directory=tmp_path / condition / "bundles",
                runtime_config=runtime)
            # Real source owner reads and verifies the SOP on both arms; only model replies are scripted.
            adapter = FakeInferenceAdapter((
                FakeReply(tool_requests=(ToolRequest(name="source.sop.evaluate", version="2.0.0",
                    arguments_json='{"resource_id":"sop-main"}'),)),
                FakeReply(completion_text="scripted-invalid-output-not-json"),
            ), provider=config.common_factors.model.provider,
                supported_settings=frozenset({"temperature", "top_p", "max_output_tokens", "seed"}))
            adapters[condition] = adapter
            installations[condition] = replace(installation,
                environment=replace(installation.environment, adapter_factory=lambda _config, value=adapter: value))

        monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.OwnedObservedCampaignProducer._publish",
            lambda *_a, **_kw: pytest.fail("final-only must not write a campaign checkpoint"))
        finished = []
        semantic_installs = fresh_seed_reads = 0
        original_install = development_profile._install_development_source_profile
        original_read_bytes = Path.read_bytes

        def count_install(root):
            nonlocal semantic_installs
            scope = development_profile._source_inspection.get()
            if scope is not None and scope.active:
                semantic_installs += 1
            return original_install(root)

        def count_read(path):
            nonlocal fresh_seed_reads
            scope = development_profile._source_inspection.get()
            if scope is not None and scope.active and path == ROOT / "digital_twin/seed/dev-campus/r1.json":
                fresh_seed_reads += 1
            return original_read_bytes(path)

        monkeypatch.setattr(development_profile, "_install_development_source_profile", count_install)
        monkeypatch.setattr(Path, "read_bytes", count_read)

        async def final_result(config, attempt):
            nonlocal fresh_seed_reads
            assert semantic_installs == len(finished) + 1
            assert fresh_seed_reads > 1
            assert development_profile._source_inspection.get() is None
            fresh_seed_reads = 0
            assert len(adapters[config.dt_condition].received) == 2
            assert not (tmp_path / config.dt_condition / "private" / "campaign-checkpoints").exists()
            finished.append((config.dt_condition, attempt))

        attempts = await run_final_only(installations=installations, on_final=final_result)
        assert [condition for condition, _ in finished] == ["on", "off"]
        assert tuple(attempt for _, attempt in finished) == attempts
        for condition, attempt in finished:
            assert attempt.record.execution_status == "failed" and attempt.record.failure_class == "invalid_output"
            assert attempt.record.usage.llm_calls.value == 2 and len(attempt.source_receipts) == 1
            assert attempt.tools[0].status == "succeeded"
            assert (tmp_path / condition / "private" / "sources").is_dir()  # actual source ownership remained
        assert not tuple(tmp_path.rglob("manifest.json"))
    finally:
        for installation in installations.values():
            await installation.close()
