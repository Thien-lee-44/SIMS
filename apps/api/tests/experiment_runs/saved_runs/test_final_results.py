"""Run selected cases with checked sources and replies written for the test."""

import asyncio
from collections import Counter
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

import pytest
from test_workflow_runtime_setup import install_private_doubles, private_config
from workflow_plan_setup import ROOT, observed_template

from incident_platform.contracts.baselines import B1
from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.settings import (
    ObservedNativePlan,
    add_run_settings_hashes,
)
from incident_platform.experiments.runs.run_selected_cases import run_selected_cases
from incident_platform.experiments.runs.set_up_case import install_observed_campaign
from incident_platform.experiments.storage.campaign_results import (
    ExportIntegrityError,
    read_campaign_attempts,
    save_case_attempt,
    start_campaign,
)
from incident_platform.experiments.storage.run_records import RUN_FAILED
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import (
    AdapterResponse,
    InferenceRequest,
    SourceToolKind,
    ToolRequest,
)
from incident_platform.sop import source_profile


@pytest.mark.parametrize(
    "workers,interrupted", [(1, False), (2, False), (2, True)],
    ids=["one_case_at_a_time", "overlapping_cases", "interrupted_after_a_result"],
)
async def test_run_verifies_matched_cases_without_campaign_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int, interrupted: bool,
) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    test_wait_seconds = 30
    with monkeypatch.context() as temporary_patch:
        temporary_patch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
        # The test cancels the blocked reply after the other case has saved its result.
        # Keep the test model's deadline longer than the wait for that save.
        template = observed_template(model_timeout_ms=2_000 * test_wait_seconds if interrupted else None)
        pair = planner.build_observed_plans(ROOT, template)
    plans = []
    for plan in pair:
        b1 = next(cfg for cfg in plan.configs if cfg.configuration == B1)
        document = b1.model_dump(mode="json")
        resources = document["common_factors"]["resources"]
        resources["tool_timeout_ms"] = 60_000
        resources["tool_limits"]["max_timeout_ms"] = 60_000
        resources["tool_limits"]["max_attempts"] = 1
        plans.append(ObservedNativePlan.model_validate(plan.model_copy(update={
            "configs": (add_run_settings_hashes(document),),
        })))

    install_private_doubles(monkeypatch)
    runtime = private_config(tmp_path, tuple(plans))
    installations, adapters = {}, {}
    first_requests: list[str] = []
    both_requested = asyncio.Event()
    request_finished: list[str] = []

    class CaseAdapter(FakeInferenceAdapter):
        def __init__(self, condition: str, provider: str) -> None:
            super().__init__((
                FakeReply(tool_requests=(ToolRequest(name=SOP_CHECK_TOOL, source_kind=SourceToolKind.CASE,
                    arguments_json='{"resource_id":"sop-main"}'),)),
                FakeReply(completion_text="scripted-invalid-output-not-json"),
            ), provider=provider,
                supported_settings=frozenset({"temperature", "top_p", "max_output_tokens", "seed"}))
            self.condition = condition

        async def generate(self, request: InferenceRequest) -> AdapterResponse:
            first_request = not self.received
            if first_request:
                first_requests.append(self.condition)
                if len(first_requests) == 2:
                    both_requested.set()
                if workers > 1:
                    await both_requested.wait()
                if interrupted and self.condition == "on":
                    await asyncio.Future()
            reply = await super().generate(request)
            if first_request:
                request_finished.append(self.condition)
            return reply

    try:
        for plan in plans:
            config = plan.configs[0]
            condition = config.dt_condition
            authority = tmp_path / condition / "private"
            installation = await install_observed_campaign(plan=plan, repository_root=ROOT,
                authority_directory=authority, bundle_directory=tmp_path / condition / "bundles",
                runtime_config=runtime)
            # The procedure service reads and verifies the SOP in both runs.
            adapter = CaseAdapter(condition, config.common_factors.model.provider)
            adapters[condition] = adapter
            installations[condition] = replace(installation,
                environment=replace(installation.environment, adapter_factory=lambda _config, value=adapter: value))

        finished = []
        semantic_installs: Counter[str] = Counter()
        seed_reads: Counter[str] = Counter()
        current_condition = ContextVar("test_case_condition", default="")
        original_install = source_profile._install_case_sources
        original_read_bytes = Path.read_bytes

        def count_install(root):
            scope = source_profile._source_inspection.get()
            if scope is not None and scope.active:
                semantic_installs[current_condition.get()] += 1
            return original_install(root)

        def count_read(path):
            scope = source_profile._source_inspection.get()
            if scope is not None and scope.active and path == ROOT / "digital_twin/seed/campus_buildings.json":
                seed_reads[current_condition.get()] += 1
            return original_read_bytes(path)

        monkeypatch.setattr(source_profile, "_install_case_sources", count_install)
        monkeypatch.setattr(Path, "read_bytes", count_read)

        def start_case(config, _settled, _total):
            current_condition.set(config.dt_condition)

        async def final_result(config, attempt):
            assert semantic_installs[config.dt_condition] == 1
            assert seed_reads[config.dt_condition] > 1
            assert source_profile._source_inspection.get() is None
            assert len(adapters[config.dt_condition].received) == 2
            assert not (tmp_path / config.dt_condition / "private" / "campaign-checkpoints").exists()
            finished.append((config.dt_condition, attempt))

        folder = tmp_path / "results"
        start_campaign(folder, tuple(plan.configs[0] for plan in plans))
        saved_off = asyncio.Event()

        def save_attempt(attempt):
            save_case_attempt(folder, attempt)
            if attempt.record.dt_condition == "off":
                saved_off.set()

        run = run_selected_cases(
            installations=installations, on_result=final_result, save_attempt=save_attempt,
            workers=workers, on_cell_start=start_case,
        )
        if interrupted:
            task = asyncio.create_task(run)
            try:
                await asyncio.wait_for(saved_off.wait(), timeout=test_wait_seconds)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            selected, saved = read_campaign_attempts(folder, tuple(plans))
            assert len(selected) == 2
            assert [item.record.dt_condition for item in saved] == ["off"]
            assert saved[0].action_trace.events
            assert saved[0].ingestion_trace.trace_id == saved[0].record.ingestion_trace_id
            assert not finished  # Printed results wait for plan order.
            with pytest.raises(FileExistsError):
                start_campaign(folder, tuple(plan.configs[0] for plan in plans))
            assert read_campaign_attempts(folder, tuple(plans)) == (selected, saved)
            path = folder / saved[0].record.config_id / saved[0].record.run_id / "attempt.json"
            path.write_bytes(path.read_bytes() + b" ")
            with pytest.raises(ExportIntegrityError, match="file hash differs"):
                read_campaign_attempts(folder, tuple(plans))
            return
        attempts = await asyncio.wait_for(run, timeout=test_wait_seconds)
        _, saved = read_campaign_attempts(folder, tuple(plans))
        assert saved == attempts
        assert [condition for condition, _ in finished] == ["on", "off"]
        assert tuple(attempt for _, attempt in finished) == attempts
        assert set(first_requests) == set(request_finished) == {"on", "off"}
        assert len({attempt.record.run_id for attempt in attempts}) == 2
        assert len({attempt.record.incident_id for attempt in attempts}) == 2
        assert len({attempt.record.trace_id for attempt in attempts}) == 2
        for condition, attempt in finished:
            assert attempt.record.execution_status == RUN_FAILED and attempt.record.failure_class == "invalid_output"
            assert attempt.record.usage.llm_calls.value == 2 and len(attempt.source_receipts) == 1
            assert attempt.tools[0].status == "succeeded"
            assert (tmp_path / condition / "private" / "sources").is_dir()  # the initial source selection stayed in effect
        assert not tuple(tmp_path.rglob("manifest.json"))
    finally:
        for installation in installations.values():
            await installation.close()
