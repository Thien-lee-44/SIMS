"""Check model settings and run recovery in PostgreSQL with scripted replies."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.experiments.commands.check_model_input_size import (
    input_file_name,
)
from incident_platform.experiments.inputs.model_tool_settings import (
    build_model_tool_plan,
    installed_sources,
)
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.model_tool_setup import installed_environment
from incident_platform.experiments.runs.tool_run import execute_common_batch
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.experiments.storage.tool_run_checkpoints import (
    CommonCheckpointStore,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import (
    SETTING_NAMES,
    EffectiveSetting,
    SourceToolKind,
    ToolRequest,
)
from incident_platform.inference.transformers_tool_adapter import MODEL
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED
from incident_platform.tools.source_updates import SOURCE_UPDATE_COMPLETED
from scripted_model_runs import save_scripted_inputs
from test_raw_evidence_workflow import ProcedureSampleReplies

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("cell", [1, 3])
@pytest.mark.parametrize(
    "operations",
    [
        ("sop.evaluate",),
        ("sop.missing",),
        ("dt.retrieve",),
        ("dt.retrieve", "sop.evaluate"),
        ("sop.evaluate", "dt.retrieve"),
    ],
)
async def test_benchmark_saves_sources_and_checks_them_after_reopening_database(
    database, tmp_path, cell, operations
):
    plan, catalog = build_model_tool_plan(ROOT, "profile-postgres")
    plan = SourceToolRunPlan(
        policy_version=plan.policy_version, configs=(plan.configs[cell],)
    )

    input_directory = os.environ.get("SCRIPTED_MODEL_INPUTS")
    destination = (
        None
        if input_directory is None
        else Path(input_directory) / input_file_name(plan.configs[0].scenario.scenario_id, operations)
    )

    def save_requests(requests):
        if destination is not None:
            save_scripted_inputs(
                destination,
                producer="real_postgresql_profile_test",
                case=plan.configs[0].scenario.scenario_id,
                operations=operations,
                requests=tuple(requests),
            )

    save_requests(())

    class Scripted(ProcedureSampleReplies):
        def __init__(self):
            FakeInferenceAdapter.__init__(
                self,
                [FakeReply(completion_text="{}") for _ in range(len(operations) + 1)],
                provider=MODEL.provider,
            )
            self.invalid = False

        async def generate(self, request):
            reply = await super().generate(request)
            save_requests(self.received)
            changes = {
                "resolved_model": MODEL,
                "effective_settings": tuple(
                    EffectiveSetting(
                        name=n,
                        requested=request.settings.requested(n),
                        effective=request.settings.requested(n),
                        status="not_requested"
                        if request.settings.requested(n) is None
                        else "applied",
                        reason=None,
                    )
                    for n in SETTING_NAMES
                ),
            }
            if len(self.received) <= len(operations):
                operation = operations[len(self.received) - 1]
                changes["tool_requests"] = (
                    ToolRequest(
                        name="source." + operation,
                        source_kind=SourceToolKind.INCIDENT,
                        arguments_json=json.dumps(
                            {
                                "resource_id": "dt-location"
                                if operation == "dt.retrieve"
                                else "sop-main"
                            }
                        ),
                    ),
                )
            return reply.model_copy(update=changes)

    adapter = Scripted()
    assert adapter.provider == MODEL.provider

    def environment():
        env = installed_environment(
            root=ROOT,
            plan=plan,
            catalog=catalog,
            store=database.store,
            python=Path("unused"),
            model_files=Path("unused"),
        )
        return replace(env, adapter_factory=lambda: adapter)

    env = environment()
    for case in installed_sources(ROOT):
        await env.store.register_source("test-procedure-" + case.sop.sop_id, case.sop_bytes)
    await env.store.register_source(
        "test-campus-map", (ROOT / "digital_twin/seed/campus_buildings.json").read_bytes()
    )
    completed = await execute_common_batch(
        plan,
        env,
        checkpoint_store=CommonCheckpointStore(tmp_path / "authority", env),
        bundle_directory=tmp_path / "bundles",
    )
    attempt = completed.verified.attempts[0]
    assert attempt.record.execution_status == RUN_COMPLETED, {
        "failure_class": attempt.record.failure_class,
        "failure_details": attempt.record.failure_details,
        "request_count": len(attempt.execution.requests),
        "scripted_reply_count": len(adapter.received),
        "call_statuses": [call.status for call in attempt.execution.calls],
        "tool_statuses": [
            (tool.status, tool.error_code) for tool in attempt.execution.tools
        ],
        "update_count": len(attempt.execution.tool_updates),
    }
    assert attempt.record.state_commit_status == "confirmed_durable"
    assert attempt.record.final_outcome == HUMAN_HANDOFF
    assert attempt.state_receipt_ids and attempt.observation_receipt_ids
    assert len(attempt.execution.calls) == len(operations) + 1
    assert all(tool.status == TOOL_CALL_SUCCEEDED for tool in attempt.execution.tools)
    assert len(attempt.execution.tool_updates) == len(operations)
    from incident_platform.sop.evaluation_model import SopEvaluation

    for update in attempt.execution.tool_updates:
        assert update.status == SOURCE_UPDATE_COMPLETED
        assert update.after.state_version == update.before.state_version + 1
        assert update.original_receipt_id != update.refresh_receipt_id
        artifact = update.refresh.artifact
        assert (
            artifact.input.state
            if isinstance(artifact, SopEvaluation)
            else artifact.query.state
        ) == update.after
        before = await env.store.state_at(update.before)
        after = await env.store.state_at(update.after)
        assert (
            after.routing_metadata.retrieval_count
            == before.routing_metadata.retrieval_count + 1
        )
        if isinstance(artifact, SopEvaluation):
            assert len(artifact.input.targets) == 8
            assert len(artifact.input.item_bindings) == 8
            open_ids = {item.missing_information_id for item in after.mandatory_missing_information}
            assert all(
                (binding.kind == "existing") == (binding.missing_information_id in open_ids)
                for binding in artifact.input.item_bindings
            )
    if operations == ("dt.retrieve", "sop.evaluate"):
        # The prior DT proof is not magically rebound to the post-SOP State.
        sop_refresh = attempt.execution.tool_updates[1].refresh.artifact
        assert isinstance(sop_refresh, SopEvaluation)
        assert sop_refresh.input.dt_contexts == ()

    reopened_environment = environment()
    inspected = await CommonCheckpointStore(tmp_path / "authority", reopened_environment).latest(plan)
    assert (
        inspected is not None and inspected.manifest_sha256 == completed.manifest_sha256
    )
    assert len(adapter.received) == len(operations) + 1
