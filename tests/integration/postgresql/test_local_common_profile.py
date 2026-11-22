"""Real PostgreSQL composition with deterministic replies; no model or network provider."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from incident_platform.experiments.common_checkpoint import CommonCheckpointStore
from incident_platform.experiments.common_execution import execute_common_batch
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.local_common_environment import installed_environment
from incident_platform.experiments.local_common_profile import (
    frozen_plan,
    installed_sources,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.local_tool_transformers import MODEL
from incident_platform.inference.model import (
    SETTING_NAMES,
    EffectiveSetting,
    ToolRequest,
)
from local_common_dry_fixtures import retain_scripted_inputs
from test_common_runner import EngineeringReplies

ROOT = Path(__file__).resolve().parents[3]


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
async def test_profile_actual_state_owner_sources_archive_and_fresh_inspection(
    database, tmp_path, cell, operations
):
    plan, catalog = frozen_plan(ROOT, "profile-postgres")
    plan = FrozenCommonPlan(
        policy_version=plan.policy_version, configs=(plan.configs[cell],)
    )

    capture = os.environ.get("LOCAL_COMMON_SCRIPTED_INPUTS")
    destination = (
        None
        if capture is None
        else Path(capture) / (f"b2-cell-{cell}-" + "-".join(operations) + ".json")
    )

    def retain(requests):
        if destination is not None:
            retain_scripted_inputs(
                destination,
                producer="real_postgresql_profile_test",
                case=plan.configs[0].scenario.scenario_id,
                operations=operations,
                requests=tuple(requests),
            )

    retain(())

    class Scripted(EngineeringReplies):
        def __init__(self):
            FakeInferenceAdapter.__init__(
                self,
                [FakeReply(completion_text="{}") for _ in range(len(operations) + 1)],
                provider=MODEL.provider,
            )
            self.invalid = False

        async def generate(self, request):
            reply = await super().generate(request)
            retain(self.received)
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
                        version="1.0.0",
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
            snapshot=Path("unused"),
        )
        return replace(env, adapter_factory=lambda: adapter)

    env = environment()
    for case in installed_sources(ROOT):
        await env.store.retain_source("local-" + case.sop.sop_id, case.sop_bytes)
    await env.store.retain_source(
        "local-dt", (ROOT / "digital_twin/seed/dev-campus/r1.json").read_bytes()
    )
    completed = await execute_common_batch(
        plan,
        env,
        checkpoint_store=CommonCheckpointStore(tmp_path / "authority", env),
        bundle_directory=tmp_path / "bundles",
    )
    attempt = completed.verified.attempts[0]
    assert attempt.record.execution_status == "completed", {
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
    assert attempt.record.terminal_outcome == "human_handoff"
    assert attempt.state_receipt_ids and attempt.observation_receipt_ids
    assert len(attempt.execution.calls) == len(operations) + 1
    assert all(tool.status == "succeeded" for tool in attempt.execution.tools)
    assert len(attempt.execution.tool_updates) == len(operations)
    from incident_platform.sop.evaluation_model import SopEvaluation

    for update in attempt.execution.tool_updates:
        assert update.status == "completed"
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

    fresh = environment()
    inspected = await CommonCheckpointStore(tmp_path / "authority", fresh).latest(plan)
    assert (
        inspected is not None and inspected.manifest_sha256 == completed.manifest_sha256
    )
    assert len(adapter.received) == len(operations) + 1
