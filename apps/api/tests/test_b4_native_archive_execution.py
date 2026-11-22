"""Native B4 owner/archive composition with scripted transaction doubles.

This exercises an already ingested owner and explicit fixture routing facts;
it is neither a model run nor validation of a production routing policy.
"""

import pytest
import test_owned_adaptive_admission
from neutral_matrix_fixtures import matrix
from test_owned_adaptive_workflow import sourceful

from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowBridge
from incident_platform.experiments.b4_native_archive import (
    verify_b4_native_archive,
    write_b4_native_archive,
)
from incident_platform.experiments.b4_native_records import freeze_b4_native_config
from incident_platform.experiments.b4_native_runner import (
    recover_b4_native_attempt,
    run_b4_native_attempt,
)
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.records import FactorReference
from incident_platform.output.common_context import common_policy_version


def reference_config(profile):
    """Freeze the actual fixture owner's resources as its explicit B3 reference."""
    plan, _source = matrix()
    document = plan.configs[-1].model_dump(mode="json")
    role = profile.model_dump(mode="json")
    common = document["common_factors"]
    for name in ("model", "acceptance", "verifier"):
        common[name] = role[name]
    common["inference"].update(
        settings={**role["settings"], "seed": None},
        limits=role["limits"], timeout_ms=role["timeout_ms"],
    )
    document["randomness"]["requested_seed"] = role["settings"]["seed"]
    common["validator"] = FactorReference.resolved(
        "common-output-acceptance", common_policy_version(profile.acceptance)
    ).model_dump(mode="json")
    for name in (
        "source_profile", "tool_limits", "tool_policy", "tool_timeout_ms",
        "trace_limits", "max_tools_per_call",
    ):
        common["resources"][name] = role[name]
    common["resources"].update(
        inference_limits=role["limits"], max_calls=profile.bounds.max_agent_calls,
    )
    document["configuration_specific"]["profile"] = role
    document["configuration_specific"]["orchestration"].update(role["role_execution"])
    parsed = ExperimentConfigV6.model_validate(document)
    return ExperimentConfigV6.model_validate(parsed.model_copy(update={
        "config_hash": config_hash_v6(parsed),
        "shared_factors_fingerprint": shared_hash_v6(parsed),
    }))


@pytest.mark.asyncio
async def test_native_b4_archive_preserves_owned_execution_and_read_only_recovery(
    monkeypatch, tmp_path,
) -> None:
    original_profile = test_owned_adaptive_admission.neutral_profile()
    # Use the native shared transport's two-entry tool bound in the owner too.
    bounded_profile = original_profile.model_copy(update={
        "tool_limits": original_profile.tool_limits.model_copy(update={"max_attempts": 2}),
    })
    monkeypatch.setattr(test_owned_adaptive_admission, "neutral_profile", lambda: bounded_profile)
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    profile = workflow.profile.adaptive.episode
    config = freeze_b4_native_config(
        config_id="scripted-native-b4", reference_b3=reference_config(profile),
        workflow_profile=workflow.profile,
    )
    bridge = B4OwnedWorkflowBridge(workflow, profile)
    identity = {
        "workflow_id": "workflow", "run_id": created.execution.initial_basis.run_id,
        "incident_id": created.execution.initial_basis.incident_id,
        "trace_id": created.execution.trace_id, "source_receipt_ids": (),
    }
    attempt = await run_b4_native_attempt(
        config, bridge, **identity,
        expected_initial_basis=created.execution.initial_basis,
    )
    calls = len(adapter.received)
    assert calls == 4
    assert attempt.record.workflow_disposition == "assessed_terminal"
    assert attempt.record.usage.llm_calls.value == calls
    assert attempt.record.usage.provider_cost.amount is None
    recovered = await recover_b4_native_attempt(config, bridge, workflow_id="workflow")
    assert recovered.record == attempt.record
    assert len(adapter.received) == calls
    archive = tmp_path / "native-owner"
    manifest = write_b4_native_archive(
        archive, config, planned_run_ids=(identity["run_id"],), attempts=(attempt,),
    )
    assert verify_b4_native_archive(archive) == manifest
    assert len(adapter.received) == calls
