"""Same-condition B3 reference binding from an actual scripted original archive.

This source1 fixture exercises the identity seam, not DEV30 source2 admission.
"""

import pytest
from test_b4_workflow_installation import scenario_installation

from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.dev30_b4 import Dev30B4Cell, bind_dev30_b4_attempt_ids
from incident_platform.experiments.dev30_catalog import Dev30Case


async def test_b3_reference_binding_derives_original_incident_and_rejects_wrong_selection(monkeypatch, tmp_path):
    config, environment, adapter, _store, _storage = scenario_installation(monkeypatch)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1",
                               configs=(config.reference_b3,))
    producer = OwnedBenchmarkProducer(plan, environment,
        authority_directory=tmp_path / "b3-authority", bundle_directory=tmp_path / "b3-bundles",
        owner_id="b3-reference-owner")
    completed = await producer.execute()
    attempt = completed.verified.attempts[-1]
    cell = Dev30B4Cell("off", Dev30Case("fire_smoke", attempt.planned_scenario), config)
    arguments = dict(
        b3_directory=completed.directory, expected_b3_plan=plan,
        source=lambda _: attempt.planned_scenario, b3_run_id=attempt.record.run_id,
        run_id="b4-original-run", incident_id="b4-original-incident",
        trace_id="b4-original-parent", ingestion_trace_id="b4-original-ingestion",
        workflow_id="b4-original-workflow",
    )
    calls = len(adapter.received)
    ids = await bind_dev30_b4_attempt_ids(cell, **arguments)
    assert ids.reference_b3_incident_id == attempt.record.incident_id
    assert ids.incident_id != ids.reference_b3_incident_id
    assert len(adapter.received) == calls

    with pytest.raises(ValueError, match="latest original retained"):
        await bind_dev30_b4_attempt_ids(cell, **{**arguments, "b3_run_id": "other-run"})
    with pytest.raises(ValueError, match="must not reuse"):
        await bind_dev30_b4_attempt_ids(cell, **{**arguments, "incident_id": attempt.record.incident_id})
    changed = FrozenBenchmarkPlan(policy_version=plan.policy_version, configs=(
        config.reference_b3.model_copy(update={"config_id": "another-config"}),
    ))
    with pytest.raises(ValueError, match="independently selected B3 plan"):
        await bind_dev30_b4_attempt_ids(cell, **{**arguments, "expected_b3_plan": changed})
    assert len(adapter.received) == calls
