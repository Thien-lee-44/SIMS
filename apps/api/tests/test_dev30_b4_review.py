"""The B4 review packet records facts but never supplies approval."""

from hashlib import sha256
from types import SimpleNamespace as NS
from typing import cast

import pytest
from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments import observed_native_plan
from incident_platform.experiments.dev30_b4_review import build_b4_review_packet
from incident_platform.experiments.observed_campaign_checkpoint import ObservedCheckpoint
from incident_platform.experiments.observed_native_records import exact


def test_unsigned_packet_binds_both_original_arms_and_refuses_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    case = observed_native_plan.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(observed_native_plan, "load_dev30_catalog", lambda _root: (case,))
    plans = observed_native_plan.build_observed_plans(ROOT, observed_template())
    checkpoints = []
    for plan in plans:
        originals = []
        for index, config in enumerate(plan.configs):
            if config.configuration == "B4":
                continue
            record = NS(
                run_id=f"{config.dt_condition}-{index}", config_id=config.config_id,
                configuration=config.configuration, scenario_instance_id=config.scenario.scenario_instance_id,
                scenario_version=config.scenario.scenario_version, repetition_index=config.repetition_index,
                execution_status="failed", terminal_outcome=None, state_commit_status="not_applicable",
                failure_class="invalid_output", failure_details={"code": "MODEL_PLANNING_OUTPUT_INVALID"},
            )
            payload = vars(record).copy()
            record.model_dump = lambda mode, payload=payload: payload
            originals.append(NS(record=record))
        checkpoints.append(NS(manifest_sha256="a" * 64, verified=NS(
            manifest=NS(plan=plan, in_flight=None), attempts=tuple(originals),
        )))
    pair = cast(tuple[ObservedCheckpoint, ...], tuple(checkpoints))
    packet = build_b4_review_packet(pair)
    assert packet["approval"] == "not_reviewed" and "reviewer_id" not in repr(packet)
    assert "observed_b4_stage_admission" not in repr(packet)
    for checkpoint in checkpoints:
        plan = checkpoint.verified.manifest.plan
        arm = packet["arms"][plan.configs[0].dt_condition]
        assert arm["plan_sha256"] == sha256(exact(plan)).hexdigest()
        assert len(arm["b4_config_hashes"]) == 1
        for source, observed in zip(checkpoint.verified.attempts, arm["prerequisite_attempts"], strict=True):
            assert observed["record_sha256"] == sha256(exact(source.record)).hexdigest()
        assert all(row["status"] == "failed" for row in arm["observations"])
    checkpoints[0].verified.attempts[0].record.state_commit_status = "unresolved"
    with pytest.raises(ValueError, match="unresolved"):
        build_b4_review_packet(pair)
