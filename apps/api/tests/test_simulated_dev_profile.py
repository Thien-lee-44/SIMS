"""The selected application profile is executable without test fixtures or paid inference."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.simulated_dev import (
    PROFILE_ID,
    PROFILE_VERSION,
    SimulatedUncertaintyAssessor,
    selected_acceptance_policy,
    selected_binding,
    selected_plan,
)
from incident_platform.output.policy import acceptance_policy_version
from incident_platform.scenario.catalog import load_seed_catalog

REPO = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parents[1] / "src"


def command(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "incident_platform.experiments.simulated_dev", *args],
        env={**os.environ, "PYTHONPATH": str(SRC)}, text=True, capture_output=True, check=False,
    )


def selection(root: Path = REPO / "scenarios", **changes: object) -> argparse.Namespace:
    values = {
        "scenarios": root, "scenario_id": "fire-smoke-room-01", "scenario_version": "r2",
        "variant": "clean", "batch_id": "simulated-dev-1", "repetitions": 1,
        "origin": "2026-10-24T00:00:00.000000Z",
    }
    values.update(changes)
    return argparse.Namespace(**values)


def test_selected_profile_freezes_effective_policy_and_fake_settings() -> None:
    args = selection()
    plan = selected_plan(args, load_seed_catalog(args.scenarios))
    common = plan.pilot_plan.common_factors
    policy = selected_acceptance_policy()
    assert common.model.provider == "fake" and common.model.model_id == PROFILE_ID
    assert common.model.revision == PROFILE_VERSION
    assert common.validator.version == acceptance_policy_version(policy)
    assert common.inference.settings.temperature == 0.0
    assert common.inference.retry.max_attempts == 1
    assert common.output.version == "2.0.0"
    assert common.evaluation.status == "unresolved"
    assert policy.assessor.settings["claim_policy"] == "always_uncertain"
    assert policy.assessor.settings["spend_limit_usd"] == "0"
    assert policy.assessor.settings["network_access"] is False
    assert selected_binding(SimulatedUncertaintyAssessor()).bundle == policy


def test_cli_runs_resumes_and_inspects_real_dev_sources(tmp_path: Path) -> None:
    sources = tmp_path / "scenarios"
    shutil.copytree(REPO / "scenarios", sources)
    args = ["run", "--scenarios", str(sources),
            "--bundles", str(tmp_path / "bundles"), "--checkpoint-store", str(tmp_path / "authority")]
    first = command(*args)
    assert first.returncode == 0, first.stderr + first.stdout
    output = json.loads(first.stdout)
    assert output["mode"] == "simulated_dev_only"
    assert output["quality_metrics"] == "not_computed" and not output["resume_authority"]
    assert output["network_inference"] is False and output["spend_limit_usd"] == "0"
    assert output["provider_dispatches_this_invocation"] == 2
    assert output["assessment_checks_this_invocation"] > 2
    assert len(output["attempts"]) == 2
    directory = Path(output["manifest"]).parent
    for attempt in output["attempts"]:
        assert attempt["execution_status"] == "completed"
        assert attempt["terminal_outcome"] == "human_handoff"
        assert attempt["usage"]["agent_calls"]["value"] == 1
        assert attempt["usage"]["provider_cost"]["amount"] is None
        own = directory / "runs" / attempt["run_id"]
        observed = json.loads((own / "acceptance.json").read_bytes())
        assert observed["result"]["output"] is None
        assert observed["result"]["verification"]["judgments"]
        assert all(j["status"] == "uncertain" for j in observed["result"]["verification"]["judgments"])
        assert (own / "state").exists() == (attempt["configuration"] == "B2")
    second = command(*args)
    assert second.returncode == 0, second.stderr + second.stdout
    resumed = json.loads(second.stdout)
    assert resumed["manifest"] == output["manifest"]
    assert resumed["provider_dispatches_this_invocation"] == 0
    assert resumed["assessment_checks_this_invocation"] == 4
    checked = command("inspect", str(directory), "--scenarios", str(REPO / "scenarios"))
    assert checked.returncode == 0, checked.stderr + checked.stdout
    inspection = json.loads(checked.stdout)
    assert inspection["provider_dispatches_this_invocation"] == 0
    assert inspection["assessment_checks_this_invocation"] == 2
    assert inspection["attempts"] == output["attempts"]
    wrong = command("inspect", str(directory), "--scenarios", str(REPO / "scenarios"),
                    "--batch-id", "different-batch")
    assert wrong.returncode == 2
    assert json.loads(wrong.stdout)["execution"] == "blocked"
    # A newly selected source with the same public identity cannot resume or inspect
    # the older retained evidence as if it were the current source.
    source = sources / "fire" / "fire-smoke-room-01" / "r2.json"
    changed = json.loads(source.read_bytes())
    changed["events"][0]["evidence_input"]["payload"]["state"] = "changed-dev-source"
    source.write_text(json.dumps(changed), encoding="utf-8")
    original_files = {p.relative_to(tmp_path): p.read_bytes()
                      for directory_name in ("bundles", "authority")
                      for p in (tmp_path / directory_name).rglob("*") if p.is_file()}
    for invocation in (args, ["inspect", str(directory), "--scenarios", str(sources)]):
        rejected = command(*invocation)
        assert rejected.returncode == 2, rejected.stderr + rejected.stdout
        assert json.loads(rejected.stdout)["execution"] == "blocked"
    assert original_files == {p.relative_to(tmp_path): p.read_bytes()
                              for directory_name in ("bundles", "authority")
                              for p in (tmp_path / directory_name).rglob("*") if p.is_file()}


def test_eval_selection_rejected_before_storage_or_dispatch(tmp_path: Path) -> None:
    catalog = load_seed_catalog(REPO / "scenarios")
    seed = catalog.find("fire-smoke-room-01", "r2")
    assert seed is not None
    doc = seed.base.model_dump(mode="json", exclude_unset=True)
    doc["split"] = "evaluation"
    source = tmp_path / "scenarios" / seed.path
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(doc))
    result = command("run", "--scenarios", str(tmp_path / "scenarios"),
                     "--bundles", str(tmp_path / "bundles"),
                     "--checkpoint-store", str(tmp_path / "authority"))
    assert result.returncode == 2
    assert json.loads(result.stdout)["execution"] == "blocked"
    assert not (tmp_path / "bundles").exists() and not (tmp_path / "authority").exists()


def test_missing_selection_rejected_and_variant_bound_is_derived() -> None:
    catalog = load_seed_catalog(REPO / "scenarios")
    with pytest.raises(ExportIntegrityError, match="DEV"):
        selected_plan(selection(scenario_version="unknown"), catalog)
    plan = selected_plan(selection(variant="duplicate"), catalog)
    assert plan.trace_limits.max_events == 2 * plan.trace_limits.max_actions
    assert plan.trace_limits.max_actions > 3
