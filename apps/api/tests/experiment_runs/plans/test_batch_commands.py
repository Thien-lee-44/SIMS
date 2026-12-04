"""Check CLI plans, saved results and hidden secret values."""

import json
from pathlib import Path

import pytest
from workflow_plan_setup import ROOT, observed_plan_pair

from incident_platform.experiments.commands.batch import main
from incident_platform.experiments.inputs.build_plan import write_observed_plans


@pytest.mark.parametrize("kind", ("template", "runtime", "b4-approval"))
def test_schema_outputs_exact_typed_inputs_without_installation(kind, monkeypatch, capsys):
    async def forbidden(**_kwargs):
        pytest.fail("schema command must not install model or database connections")

    monkeypatch.setattr("incident_platform.experiments.commands.batch.install_observed_campaign", forbidden)
    assert main(["schema", "--kind", kind]) == 0
    assert json.loads(capsys.readouterr().out)["type"] == "object"


def test_inspecting_an_unstarted_run_checks_the_pair_without_starting_it(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "plans"
    write_observed_plans(directory, root=ROOT, plans=observed_plan_pair())

    async def forbidden(**_kwargs):
        pytest.fail("unstarted inspection must not install database or model connections")

    monkeypatch.setattr("incident_platform.experiments.commands.batch.install_observed_campaign", forbidden)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    assert main(["inspect", "--plans", str(directory), "--condition", "on", "--repository-root", str(ROOT),
        "--runtime-config", str(tmp_path / "not-read.json"), "--authority-directory", str(authority),
        "--bundle-directory", str(bundles)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "not-started" and result["allocation"]["planned_cells"] == 120
    assert not authority.exists() and not bundles.exists()


def test_inspection_error_never_prints_exception_text_or_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def rejected(_arguments):
        raise ValueError("private-password https://secret@example.invalid database-private")

    monkeypatch.setattr("incident_platform.experiments.commands.batch._operate", rejected)
    assert main(["inspect", "--plans", str(tmp_path), "--condition", "on", "--repository-root", str(ROOT),
        "--runtime-config", str(tmp_path / "private.json"), "--authority-directory", str(tmp_path / "authority"),
        "--bundle-directory", str(tmp_path / "bundles")]) == 1
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out) == {"status": "blocked", "code": "OBSERVED_CAMPAIGN_OPERATION_FAILED", "error_type": "ValueError"}
    assert "private-password" not in output.out and "example.invalid" not in output.out
