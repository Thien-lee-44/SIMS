"""No-service CLI planning/read-only/redaction regressions; no live profile."""

import json

import pytest
from observed_native_fixtures import ROOT, observed_plan_pair

from incident_platform.experiments.observed_campaign_cli import main
from incident_platform.experiments.observed_native_plan import write_observed_plans


@pytest.mark.parametrize("kind", ("template", "runtime", "b4-admission"))
def test_schema_outputs_exact_typed_inputs_without_installation(kind, monkeypatch, capsys):
    async def forbidden(**_kwargs):
        pytest.fail("schema command must not install provider or database owners")

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_cli.install_observed_campaign", forbidden)
    assert main(["schema", "--kind", kind]) == 0
    assert json.loads(capsys.readouterr().out)["type"] == "object"


def test_unstarted_inspect_validates_full_pair_without_opening_runtime_or_creating_private_files(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "plans"
    write_observed_plans(directory, root=ROOT, plans=observed_plan_pair())

    async def forbidden(**_kwargs):
        pytest.fail("unstarted inspection must not install database/provider owners")

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_cli.install_observed_campaign", forbidden)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    assert main(["inspect", "--plans", str(directory), "--condition", "on", "--repository-root", str(ROOT),
        "--runtime-config", str(tmp_path / "not-read.json"), "--authority-directory", str(authority),
        "--bundle-directory", str(bundles)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "not-started" and result["allocation"]["planned_cells"] == 120
    assert not authority.exists() and not bundles.exists()


def test_runtime_error_never_prints_exception_text_or_credentials(tmp_path, monkeypatch, capsys):
    async def rejected(_arguments):
        raise ValueError("private-password https://secret@example.invalid database-private")

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_cli._operate", rejected)
    assert main(["execute", "--plans", str(tmp_path), "--condition", "on", "--repository-root", str(ROOT),
        "--runtime-config", str(tmp_path / "private.json"), "--authority-directory", str(tmp_path / "authority"),
        "--bundle-directory", str(tmp_path / "bundles")]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == {"status": "blocked", "code": "OBSERVED_CAMPAIGN_OPERATION_FAILED", "error_type": "ValueError"}
    assert "private-password" not in captured.out and "example.invalid" not in captured.out
