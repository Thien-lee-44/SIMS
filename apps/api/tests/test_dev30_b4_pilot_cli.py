"""Durable B4 pilot CLI freeze/resume; no provider access."""

import json

import pytest
from test_dev30_openai_cli import ROOT

from incident_platform.experiments import dev30_cli


def test_b4_pilot_cli_freezes_scoped_prerequisites_and_keeps_selection_on_resume(
    tmp_path, monkeypatch, capsys,
):
    def unexpected_credentials(*args, **kwargs):
        pytest.fail("preparing/inspecting an unstarted pilot cannot read credentials")

    monkeypatch.setattr(dev30_cli, "credential_check", unexpected_credentials)
    common = ["--repo", str(ROOT), "--work", str(tmp_path / "pilot")]
    assert dev30_cli.main(["prepare", *common, "--b4-pilot", "--openai-model", "gpt-6-luna"]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["planned_cells"] == 24
    assert [(item["planned_b1_b3_cells"], item["planned_b4_cells"])
            for item in prepared["allocations"]] == [(9, 3), (9, 3)]
    assert dev30_cli.main(["status", *common]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert [item["condition"] for item in resumed] == ["on", "off"]
    assert [(item["campaign_scope"], item["planned_b1_b3_cells"], item["planned_b4_cells"])
            for item in resumed] == [("dev30-b4-pilot-r1", 9, 3)] * 2
    assert dev30_cli.main(["run", *common, "--final-only", "--b4-pilot"]) != 0
    assert json.loads(capsys.readouterr().out)["code"] == "B4_PILOT_REQUIRES_DURABLE"
