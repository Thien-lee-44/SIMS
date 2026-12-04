"""The adaptive comparison command saves a case list and opens it again without model access."""

import json

import pytest
from test_openai_run_profiles import ROOT

from incident_platform.experiments.commands import campaign as campaign_cli
from incident_platform.experiments.commands import campaign_reports, campaign_run


def test_adaptive_comparison_keeps_the_same_cases_when_reopened(
    tmp_path, monkeypatch, capsys,
):
    def unexpected_credentials(*args, **kwargs):
        pytest.fail("preparing/inspecting an unstarted comparison cannot read credentials")

    monkeypatch.setattr(campaign_run, "credential_check", unexpected_credentials)
    monkeypatch.setattr(campaign_reports, "credential_check", unexpected_credentials)
    common = ["--repo", str(ROOT), "--work", str(tmp_path / "comparison")]
    assert campaign_cli.main(["prepare", *common, "--b4-case-check", "--openai-model", "gpt-6-luna"]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["planned_cells"] == 24
    assert [(item["planned_b1_b3_cells"], item["planned_b4_cells"])
            for item in prepared["allocations"]] == [(9, 3), (9, 3)]
    assert campaign_cli.main(["status", *common]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert [item["condition"] for item in resumed] == ["on", "off"]
    assert [(item["campaign_scope"], item["planned_b1_b3_cells"], item["planned_b4_cells"])
            for item in resumed] == [("b4_case_check", 9, 3)] * 2
    with pytest.raises(SystemExit) as error:
        campaign_cli.parser().parse_args(["run", "--skip-checkpoints"])
    assert error.value.code == 2
