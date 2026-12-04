"""Descriptive report tests; synthetic plans below do not grant runtime admission."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest
import test_review_and_scoring_with_sources as reviewed_answers

from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.evaluation.case_answers import (
    load_reviewed_expected_results,
)
from incident_platform.evaluation.saved_run_coverage import observed_campaign_report
from incident_platform.experiments.inputs.case_matrix import campaign_matrix
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_CONDITIONS
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_DEFAULTS_POLICY,
    ObservedGeminiTransport,
    ObservedResponsesTransport,
    ObservedTransportDeclaration,
)
from incident_platform.inference.gemini_generate_content import GeminiControls
from incident_platform.inference.openai_responses import ResponsesHTTPLimits

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def selection():
    return load_reviewed_expected_results(ROOT, review_source=reviewed_answers.Source(reviewed_answers.review(1), reviewed_answers.review(2)),
                          review_ids=("test-review-1", "test-review-2"),
                          content_author_ids=frozenset({"case-answer-author"}))


def make_report_inputs(transport: ObservedTransportDeclaration | None = None):
    matrix = campaign_matrix(ROOT, model_key="test-model", repetitions=(1,))
    plans = {}
    for condition in DIGITAL_TWIN_CONDITIONS:
        configs = tuple(SimpleNamespace(
            config_id=f"{condition}-{index}", configuration=cell.configuration, dt_condition=condition,
            suite_id="all-case-results",
            repetition_index=cell.repetition_index, common_factors=SimpleNamespace(transport=transport),
            scenario=SimpleNamespace(scenario_instance_id=cell.case.case_id,
                                     scenario_input_id=cell.case.scenario_input_id),
        ) for index, cell in enumerate(matrix.cells) if cell.condition == condition)
        # The CLI checks the original plan and settings before it builds the report.
        plans[condition] = cast(ObservedNativePlan, SimpleNamespace(configs=configs))
    return matrix, plans


def test_report_without_reviews_keeps_current_run_inventory():
    matrix, plans = make_report_inputs()
    result = observed_campaign_report(matrix, plans=plans, inspected={}, reviewed_answers=None)
    assert len(result["cells"]) == len(matrix.cells)
    assert result["reviewed_answer_count"] == 0
    assert result["score_coverage"] is None
    assert all(row["status"] == "missing_or_unexecuted" for row in result["cells"])


def test_report_counts_missing_runs_and_reviewed_answers(selection):
    matrix, plans = make_report_inputs()
    result = observed_campaign_report(matrix, plans=plans, inspected={}, reviewed_answers=selection)
    assert result["planned_original_cells"] == 240
    assert result["selected_case_count"] == 30
    assert result["reviewed_answer_count"] == selection.full_reviewed_case_count == 48
    assert result["answer_review_scope"] == selection.review_scope
    assert len(result["cells"]) == 240
    assert {row["status"] for row in result["cells"]} == {"missing_or_unexecuted"}
    coverage = result["score_coverage"]
    assert coverage["planned_pairs"] == 300
    assert coverage["accepted_available_pairs"] == 0
    assert result["confidence_interval"] is None
    assert "settings_evidence" not in result
    assert "exploratory_paired_telemetry" not in result


def test_unexecuted_gemini_report_labels_unattested_settings_and_keeps_nulls(selection):
    transport = ObservedGeminiTransport(
        kind="gemini_generate_content",
        settings_evidence_policy="check_requested_settings",
        limits=GeminiControls(thinking_level=None, max_request_bytes=1024, max_response_bytes=1024),
    )
    matrix, plans = make_report_inputs(transport)
    result = observed_campaign_report(matrix, plans=plans, inspected={}, reviewed_answers=selection)
    assert result["settings_evidence"]["effective_settings_attested"] is False
    assert result["settings_evidence"]["policies"] == ["check_requested_settings"]
    telemetry = result["exploratory_paired_telemetry"]
    assert len(telemetry) == 4
    assert all(row["completed_pairs"] == 0 and row["input_tokens"]["dt_off_mean"] is None for row in telemetry)


@pytest.mark.parametrize("policy", [None, OPENAI_DEFAULTS_POLICY])
def test_openai_report_labels_only_provider_defaults_exploratory_lane(selection, policy):
    transport = ObservedResponsesTransport(
        kind="openai_responses",
        endpoint_url="https://api.openai.com/v1/responses",
        limits=ResponsesHTTPLimits(max_request_bytes=1024, max_response_bytes=1024),
        **({"settings_evidence_policy": policy} if policy else {}),
    )
    matrix, plans = make_report_inputs(transport)
    result = observed_campaign_report(matrix, plans=plans, inspected={}, reviewed_answers=selection)
    assert result["planned_original_cells"] == 240
    if policy is None:
        assert "settings_evidence" not in result
        assert "exploratory_paired_telemetry" not in result
    else:
        evidence = result["settings_evidence"]
        assert evidence["transport"] == "openai_responses"
        assert evidence["policies"] == [policy]
        assert evidence["effective_settings_attested"] is False
        assert evidence["provider_default_fields"] == ["temperature", "top_p"]
        telemetry = result["exploratory_paired_telemetry"]
        assert [row["configuration"] for row in telemetry] == [B1, B2, B3, B4]
        assert all(row["completed_pairs"] == 0 for row in telemetry)
        assert all(row["output_tokens"]["dt_on_mean"] is None for row in telemetry)


def test_report_rejects_incomplete_or_unknown_condition_inventory(selection):
    matrix, plans = make_report_inputs()
    with pytest.raises(ValueError, match="both independent"):
        observed_campaign_report(matrix, plans={"on": plans["on"]}, inspected={}, reviewed_answers=selection)
    plans["off"] = cast(ObservedNativePlan, SimpleNamespace(configs=()))
    with pytest.raises(ValueError, match="The saved plans differ from the required case and run settings[.]"):
        observed_campaign_report(matrix, plans=plans, inspected={}, reviewed_answers=selection)


async def test_missing_archives_do_not_install_runtime_or_read_credentials(monkeypatch, selection):
    import incident_platform.evaluation.case_review_cli as cli

    matrix, plans = make_report_inputs()
    monkeypatch.setattr(cli, "_observed_plans_for_matrix", lambda *_: plans)
    module = ModuleType("incident_platform.experiments.runs.set_up_case")
    module.install_observed_campaign = lambda **_: pytest.fail("missing archives cannot install runtime")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    result = await cli.inspect_observed_campaign(
        ROOT, matrix, tuple(plans.values()), archives={}, runtime_config=None,
        authority_directory=None, bundle_directory=None, reviewed_answers=selection)
    assert result["planned_original_cells"] == 240


async def test_explicit_checkpoint_inspection_uses_builtin_read_only_mode_and_always_closes(
    monkeypatch, tmp_path, selection,
):
    import incident_platform.evaluation.case_review_cli as cli

    matrix, plans = make_report_inputs()
    monkeypatch.setattr(cli, "_observed_plans_for_matrix", lambda *_: plans)
    installed, closed = [], []

    async def close():
        closed.append(True)

    async def verifier(*_):
        pytest.fail("mock rejected before inspecting any attempt")

    async def install(**kwargs):
        installed.append(kwargs)
        return SimpleNamespace(check_run_artifacts=verifier, close=close)

    async def reject(*_, **kwargs):
        assert kwargs["expected_plan"] is plans["on"]
        assert kwargs["check_run_artifacts"] is verifier
        raise ValueError("original checkpoint rejected")

    module = ModuleType("incident_platform.experiments.runs.set_up_case")
    module.install_observed_campaign = install
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(cli, "load_saved_run", reject)
    with pytest.raises(ValueError, match="original checkpoint rejected"):
        await cli.inspect_observed_campaign(
            ROOT, matrix, tuple(plans.values()), archives={"on": tmp_path},
            runtime_config=tmp_path / "public-runtime.json", authority_directory=tmp_path / "authority",
            bundle_directory=tmp_path / "bundle", reviewed_answers=selection)
    assert len(installed) == 1 and installed[0]["inspection_only"] is True
    assert installed[0]["plan"] is plans["on"]
    assert closed == [True]


def test_requested_repetitions_must_match_independent_native_plan(monkeypatch):
    import incident_platform.evaluation.case_review_cli as cli

    _, plans = make_report_inputs()
    monkeypatch.setattr(cli, "validate_observed_plans", lambda *_: None)
    other = campaign_matrix(ROOT, model_key="test-model", repetitions=(2,))
    with pytest.raises(ValueError, match="repetitions"):
        cli._observed_plans_for_matrix(ROOT, other, tuple(plans.values()))


async def test_adaptive_comparison_report_uses_only_the_selected_pairs(selection):
    from workflow_plan_setup import observed_template

    import incident_platform.evaluation.case_review_cli as cli
    from incident_platform.experiments.inputs.build_plan import (
        build_observed_plans,
        select_b4_check_cases,
    )

    matrix = campaign_matrix(ROOT, model_key="test-model", repetitions=(1,))
    plans = build_observed_plans(ROOT, select_b4_check_cases(observed_template()))

    report = await cli.inspect_observed_campaign(
        ROOT, matrix, plans, archives={}, runtime_config=None, authority_directory=None,
        bundle_directory=None, reviewed_answers=selection,
    )
    assert report["campaign_scope"] == "b4_case_check"
    assert report["selected_case_count"] == report["planned_b4_paired_cases"] == 3
    assert report["planned_original_cells"] == len(report["cells"]) == 24
    assert {row["case_id"] for row in report["cells"]} == {
        "smoke-in-corridor-complete-evidence",
        "backup-power-fault-missing-evidence",
        "power-and-cooling-faults-conflicting-evidence",
    }
    assert {row["status"] for row in report["cells"]} == {"missing_or_unexecuted"}
    wrong_matrix = campaign_matrix(ROOT, model_key="test-model", repetitions=(2,))
    with pytest.raises(ValueError, match="repetitions"):
        cli._observed_plans_for_matrix(ROOT, wrong_matrix, plans)
