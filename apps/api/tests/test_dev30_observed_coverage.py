"""Descriptive report tests; synthetic plans below do not grant runtime admission."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

from incident_platform.evaluation.dev30_gold import (
    RETAINED_GOLD3_REVIEWS,
    RetainedGold3ReviewSource,
    load_dev30_gold,
)
from incident_platform.evaluation.dev30_observed_coverage import observed_campaign_report
from incident_platform.experiments.dev30_campaign import CONDITIONS, campaign_matrix
from incident_platform.experiments.observed_native_records import ObservedNativePlan
from incident_platform.experiments.observed_transport import (
    OPENAI_DEFAULTS_POLICY,
    ObservedGeminiTransport,
    ObservedResponsesTransport,
    ObservedTransportDeclaration,
)
from incident_platform.inference.gemini_generate_content import GeminiControls
from incident_platform.inference.openai_responses import ResponsesHTTPLimits

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def selection():
    return load_dev30_gold(ROOT, review_source=RetainedGold3ReviewSource(ROOT),
                          review_ids=tuple(row[0] for row in RETAINED_GOLD3_REVIEWS),
                          content_author_ids=frozenset({"automated-dev8-gold-author"}))


def report_fixture(transport: ObservedTransportDeclaration | None = None):
    matrix = campaign_matrix(ROOT, model_key="fixture-model", repetitions=(1,))
    plans = {}
    for condition in CONDITIONS:
        configs = tuple(SimpleNamespace(
            config_id=f"{condition}-{index}", configuration=cell.configuration, dt_condition=condition,
            suite_id="fixture-full-dev30",
            repetition_index=cell.repetition_index, common_factors=SimpleNamespace(transport=transport),
            scenario=SimpleNamespace(scenario_instance_id=cell.case.case_id,
                                     scenario_version=cell.case.scenario_version),
        ) for index, cell in enumerate(matrix.cells) if cell.condition == condition)
        # Pure projection fixture only: actual CLI uses exact independently loaded
        # plan8 and validates the full factors before any report construction.
        plans[condition] = cast(ObservedNativePlan, SimpleNamespace(configs=configs))
    return matrix, plans


def test_missing_native_archives_export_only_selected30_not_excluded18(selection):
    matrix, plans = report_fixture()
    result = observed_campaign_report(matrix, plans=plans, inspected={}, gold=selection)
    assert result["planned_original_cells"] == 240
    assert result["selected_case_count"] == 30
    assert result["gold_full_reviewed_case_count"] == 48
    assert len(result["cells"]) == 240
    assert {row["status"] for row in result["cells"]} == {"missing_or_unexecuted"}
    coverage = result["score_coverage"]
    assert coverage["planned_pairs"] == 300
    assert coverage["accepted_available_pairs"] == 0
    assert result["confidence_interval"] is None
    assert "settings_evidence" not in result
    assert "exploratory_paired_telemetry" not in result


def test_unexecuted_gemini_report_labels_unattested_settings_and_preserves_nulls(selection):
    transport = ObservedGeminiTransport(
        kind="gemini_generate_content",
        settings_evidence_policy="gemini-matched-request-r1",
        limits=GeminiControls(thinking_level=None, max_request_bytes=1024, max_response_bytes=1024),
    )
    matrix, plans = report_fixture(transport)
    result = observed_campaign_report(matrix, plans=plans, inspected={}, gold=selection)
    assert result["settings_evidence"]["effective_settings_attested"] is False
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
    matrix, plans = report_fixture(transport)
    result = observed_campaign_report(matrix, plans=plans, inspected={}, gold=selection)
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
        assert [row["configuration"] for row in telemetry] == ["B1", "B2", "B3", "B4"]
        assert all(row["completed_pairs"] == 0 for row in telemetry)
        assert all(row["output_tokens"]["dt_on_mean"] is None for row in telemetry)


def test_report_rejects_incomplete_or_unknown_condition_inventory(selection):
    matrix, plans = report_fixture()
    with pytest.raises(ValueError, match="both independent"):
        observed_campaign_report(matrix, plans={"on": plans["on"]}, inspected={}, gold=selection)
    plans["off"] = cast(ObservedNativePlan, SimpleNamespace(configs=()))
    with pytest.raises(ValueError, match="full prospective"):
        observed_campaign_report(matrix, plans=plans, inspected={}, gold=selection)


async def test_missing_archives_do_not_install_runtime_or_read_credentials(monkeypatch, selection):
    import incident_platform.evaluation.dev30_campaign_cli as cli

    matrix, plans = report_fixture()
    monkeypatch.setattr(cli, "_observed_plans_for_matrix", lambda *_: plans)
    module = ModuleType("incident_platform.experiments.observed_runtime_installation")
    module.install_observed_campaign = lambda **_: pytest.fail("missing archives cannot install runtime")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    result = await cli.inspect_observed_campaign(
        ROOT, matrix, tuple(plans.values()), archives={}, runtime_config=None,
        authority_directory=None, bundle_directory=None, gold=selection)
    assert result["planned_original_cells"] == 240


async def test_explicit_checkpoint_inspection_uses_builtin_read_only_mode_and_always_closes(
    monkeypatch, tmp_path, selection,
):
    import incident_platform.evaluation.dev30_campaign_cli as cli

    matrix, plans = report_fixture()
    monkeypatch.setattr(cli, "_observed_plans_for_matrix", lambda *_: plans)
    installed, closed = [], []

    async def close():
        closed.append(True)

    async def verifier(*_):
        pytest.fail("mock rejected before inspecting any attempt")

    async def install(**kwargs):
        installed.append(kwargs)
        return SimpleNamespace(verify_owned_artifacts=verifier, close=close)

    async def reject(*_, **kwargs):
        assert kwargs["expected_plan"] is plans["on"]
        assert kwargs["verify_owned_artifacts"] is verifier
        raise ValueError("original checkpoint rejected")

    module = ModuleType("incident_platform.experiments.observed_runtime_installation")
    module.install_observed_campaign = install
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(cli, "inspect_observed_archive", reject)
    with pytest.raises(ValueError, match="original checkpoint rejected"):
        await cli.inspect_observed_campaign(
            ROOT, matrix, tuple(plans.values()), archives={"on": tmp_path},
            runtime_config=tmp_path / "public-runtime.json", authority_directory=tmp_path / "authority",
            bundle_directory=tmp_path / "bundle", gold=selection)
    assert len(installed) == 1 and installed[0]["inspection_only"] is True
    assert installed[0]["b4_admission"] is None
    assert closed == [True]


def test_requested_repetitions_must_match_independent_native_plan(monkeypatch):
    import incident_platform.evaluation.dev30_campaign_cli as cli

    _, plans = report_fixture()
    monkeypatch.setattr(cli, "validate_observed_plans", lambda *_: None)
    other = campaign_matrix(ROOT, model_key="fixture-model", repetitions=(2,))
    with pytest.raises(ValueError, match="repetitions"):
        cli._observed_plans_for_matrix(ROOT, other, tuple(plans.values()))


async def test_frozen_b4_pilot_report_uses_only_exact_paired_scope(selection):
    import incident_platform.evaluation.dev30_campaign_cli as cli
    from incident_platform.experiments.observed_native_plan import (
        DEV30_B4_PILOT_CASES, apply_dev30_b4_pilot_scope, build_observed_plans,
    )
    from observed_native_fixtures import observed_template

    matrix = campaign_matrix(ROOT, model_key="fixture-model", repetitions=(1,))
    plans = build_observed_plans(ROOT, apply_dev30_b4_pilot_scope(observed_template()))

    report = await cli.inspect_observed_campaign(
        ROOT, matrix, plans, archives={}, runtime_config=None, authority_directory=None,
        bundle_directory=None, gold=selection,
    )
    assert report["campaign_scope"] == "dev30-b4-pilot-r1"
    assert report["selected_case_count"] == report["planned_b4_paired_cases"] == 3
    assert report["planned_original_cells"] == len(report["cells"]) == 24
    assert {row["case_id"] for row in report["cells"]} == DEV30_B4_PILOT_CASES
    assert {row["status"] for row in report["cells"]} == {"missing_or_unexecuted"}
    wrong_matrix = campaign_matrix(ROOT, model_key="fixture-model", repetitions=(2,))
    with pytest.raises(ValueError, match="repetitions"):
        cli._observed_plans_for_matrix(ROOT, wrong_matrix, plans)
