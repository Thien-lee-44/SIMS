"""Operator plumbing tests; full 240-cell factor parity lives in test_operator_profile_validation."""

import dataclasses
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Never
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr
from workflow_plan_setup import ROOT, observed_template

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.errors import ContractViolation
from incident_platform.experiments.commands import (
    batch,
    campaign_reports,
    campaign_run,
    campaign_setup,
)
from incident_platform.experiments.commands import campaign as cli
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.build_plan import ObservedCampaignTemplate
from incident_platform.experiments.inputs.comparison_profile import make_generate_content_template
from incident_platform.experiments.inputs.input_hashes import ExperimentIdentityError
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.runs import model_adapters
from incident_platform.experiments.storage import campaign_results
from incident_platform.inference import transformers_tool_adapter
from incident_platform.tools.executor import ToolRegistry


@pytest.fixture(scope="module")
def inputs():
    # A single original case isolates orchestration; this does not certify a full matrix.
    template = observed_template()
    cases = planner.load_comparison_cases(ROOT)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner, "load_comparison_cases", lambda root: cases[:1])
        patch.setattr(planner, "validate_observed_plans", lambda root, plans: None)
        plans = planner.build_observed_plans(ROOT, template)
    return template, plans


@pytest.fixture
def prepared(tmp_path, monkeypatch, inputs):
    template, plans = inputs
    monkeypatch.setattr(campaign_setup, "build_observed_plans", lambda root, value, **kwargs: plans)
    profile = tmp_path / "profile.json"
    profile.write_bytes(write_model_json(template))
    arguments = cli.parser().parse_args(
        [
            "prepare",
            "--repo",
            str(ROOT),
            "--work",
            str(tmp_path / "work"),
            "--profile",
            str(profile),
            "--key-env",
            "TEST_PROVIDER_KEY",
        ]
    )
    return campaign_setup.prepare(arguments), arguments


def test_prepare_keeps_original_bytes_and_exact_allocations(prepared, monkeypatch):
    setup, arguments = prepared
    monkeypatch.setenv("TEST_PROVIDER_KEY", "secret-sentinel-never-publish")
    before = {
        str(path.relative_to(setup.directory)): path.read_bytes()
        for path in setup.directory.rglob("*")
        if path.is_file()
    }
    assert before["template.json"] == write_model_json(setup.template)
    for plan, allocation in zip(setup.plans, setup.runtime.allocations, strict=True):
        assert before[f"plans/dt-{plan.configs[0].dt_condition}/plan.json"] == write_model_json(plan)
        assert allocation.plan_sha256 == batch._allocation(plan)["plan_sha256"]
    assert setup.runtime.max_total_attempts == sum(
        item.max_attempts for item in setup.runtime.allocations
    )
    assert all(b"secret-sentinel" not in raw for raw in before.values())
    run_args = cli.parser().parse_args(["run", "--repo", str(ROOT), "--work", str(arguments.work)])
    assert campaign_setup.prepare(run_args) == setup
    assert before == {
        str(path.relative_to(setup.directory)): path.read_bytes()
        for path in setup.directory.rglob("*")
        if path.is_file()
    }


def test_run_rejects_an_extra_setup_file(prepared):
    setup, arguments = prepared
    (setup.directory / "extra_settings.json").touch()

    with pytest.raises(campaign_setup.CampaignSetupError, match="WORK_ALREADY_USED"):
        campaign_setup.prepare(arguments)


def test_run_rejects_a_directory_with_saved_results(tmp_path, capsys):
    result = tmp_path / "results.json"
    result.write_text("{}")

    assert cli.main(["run", "--repo", str(ROOT), "--work", str(tmp_path)]) == 2
    failure = json.loads(capsys.readouterr().out)
    assert failure["code"] == "WORK_ALREADY_USED"
    assert failure["fix"] == "Open the saved results or choose a new work directory."
    assert set(tmp_path.iterdir()) == {result}


def test_changed_profile_and_environment_do_not_rewrite_setup(prepared):
    setup, arguments = prepared
    arguments.key_env = "DIFFERENT_KEY"
    with pytest.raises(campaign_setup.CampaignSetupError, match="ENVIRONMENT_SELECTION_CHANGED"):
        campaign_setup.prepare(arguments)
    arguments.key_env = None
    changed = setup.template.model_copy(update={"suite_id": "different-suite"})
    arguments.profile.write_bytes(write_model_json(changed))
    with pytest.raises(campaign_setup.CampaignSetupError, match="PROFILE_CHANGED"):
        campaign_setup.prepare(arguments)
    assert (setup.directory / "template.json").read_bytes() == write_model_json(setup.template)


def test_unprepared_status_is_read_only(tmp_path, capsys, monkeypatch):
    work = tmp_path / "absent"
    monkeypatch.setattr(cli, "prepare", lambda args: pytest.fail("status must not prepare"))
    assert cli.main(["status", "--work", str(work)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "not-prepared",
        "runtime_verified": False,
    }
    assert not work.exists()
    assert cli.main(["export", "--work", str(work)]) == 2
    assert not work.exists()


def test_schema_command_lists_required_model_and_first_run_details(tmp_path, capsys):
    assert cli.main(["schema"]) == 0
    assert "model" in json.loads(capsys.readouterr().out)["required"]
    assert cli.main(["prepare"]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "WORK_REQUIRED"
    assert cli.main(["prepare", "--repo", str(ROOT), "--work", str(tmp_path / "work")]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "PROFILE_REQUIRED"


def test_missing_profile_identifies_stage_without_printing_path(tmp_path, capsys):
    code = cli.main(
        [
            "run",
            "--repo",
            str(ROOT),
            "--work",
            str(tmp_path / "work"),
            "--profile",
            str(tmp_path / "private-profile.json"),
        ]
    )
    assert code == 2
    output = capsys.readouterr().out
    failure = json.loads(output)
    assert failure["stage"] == "profile_selection"
    assert failure["error_type"] == "FileNotFoundError"
    assert "private-profile.json" not in output


def test_error_details_do_not_repeat_exceptions_or_input_secrets(tmp_path, capsys, monkeypatch):
    def reject(args):
        raise ValueError("postgresql://user:secret-sentinel@host/db")

    monkeypatch.setattr(cli, "prepare", reject)
    assert cli.main(["run", "--work", str(tmp_path)]) == 2
    text = capsys.readouterr().out
    assert "secret-sentinel" not in text
    assert "RUN_INPUT_OR_SERVICE_REJECTED" in text
    assert json.loads(text)["stage"] == "setup"
    assert json.loads(text)["error_type"] == "ValueError"

    mismatch = ExperimentIdentityError((
        ContractViolation("IDENTITY_MISMATCH", ("comparison_inputs_hash",), "secret-sentinel"),
    ))
    result = cli._runtime_rejection(mismatch)
    assert result["fix"] == "The settings used to compare runs do not match the saved settings."
    assert "secret-sentinel" not in json.dumps(result)


@pytest.mark.asyncio
async def test_not_started_status_never_installs_or_reads_credentials(prepared, monkeypatch):
    setup, arguments = prepared
    arguments.command = "status"
    monkeypatch.setattr(
        campaign_reports, "credential_check", lambda *args, **kwargs: pytest.fail("credential read")
    )
    monkeypatch.setattr(
        campaign_reports, "install_observed_campaign", AsyncMock(side_effect=AssertionError("install"))
    )
    rows = await campaign_reports.inspect_saved_campaign(setup, arguments)
    assert [row["condition"] for row in rows] == ["on", "off"]
    assert [row["missing_cells"] for row in rows] == [len(plan.configs) for plan in setup.plans]
    assert all(row["saved_attempts"] == 0 for row in rows)
    assert all(row["status"] == "not-started" and row["runtime_verified"] is False for row in rows)


@pytest.mark.parametrize("selection", ["baseline", "case", "cell"])
async def test_b4_in_the_full_plan_requires_approval_before_opening_services(
    prepared: tuple[campaign_setup.CampaignSetup, Namespace],
    monkeypatch: pytest.MonkeyPatch,
    selection: str,
) -> None:
    setup, arguments = prepared
    arguments.command = "run"
    case = setup.plans[0].configs[0].scenario.scenario_instance_id
    if selection == "cell":
        arguments.cell = [f"{B4}:on:{case}:1"]
    else:
        arguments.baseline = [B4]
        if selection == "case":
            arguments.case_id = [case]
    install = AsyncMock()
    monkeypatch.setattr(campaign_run, "install_observed_campaign", install)

    with pytest.raises(campaign_setup.CampaignSetupError, match="B4_APPROVAL_REQUIRED"):
        await campaign_run.run_campaign(setup, arguments)
    install.assert_not_awaited()
    assert not (setup.work / "results").exists()


@pytest.mark.parametrize("changed", [None, "plan", "configuration", "review"])
async def test_run_uses_the_full_plan_after_b4_approval(
    prepared: tuple[campaign_setup.CampaignSetup, Namespace], monkeypatch: pytest.MonkeyPatch, changed: str | None
) -> None:

    from incident_platform.experiments.runs.set_up_case import B4RunApproval
    from incident_platform.experiments.storage.campaign_results import read_campaign_attempts

    setup, arguments = prepared
    arguments.command = "run"
    review = setup.work.parent / "review.txt"
    review.write_bytes(b"Example approval for test settings")
    for plan in setup.plans:
        condition = plan.configs[0].dt_condition
        approval = setup.work.parent / f"{condition}.json"
        data = B4RunApproval(
            schema_id="b4_run_approval",
            reviewer_id="test-reviewer",
            plan_sha256=hash_bytes(write_model_json(plan)),
            review_path=review.name,
            review_sha256=hash_bytes(review.read_bytes()),
            b4_config_hashes={cfg.config_id: cfg.config_hash.value
                              for cfg in plan.configs if cfg.configuration == B4},
        )
        if changed == "plan":
            data = data.model_copy(update={"plan_sha256": "0" * 64})
        if changed == "configuration":
            data = data.model_copy(update={"b4_config_hashes": {
                next(iter(data.b4_config_hashes)): "0" * 64,
            }})
        approval.write_text(data.model_dump_json())
        setattr(arguments, f"b4_{condition}", approval)
    if changed == "review":
        review.write_bytes(b"Different review bytes")

    install = AsyncMock(return_value=SimpleNamespace(close=AsyncMock()))
    run = AsyncMock(return_value=())
    monkeypatch.setattr(campaign_run, "transport_check", lambda _setup: None)
    monkeypatch.setattr(campaign_run, "credential_check", Mock())
    monkeypatch.setattr(campaign_run, "install_observed_campaign", install)
    monkeypatch.setattr(campaign_run, "run_selected_cases", run)

    if changed is not None:
        message = {
            "plan": "B4 approval does not match the saved plan",
            "configuration": "B4 approval must select the exact routing configurations",
            "review": "the B4 review differs from the approved file",
        }[changed]
        with pytest.raises(ValueError, match=message):
            await campaign_run.run_campaign(setup, arguments)
        install.assert_not_awaited()
        assert not (setup.work / "results").exists()
        return

    result = await campaign_run.run_campaign(setup, arguments)
    assert result["planned_cells"] == 8
    assert run.call_args.kwargs["baseline_ids"] == {B1, B2, B3, B4}
    assert all(
        [row["baseline"] for row in condition["baseline_summary"]] == [B1, B2, B3, B4]
        for condition in result["conditions"]
    )
    assert install.await_count == 2
    selected, _ = read_campaign_attempts(setup.work / "results", setup.plans)
    assert set(selected) == {cfg.config_id for plan in setup.plans for cfg in plan.configs}
    with pytest.raises(campaign_setup.CampaignSetupError, match="WORK_ALREADY_USED"):
        campaign_setup.prepare(arguments)


async def test_export_checks_the_saved_case_without_model_access(prepared, monkeypatch):
    from test_workflow_archives import failed_attempt

    setup, arguments = prepared
    config = next(cfg for cfg in setup.plans[0].configs if cfg.configuration == B1)
    case = next(item for item in planner.load_comparison_cases(ROOT)
                if item.case_id == config.scenario.scenario_instance_id)
    result = failed_attempt(config, case.scenario)
    campaign_results.start_campaign(setup.work / "results", (config,))
    campaign_results.save_case_attempt(setup.work / "results", result)
    assert campaign_reports.campaign_status(setup, arguments)[0]["saved_attempts"] == 1

    check = AsyncMock()
    install = AsyncMock(return_value=SimpleNamespace(check_recorded_attempt=check, close=AsyncMock()))
    credentials = Mock()
    monkeypatch.setattr(campaign_reports, "install_observed_campaign", install)
    monkeypatch.setattr(campaign_reports, "credential_check", credentials)
    original = campaign_reports.campaign_matrix
    monkeypatch.setattr(campaign_reports, "campaign_matrix", lambda *args, **kwargs: dataclasses.replace(
        original(*args, **kwargs), cases=(case,),
    ))
    report = await campaign_reports.export_campaign_results(setup, arguments)
    assert report["scheduled_config_ids"] == (config.config_id,)
    assert any(row["resolved_run_id"] == result.record.run_id for row in report["cells"])
    assert install.call_args.kwargs["inspection_only"] is True
    credentials.assert_called_once_with(setup, provider=False)
    check.assert_awaited_once_with(config, result)


def test_static_transport_failure_precedes_credentials(prepared, monkeypatch):
    setup, arguments = prepared
    arguments.command = "run"

    def unsupported(value):
        raise campaign_setup.CampaignSetupError("MODAL_SETTINGS_UNATTESTED", "No effective settings evidence")

    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(campaign_run, "transport_check", unsupported)
    monkeypatch.setattr(
        campaign_run, "credential_check", lambda *args, **kwargs: pytest.fail("credential read")
    )
    assert cli.main(["run", "--work", str(setup.work)]) == 2


def test_export_passes_saved_paths_and_run_settings_to_scoring(prepared, monkeypatch, capsys):
    from incident_platform.evaluation import case_review_cli as scorer

    setup, _arguments = prepared
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    rows = [
        {"condition": "on", "directory": "original-dt-on"},
        {"condition": "off", "directory": "original-dt-off"},
    ]
    monkeypatch.setattr(cli, "inspect_saved_campaign", AsyncMock(return_value=rows))
    export_arguments = []

    def export(argv: list[str]) -> None:
        export_arguments.extend(argv)
        # The actual scorer remains responsible for the report bytes.
        Path(argv[argv.index("--output") + 1]).write_text('{"unchanged-scorer":true}')

    monkeypatch.setattr(scorer, "main", export)
    assert cli.main(["export", "--work", str(setup.work)]) == 0
    assert export_arguments[0] == "export"
    for flag, value in (
        ("--native-plans", str(setup.directory / "plans")),
        ("--model-key", setup.template.suite_id),
        ("--observed-on-archive", "original-dt-on"),
        ("--observed-off-archive", "original-dt-off"),
        ("--repetition", "1"),
    ):
        assert export_arguments[export_arguments.index(flag) + 1] == value
    assert (setup.work / "scores.json").read_bytes() == b'{"unchanged-scorer":true}'
    capsys.readouterr()
    assert cli.main(["export", "--work", str(setup.work), "--condition", "on"]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "EXPORT_REQUIRES_BOTH_CONDITIONS"


def test_export_propagates_original_scorer_rejection(prepared, monkeypatch, capsys):
    from incident_platform.evaluation import case_review_cli as scorer

    setup, _arguments = prepared
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(cli, "inspect_saved_campaign", AsyncMock(return_value=[]))

    def reject(argv):
        raise SystemExit(1)

    monkeypatch.setattr(scorer, "main", reject)
    with pytest.raises(SystemExit) as caught:
        cli.main(["export", "--work", str(setup.work)])
    assert caught.value.code == 1
    assert "exported" not in capsys.readouterr().out


def chat_transport():
    from incident_platform.experiments.inputs.transport_settings import ObservedModalTransport
    from incident_platform.inference.modal_chat import ModalChatLimits

    return ObservedModalTransport(
        kind="modal_chat",
        endpoint_url="https://scripted.invalid/v1",
        allowed_endpoint_urls=("https://scripted.invalid/v1",),
        endpoint_kind="api_base",
        transport_security="https",
        output_token_field="max_tokens",
        allowed_resolved_model_ids=("sample-model",),
        enable_thinking=None,
        reasoning_effort=None,
        limits=ModalChatLimits(
            max_request_bytes=100000,
            max_response_bytes=100000,
            max_output_tokens=2048,
            max_timeout_ms=10000,
        ),
    )


def test_factory_builds_only_the_adapter_selected_by_the_saved_settings(inputs, monkeypatch):
    _, plans = inputs
    config = plans[0].configs[0]
    key, tools = SecretStr("test-key"), ToolRegistry(())
    progress = Mock()
    responses, generate_content, chat = Mock(), Mock(), Mock()
    monkeypatch.setattr(model_adapters, "OpenAIResponsesAdapter", responses)
    monkeypatch.setattr(model_adapters, "GeminiGenerateContentAdapter", generate_content)
    monkeypatch.setattr(model_adapters, "ModalChatAdapter", chat)

    selected = model_adapters.ModelAdapterInputs(config, key, tools, http_progress=progress)
    assert model_adapters.make_model_adapter(selected) is responses.return_value
    responses.call_args.kwargs["http_progress"](429)
    progress.assert_called_once_with("openai_responses", 429)
    progress.reset_mock()
    assert responses.call_args.kwargs["registry"] is tools
    generate_content.assert_not_called()
    chat.assert_not_called()

    template = make_generate_content_template(ROOT, "gemini-test", "gemini-test-release")
    content_config = config.model_copy(update={"common_factors": template.common_factors})
    guide_settings = template.common_factors.resources.settings
    selected = model_adapters.ModelAdapterInputs(content_config, key, tools, guide_generation=guide_settings)
    assert model_adapters.make_model_adapter(selected) is generate_content.return_value
    assert generate_content.call_args.kwargs["expected_resolved_model_id"] == "gemini-test-release"
    assert generate_content.call_args.kwargs["expected_settings"] is guide_settings
    assert generate_content.call_args.kwargs["http_progress"] is None
    generate_content.reset_mock()
    assert model_adapters.make_model_adapter(
        model_adapters.ModelAdapterInputs(content_config, key, tools, http_progress=progress)
    ) is generate_content.return_value
    generate_content.call_args.kwargs["http_progress"](403)
    progress.assert_called_once_with("gemini_generate_content", 403)
    progress.reset_mock()

    transport = chat_transport()
    chat_config = config.model_copy(update={
        "common_factors": config.common_factors.model_copy(update={"transport": transport}),
    })
    assert model_adapters.make_model_adapter(
        model_adapters.ModelAdapterInputs(chat_config, key, tools, http_progress=progress)
    ) is chat.return_value
    assert chat.call_args.kwargs["allowed_endpoint_urls"] == (transport.endpoint_url,)
    assert chat.call_args.kwargs["output_token_field"] == transport.output_token_field
    chat.call_args.kwargs["http_progress"](200)
    progress.assert_called_once_with("modal_chat", 200)

    unknown = config.model_copy(update={
        "common_factors": config.common_factors.model_copy(update={"transport": object()}),
    })
    with pytest.raises(ValueError, match="unsupported"):
        model_adapters.make_model_adapter(model_adapters.ModelAdapterInputs(unknown, key, tools))

    responses.assert_called_once()
    generate_content.assert_called_once()
    chat.assert_called_once()


def test_actual_static_transport_checks(prepared):
    setup, _arguments = prepared
    transport = chat_transport()
    config = (
        setup.plans[0]
        .configs[0]
        .model_copy(
            update={
                "common_factors": setup.plans[0]
                .configs[0]
                .common_factors.model_copy(update={"transport": transport})
            }
        )
    )
    # Only the transport settings matter here.
    plan = setup.plans[0].model_copy(update={"configs": (config,)})
    with pytest.raises(campaign_setup.CampaignSetupError, match="MODAL_SETTINGS_UNATTESTED"):
        campaign_setup.transport_check(dataclasses.replace(setup, plans=(plan, plan)))
    original = setup.plans[0].configs[0]
    config = original.model_copy(
        update={"randomness": original.randomness.model_copy(update={"requested_seed": 17})}
    )
    plan = setup.plans[0].model_copy(update={"configs": (config,)})
    with pytest.raises(campaign_setup.CampaignSetupError, match="RESPONSES_SEED_UNSUPPORTED"):
        campaign_setup.transport_check(dataclasses.replace(setup, plans=(plan, plan)))


def test_scorer_explicit_argv_keeps_existing_cli_output(monkeypatch, capsys):
    import sys

    from incident_platform.evaluation import case_review_cli as scorer

    argv = ["plan", "--repo", str(ROOT), "--model-key", "compare-scripted-replies", "--repetition", "1"]
    scorer.main(argv)
    explicit = capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["check-runs", *argv])
    scorer.main()
    original = capsys.readouterr().out
    assert original == explicit
    rows = explicit.splitlines()[2:]
    assert len(rows) == 240
    assert {row.split("\t")[-1] for row in rows} == {B1, B2, B3, B4}


def test_invalid_json_error_does_not_repeat_secret_keys(tmp_path, capsys):
    profile = tmp_path / "invalid.json"
    profile.write_text('{"secret-sentinel":1,"secret-sentinel":2}')
    assert (
        cli.main(
            [
                "prepare",
                "--repo",
                str(ROOT),
                "--work",
                str(tmp_path / "work"),
                "--profile",
                str(profile),
            ]
        )
        == 2
    )
    failure = capsys.readouterr().out
    assert "PROFILE_OR_SETUP_INVALID" in failure
    assert "secret-sentinel" not in failure


def test_unsupported_seed_stops_before_saving_or_rebuilding_settings(prepared, monkeypatch):
    setup, arguments = prepared
    repetition = setup.template.repetitions[0]
    seeded = setup.template.model_copy(
        update={
            "repetitions": (
                repetition.model_copy(
                    update={
                        "randomness": repetition.randomness.model_copy(
                            update={"requested_seed": 17}
                        )
                    }
                ),
            )
        }
    )
    monkeypatch.setattr(campaign_setup, "load_observed_template", lambda raw: seeded)
    monkeypatch.setattr(campaign_setup, "load_profile", lambda raw, root: seeded)
    monkeypatch.setattr(
        campaign_setup,
        "build_observed_plans",
        lambda *args: pytest.fail("Reject an unsupported transport before saving the run settings."),
    )
    arguments.command = "run"
    with pytest.raises(campaign_setup.CampaignSetupError, match="RESPONSES_SEED_UNSUPPORTED"):
        campaign_setup.prepare(arguments)
    arguments.work = setup.work.parent / "new-work"
    with pytest.raises(campaign_setup.CampaignSetupError, match="RESPONSES_SEED_UNSUPPORTED"):
        campaign_setup.prepare(arguments)
    assert not arguments.work.exists()


def test_b4_configuration_error_is_not_reported_as_expected_pause(prepared, monkeypatch, capsys):
    setup, _arguments = prepared
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(campaign_run, "transport_check", lambda value: None)
    monkeypatch.setattr(campaign_run, "credential_check", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        campaign_run,
        "install_observed_campaign",
        AsyncMock(side_effect=ValueError("invalid B4 admission secret-sentinel")),
    )
    assert cli.main(["run", "--work", str(setup.work), "--b4-on", "invalid-admission.json"]) == 2
    output = capsys.readouterr().out
    assert json.loads(output)["status"] == "blocked"
    assert "b4-review-required" not in output
    assert "secret-sentinel" not in output


def test_b4_approval_error_points_to_the_selected_settings_and_sources(
    prepared, monkeypatch, capsys,
):
    setup, _ = prepared
    approval = Mock(side_effect=ValueError("B4 approval differs from the saved plan"))
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(campaign_run, "check_b4_plan_approval", approval)

    assert cli.main([
        "run", "--work", str(setup.work), "--baseline", B4, "--condition", "off",
        "--b4-off", "approval.json",
    ]) == 2
    result = json.loads(capsys.readouterr().out)
    assert (result["status"], result["stage"], result["condition"]) == ("blocked", "b4_admission", "off")
    assert result["fix"] == (
        "Check the B4 approval file for the selected condition and the saved B4 settings. "
        "Make sure you can read the required source files."
    )
    approval.assert_called_once()


@pytest.mark.parametrize("command", ["export", "score"])
def test_export_without_answer_reviews_and_score_requires_them(prepared, monkeypatch, capsys, command):
    from incident_platform.evaluation import case_review_cli as scorer

    setup, _arguments = prepared
    checks = []

    def validate(root, matrix, plans):
        checks.append(plans)
        return {plan.configs[0].dt_condition: plan for plan in plans}

    monkeypatch.setattr(scorer, "read_observed_plans", lambda path: setup.plans)
    monkeypatch.setattr(
        scorer, "campaign_matrix", lambda *args, **kwargs: SimpleNamespace(cases=())
    )
    monkeypatch.setattr(scorer, "_observed_plans_for_matrix", validate)
    monkeypatch.setattr(
        scorer, "observed_campaign_report", lambda *args, **kwargs: {"fixture": "unchanged"}
    )
    arguments = [
        command, "--repo", str(ROOT), "--model-key", "test-model",
        "--repetition", "1", "--native-plans", str(setup.directory / "plans"),
    ]
    if command == "score":
        with pytest.raises(SystemExit) as failure:
            scorer.main(arguments)
        assert failure.value.code == 1
        assert json.loads(capsys.readouterr().out)["code"] == "ANSWER_REVIEWS_MISSING"
        assert not checks
    else:
        scorer.main(arguments)
        assert checks == [setup.plans]
        assert json.loads(capsys.readouterr().out) == {"fixture": "unchanged", "original_archive_paths": {}}


def test_new_run_uses_default_key_and_saved_run_keeps_its_key_name(prepared, monkeypatch):
    from incident_platform.experiments.inputs import runtime_keys as runtime_keys_module

    setup, arguments = prepared
    monkeypatch.setattr(
        runtime_keys_module, "read_file_secret", lambda *args: pytest.fail("prepare must not read dotenv")
    )
    arguments.work = setup.work.parent / "new-default"
    arguments.key_env = None
    new = campaign_setup.prepare(arguments)
    assert new.runtime.provider_key_env == "OPENAI_API_KEY"
    arguments.work = setup.work.parent / "saved-run"
    arguments.key_env = "SAMPLE_MODEL_KEY"
    saved = campaign_setup.prepare(arguments)
    before = (saved.directory / "runtime.json").read_bytes()
    arguments.key_env = None
    assert campaign_setup.prepare(arguments).runtime.provider_key_env == "SAMPLE_MODEL_KEY"
    assert (saved.directory / "runtime.json").read_bytes() == before


def test_cli_database_only_lookup_and_sanitized_dotenv_error(
    prepared: tuple[campaign_setup.CampaignSetup, Namespace],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from incident_platform.common.environment import EnvironmentSettingsError
    from incident_platform.experiments.inputs import runtime_keys as runtime_keys_module

    setup, _arguments = prepared
    lookups = []
    monkeypatch.delenv(setup.runtime.database_url_env, raising=False)
    monkeypatch.delenv(setup.runtime.provider_key_env, raising=False)

    def read_database_from_env_file(path: Path, name: str) -> SecretStr:
        assert path.name == ".env"
        lookups.append(name)
        assert name == setup.runtime.database_url_env
        return SecretStr("synthetic-database")

    monkeypatch.setattr(runtime_keys_module, "read_file_secret", read_database_from_env_file)
    campaign_setup.credential_check(setup, provider=False)
    assert lookups == [setup.runtime.database_url_env]
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(campaign_run, "transport_check", lambda value: None)

    def invalid(path: Path, name: str) -> Never:
        raise EnvironmentSettingsError("secret-sentinel")

    monkeypatch.setattr(runtime_keys_module, "read_file_secret", invalid)
    assert cli.main(["run", "--work", str(setup.work)]) == 2
    output = capsys.readouterr().out
    failure = json.loads(output)
    assert failure["code"] == "RUN_ENVIRONMENT_INVALID"
    assert failure["stage"] == "credentials"
    assert failure["transport"] == setup.template.common_factors.transport.kind
    assert setup.runtime.database_url_env in failure["fix"]
    assert "secret-sentinel" not in output


@pytest.mark.asyncio
async def test_run_reads_the_env_file_on_demand_without_calling_the_model(
    prepared: tuple[campaign_setup.CampaignSetup, Namespace], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from incident_platform.common.environment import EnvironmentSettingsError
    from incident_platform.experiments.inputs import runtime_keys as environment_module
    from incident_platform.experiments.runs import set_up_case as runtime_module

    setup, _arguments = prepared
    config = setup.plans[0].configs[0]
    plan = setup.plans[0]
    runtime = setup.runtime.model_copy(
        update={"database_url_env": "TEST_DB", "provider_key_env": "TEST_KEY"}
    )
    runtime_path = tmp_path / "runtime.json"
    runtime_path.write_bytes(write_model_json(runtime))
    (tmp_path / ".env").write_text(
        "TEST_DB=synthetic-db\nTEST_KEY=synthetic-key\nMODAL_BEARER_TOKEN=wrong-provider\nMODAL_MODEL_ID=must-not-override\nMODAL_ENDPOINT_URL=https://ignored.invalid\n"
    )
    for name in ("TEST_DB", "TEST_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        runtime_module,
        "load_comparison_cases",
        lambda root: [
            SimpleNamespace(
                case_id=config.scenario.scenario_instance_id,
                scenario_id=config.scenario.scenario_id,
                scenario_input_id=config.scenario.scenario_input_id,
            )
        ],
    )
    catalog = runtime_module.load_seed_catalog(ROOT / "scenarios")
    monkeypatch.setattr(runtime_module, "load_seed_catalog", lambda root: catalog)
    resolved_names = []
    read_env_file = environment_module.read_file_secret

    def record_env_file_read(path: Path, name: str) -> SecretStr:
        resolved_names.append(name)
        return read_env_file(path, name)

    monkeypatch.setattr(environment_module, "read_file_secret", record_env_file_read)
    database_values, key_values = [], []
    store = SimpleNamespace(close=AsyncMock())

    def database(value):
        database_values.append(value)
        return store

    adapter = object()

    def provider(**kwargs):
        key_values.append(kwargs["api_key"].get_secret_value())
        return adapter

    monkeypatch.setattr(runtime_module.PostgresStore, "from_url", database)
    monkeypatch.setattr(model_adapters, "OpenAIResponsesAdapter", provider)
    saved_plan_bytes = write_model_json(plan)
    common = {
        "plan": plan,
        "repository_root": tmp_path,
        "authority_directory": tmp_path / "private",
        "bundle_directory": tmp_path / "bundles",
        "runtime_config": runtime_path,
    }
    inspection = await runtime_module.install_observed_campaign(**common, inspection_only=True)
    assert database_values == ["synthetic-db"] and key_values == []
    assert resolved_names == ["TEST_DB"]
    with pytest.raises(RuntimeError, match="read-only"):
        inspection.environment.adapter_factory(config)
    assert key_values == []
    await inspection.close()
    execution = await runtime_module.install_observed_campaign(**common)
    assert key_values == []
    assert execution.environment.adapter_factory(config) is adapter
    assert key_values == ["synthetic-key"]
    assert resolved_names == ["TEST_DB", "TEST_DB", "TEST_KEY"]
    assert write_model_json(plan) == saved_plan_bytes
    assert b"synthetic-key" not in runtime_path.read_bytes()
    await execution.close()

    # Emulate the installation context of a directly installed mixed-case plan.
    # Credential routing must use the selected Responses config, not the first
    # cell's Modal transport context, even without upstream matrix admission.
    runtime_path.write_bytes(
        write_model_json(runtime.model_copy(update={"provider_key_env": "MODAL_BEARER_TOKEN"}))
    )
    original_environment = runtime_module.RuntimeEnvironment

    def modal_installation_context(root, db, key, transport, **kwargs):
        return original_environment(root, db, key, "modal_chat", **kwargs)

    monkeypatch.setattr(runtime_module, "RuntimeEnvironment", modal_installation_context)
    original_process = runtime_module.read_process_secret

    def no_modal_lookup(name):
        assert name != "MODAL_BEARER_TOKEN", "Responses must not select a Modal credential"
        return original_process(name)

    monkeypatch.setattr(runtime_module, "read_process_secret", no_modal_lookup)
    guarded = await runtime_module.install_observed_campaign(**common)
    with pytest.raises(EnvironmentSettingsError):
        guarded.environment.adapter_factory(config)
    assert key_values == ["synthetic-key"]
    assert "MODAL_BEARER_TOKEN" not in resolved_names
    await guarded.close()


async def test_installed_worker_checks_the_saved_model_tools_and_call_limit(
    inputs: tuple[ObservedCampaignTemplate, tuple[ObservedNativePlan, ObservedNativePlan]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_inference_port import make_request

    from incident_platform.experiments.inputs.transport_settings import ObservedWorkerTransport
    from incident_platform.experiments.runs.call_limits import (
        DispatchReservations,
        SharedDispatchBudget,
    )
    from incident_platform.experiments.runs.set_up_case import transport_registry
    from incident_platform.inference.model import Message
    from incident_platform.inference.port import InferenceRequestError

    _, plans = inputs
    config = plans[0].configs[0]
    tools = transport_registry(config)
    python = tmp_path / "python"
    python.touch()
    model_files = tmp_path / "model"
    model_files.mkdir()
    worker = model_adapters.ModelWorkerInstall(python, model_files, SharedDispatchBudget(
        max_calls=2, max_requested_output_tokens=100_000,
        monotonic_deadline=10.0, restored=DispatchReservations(0, 0), monotonic=lambda: 0.0,
    ))
    assert cli.main(["worker-settings"]) == 0
    selected = json.loads(capsys.readouterr().out)
    old = config.common_factors.resources
    settings = old.settings.model_copy(update=selected["settings"] | {"settings_id": selected["settings_id"]})
    wire = ObservedWorkerTransport.model_validate(selected["transport"] | {"max_model_calls": 2})
    config = config.model_copy(update={
        "common_factors": config.common_factors.model_copy(update={
            "transport": wire, "resources": old.model_copy(update={"settings": settings}),
        }),
    })

    reply = SimpleNamespace(text="Test reply")
    generate = AsyncMock(return_value=reply)
    monkeypatch.setattr(model_adapters.ComparisonWorkerAdapter, "generate", generate)
    adapter = model_adapters.make_model_adapter(
        model_adapters.ModelAdapterInputs(config, None, tools, worker=worker),
    )
    request = make_request().model_copy(update={
        "model": transformers_tool_adapter.MODEL, "settings": settings, "allowed_tools": (),
        "messages": (Message(role="system", content="Read the request."),
                     Message(role="user", content='{"source": "saved"}')),
    })
    assert adapter.input_size(request) > 0
    unexpected = request.model_copy(update={
        "settings": settings.model_copy(update={"settings_id": "different_settings"}),
    })
    with pytest.raises(InferenceRequestError):
        adapter.input_size(unexpected)
    generate.assert_not_awaited()
    assert await adapter.generate(request) is reply
    assert await adapter.generate(request) is reply
    with pytest.raises(InferenceRequestError):
        await adapter.generate(request)
    assert generate.await_count == 2
