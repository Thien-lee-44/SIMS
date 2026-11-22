"""Operator plumbing tests; full 240-cell factor parity lives in test_dev30_profile."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments import dev30_cli as cli
from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.observed_native_records import exact


@pytest.fixture(scope="module")
def inputs():
    # A single original case isolates orchestration; this does not certify a full matrix.
    template = observed_template()
    cases = planner.load_dev30_catalog(ROOT)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner, "load_dev30_catalog", lambda root: cases[:1])
        patch.setattr(planner, "validate_observed_plans", lambda root, plans: None)
        plans = planner.build_observed_plans(ROOT, template)
    return template, plans


@pytest.fixture
def prepared(tmp_path, monkeypatch, inputs):
    template, plans = inputs
    monkeypatch.setattr(cli, "build_observed_plans", lambda root, value, **kwargs: plans)
    profile = tmp_path / "profile.json"
    profile.write_bytes(exact(template))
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
    return cli.prepare(arguments), arguments


def test_prepare_preserves_original_bytes_and_exact_allocations(prepared, monkeypatch):
    setup, arguments = prepared
    monkeypatch.setenv("TEST_PROVIDER_KEY", "secret-sentinel-never-publish")
    before = {
        str(path.relative_to(setup.directory)): path.read_bytes()
        for path in setup.directory.rglob("*")
        if path.is_file()
    }
    assert before["template.json"] == exact(setup.template)
    for plan, allocation in zip(setup.plans, setup.runtime.allocations, strict=True):
        assert before[f"plans/dt-{plan.configs[0].dt_condition}/plan.json"] == exact(plan)
        assert allocation.plan_sha256 == cli._allocation(plan)["plan_sha256"]
    assert setup.runtime.max_total_attempts == sum(
        item.max_attempts for item in setup.runtime.allocations
    )
    assert all(b"secret-sentinel" not in raw for raw in before.values())
    assert cli.prepare(arguments) == setup
    assert before == {
        str(path.relative_to(setup.directory)): path.read_bytes()
        for path in setup.directory.rglob("*")
        if path.is_file()
    }


def test_changed_profile_and_environment_do_not_rewrite_setup(prepared):
    setup, arguments = prepared
    arguments.key_env = "DIFFERENT_KEY"
    with pytest.raises(cli.SetupError, match="ENVIRONMENT_SELECTION_CHANGED"):
        cli.prepare(arguments)
    arguments.key_env = None
    changed = setup.template.model_copy(update={"suite_id": "different-suite"})
    arguments.profile.write_bytes(exact(changed))
    with pytest.raises(cli.SetupError, match="PROFILE_CHANGED"):
        cli.prepare(arguments)
    assert (setup.directory / "template.json").read_bytes() == exact(setup.template)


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


def test_schema_and_first_run_diagnostics(tmp_path, capsys):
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
    diagnostic = json.loads(output)
    assert diagnostic["stage"] == "profile_selection"
    assert diagnostic["error_type"] == "FileNotFoundError"
    assert "private-profile.json" not in output


def test_diagnostics_do_not_echo_exception_or_input_secret(tmp_path, capsys, monkeypatch):
    def reject(args):
        raise ValueError("postgresql://user:secret-sentinel@host/db")

    monkeypatch.setattr(cli, "prepare", reject)
    assert cli.main(["run", "--work", str(tmp_path)]) == 2
    text = capsys.readouterr().out
    assert "secret-sentinel" not in text
    assert "ORIGINAL_INPUT_OR_OWNER_REJECTED" in text
    assert json.loads(text)["stage"] == "setup"
    assert json.loads(text)["error_type"] == "ValueError"


@pytest.mark.asyncio
async def test_not_started_status_never_installs_or_reads_credentials(prepared, monkeypatch):
    setup, arguments = prepared
    arguments.command = "status"
    monkeypatch.setattr(
        cli, "credential_check", lambda *args, **kwargs: pytest.fail("credential read")
    )
    monkeypatch.setattr(
        cli, "install_observed_campaign", AsyncMock(side_effect=AssertionError("install"))
    )
    rows = await cli.operate(setup, arguments)
    assert [row["condition"] for row in rows] == ["on", "off"]
    assert [row["missing_cells"] for row in rows] == [len(plan.configs) for plan in setup.plans]
    assert all(row["retained_attempts"] == 0 for row in rows)
    assert all(row["status"] == "not-started" and row["runtime_verified"] is False for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_head", [False, True])
async def test_run_uses_owned_head_for_resume_and_pauses_both_b4_arms(
    prepared, monkeypatch, has_head
):
    setup, arguments = prepared
    arguments.command = "run"
    monkeypatch.setattr(cli, "transport_check", lambda value: None)
    monkeypatch.setattr(cli, "credential_check", lambda *args, **kwargs: None)
    calls, closed = [], []

    @dataclass
    class Installation:
        plan: object
        admit_b4: object
        close: object

    async def install(**kwargs):
        condition = kwargs["plan"].configs[0].dt_condition

        async def close():
            closed.append(condition)

        async def admission(*args):
            pytest.fail("missing B4 admission cannot admit")

        return Installation(kwargs["plan"], admission, close)

    class Producer:
        run = cli.OwnedObservedCampaignProducer.run

        def __init__(self, installation, **kwargs):
            self.installation = installation
            self.head = self.checkpoint() if has_head else None
            self.inspections = 0

        def checkpoint(self):
            return SimpleNamespace(
                directory=Path("owned-original"),
                manifest_sha256="a" * 64,
                verified=SimpleNamespace(
                    attempts=(),
                    manifest=SimpleNamespace(
                        planned_run_count=4, missing_or_unexecuted=(1,), in_flight=None
                    ),
                ),
            )

        async def inspect(self):
            self.inspections += 1
            return self.head

        def _progress(self, *args):
            pass

        async def _publish(self, pending):
            assert pending is None
            calls.append((self.installation.plan.configs[0].dt_condition, False, self.inspections))
            self.head = self.checkpoint()

        async def _resume_pending(self):
            calls.append((self.installation.plan.configs[0].dt_condition, True, self.inspections))

        def _next(self):
            return SimpleNamespace(configuration="B4")

    monkeypatch.setattr(cli, "install_observed_campaign", install)
    monkeypatch.setattr(cli, "OwnedObservedCampaignProducer", Producer)
    # An existing empty directory is not a committed checkpoint.
    for plan in setup.plans:
        cli.observed_checkpoint_directory(setup.work / "private", plan).mkdir(parents=True)
    rows = await cli.operate(setup, arguments)
    assert calls == [("on", has_head, 1), ("off", has_head, 1)]
    assert closed == ["on", "off"]
    assert all(row["status"] == "b4-review-required" for row in rows)
    assert all("--b4-" + row["condition"] in row["next"] for row in rows)


def test_static_transport_failure_precedes_credentials(prepared, monkeypatch):
    setup, arguments = prepared
    arguments.command = "run"

    def unsupported(value):
        raise cli.SetupError("MODAL_SETTINGS_UNATTESTED", "No effective settings evidence")

    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(cli, "transport_check", unsupported)
    monkeypatch.setattr(
        cli, "credential_check", lambda *args, **kwargs: pytest.fail("credential read")
    )
    assert cli.main(["run", "--work", str(setup.work)]) == 2


def test_export_delegates_exact_original_paths_and_factors(prepared, monkeypatch, capsys):
    from incident_platform.evaluation import dev30_campaign_cli as scorer

    setup, _arguments = prepared
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    rows = [
        {"condition": "on", "directory": "original-owned-on"},
        {"condition": "off", "directory": "original-owned-off"},
    ]
    monkeypatch.setattr(cli, "operate", AsyncMock(return_value=rows))
    captured = []

    def export(argv):
        captured.extend(argv)
        # The actual scorer remains responsible for the report bytes.
        Path(argv[argv.index("--output") + 1]).write_text('{"unchanged-scorer":true}')

    monkeypatch.setattr(scorer, "main", export)
    assert cli.main(["export", "--work", str(setup.work)]) == 0
    assert captured[0] == "score"
    for flag, value in (
        ("--native-family", "observed8"),
        ("--native-plans", str(setup.directory / "plans")),
        ("--model-key", setup.template.suite_id),
        ("--observed-on-archive", "original-owned-on"),
        ("--observed-off-archive", "original-owned-off"),
        ("--repetition", "1"),
    ):
        assert captured[captured.index(flag) + 1] == value
    assert (setup.work / "scores.json").read_bytes() == b'{"unchanged-scorer":true}'
    capsys.readouterr()
    assert cli.main(["export", "--work", str(setup.work), "--condition", "on"]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "EXPORT_REQUIRES_BOTH_CONDITIONS"


def test_export_propagates_original_scorer_rejection(prepared, monkeypatch, capsys):
    from incident_platform.evaluation import dev30_campaign_cli as scorer

    setup, _arguments = prepared
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(cli, "operate", AsyncMock(return_value=[]))

    def reject(argv):
        raise SystemExit(1)

    monkeypatch.setattr(scorer, "main", reject)
    with pytest.raises(SystemExit) as caught:
        cli.main(["export", "--work", str(setup.work)])
    assert caught.value.code == 1
    assert "exported" not in capsys.readouterr().out


def test_actual_static_transport_checks(prepared):
    from incident_platform.experiments.observed_transport import ObservedModalTransport
    from incident_platform.inference.modal_chat import ModalChatLimits

    setup, _arguments = prepared
    transport = ObservedModalTransport(
        kind="modal_chat",
        codec_version="modal-chat-stateless-r2",
        endpoint_url="https://offline.invalid/v1",
        allowed_endpoint_urls=("https://offline.invalid/v1",),
        endpoint_kind="api_base",
        transport_security="https",
        output_token_field="max_tokens",
        allowed_resolved_model_ids=("offline-model",),
        enable_thinking=None,
        reasoning_effort=None,
        limits=ModalChatLimits(
            max_request_bytes=100000,
            max_response_bytes=100000,
            max_output_tokens=2048,
            max_timeout_ms=10000,
        ),
    )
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
    # Deliberately isolated static check; this is not a frozen/live-ready plan.
    plan = setup.plans[0].model_copy(update={"configs": (config,)})
    with pytest.raises(cli.SetupError, match="MODAL_SETTINGS_UNATTESTED"):
        cli.transport_check(cli.replace(setup, plans=(plan, plan)))
    original = setup.plans[0].configs[0]
    config = original.model_copy(
        update={"randomness": original.randomness.model_copy(update={"requested_seed": 17})}
    )
    plan = setup.plans[0].model_copy(update={"configs": (config,)})
    with pytest.raises(cli.SetupError, match="RESPONSES_SEED_UNSUPPORTED"):
        cli.transport_check(cli.replace(setup, plans=(plan, plan)))


def test_scorer_explicit_argv_preserves_existing_cli_output(monkeypatch, capsys):
    import sys

    from incident_platform.evaluation import dev30_campaign_cli as scorer

    argv = ["plan", "--repo", str(ROOT), "--model-key", "offline-parity", "--repetition", "1"]
    scorer.main(argv)
    explicit = capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["dev30_campaign_cli", *argv])
    scorer.main()
    original = capsys.readouterr().out
    assert original == explicit
    rows = explicit.splitlines()[2:]
    assert len(rows) == 240
    assert {row.split("\t")[-1] for row in rows} == {"B1", "B2", "B3", "B4"}


def test_invalid_json_diagnostic_does_not_echo_secret_key(tmp_path, capsys):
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
    diagnostic = capsys.readouterr().out
    assert "PROFILE_OR_SETUP_INVALID" in diagnostic
    assert "secret-sentinel" not in diagnostic


def test_known_unsupported_seed_blocks_before_freeze_or_setup_rebuild(prepared, monkeypatch):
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
    monkeypatch.setattr(cli, "load_observed_template", lambda raw: seeded)
    monkeypatch.setattr(cli, "load_profile", lambda raw, root: seeded)
    monkeypatch.setattr(
        cli,
        "build_observed_plans",
        lambda *args: pytest.fail("unsupported transport must fail before freeze"),
    )
    arguments.command = "run"
    with pytest.raises(cli.SetupError, match="RESPONSES_SEED_UNSUPPORTED"):
        cli.prepare(arguments)
    arguments.work = setup.work.parent / "new-work"
    with pytest.raises(cli.SetupError, match="RESPONSES_SEED_UNSUPPORTED"):
        cli.prepare(arguments)
    assert not arguments.work.exists()


def test_b4_configuration_error_is_not_reported_as_expected_pause(prepared, monkeypatch, capsys):
    setup, _arguments = prepared
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(cli, "transport_check", lambda value: None)
    monkeypatch.setattr(cli, "credential_check", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli,
        "install_observed_campaign",
        AsyncMock(side_effect=ValueError("invalid B4 admission secret-sentinel")),
    )
    assert cli.main(["run", "--work", str(setup.work), "--b4-on", "invalid-admission.json"]) == 2
    output = capsys.readouterr().out
    assert json.loads(output)["status"] == "blocked"
    assert "b4-review-required" not in output
    assert "secret-sentinel" not in output


def test_exporter_validates_at_inspection_boundary_once(prepared, monkeypatch, capsys):
    from incident_platform.evaluation import dev30_campaign_cli as scorer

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
    monkeypatch.setattr(scorer, "load_dev30_gold", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        scorer, "observed_campaign_report", lambda *args, **kwargs: {"fixture": "unchanged"}
    )
    scorer.main(
        [
            "score",
            "--repo",
            str(ROOT),
            "--model-key",
            "fixture",
            "--repetition",
            "1",
            "--native-family",
            "observed8",
            "--native-plans",
            str(setup.directory / "plans"),
        ]
    )
    assert checks == [setup.plans]
    assert json.loads(capsys.readouterr().out) == {
        "fixture": "unchanged",
        "original_archive_paths": {},
    }


@pytest.mark.asyncio
async def test_empty_checkpoint_directory_reports_all_cells_missing(prepared, monkeypatch):
    setup, arguments = prepared
    arguments.command = "status"
    monkeypatch.setattr(cli, "credential_check", lambda *args, **kwargs: None)
    close = AsyncMock()
    monkeypatch.setattr(
        cli, "install_observed_campaign", AsyncMock(return_value=SimpleNamespace(close=close))
    )
    monkeypatch.setattr(
        cli,
        "OwnedObservedCampaignProducer",
        lambda *args, **kwargs: SimpleNamespace(inspect=AsyncMock(return_value=None)),
    )
    for plan in setup.plans:
        cli.observed_checkpoint_directory(setup.work / "private", plan).mkdir(parents=True)
    rows = await cli.operate(setup, arguments)
    assert [row["missing_cells"] for row in rows] == [len(plan.configs) for plan in setup.plans]
    assert all(
        row["status"] == "not-started" and row["retained_attempts"] == 0 and row["pending"] is False
        for row in rows
    )
    assert close.await_count == 2


def test_new_setup_key_default_and_legacy_setup_without_secret_reads(prepared, monkeypatch):
    from incident_platform.experiments import dev30_environment

    setup, arguments = prepared
    monkeypatch.setattr(
        dev30_environment, "_local_value", lambda *args: pytest.fail("prepare must not read dotenv")
    )
    arguments.work = setup.work.parent / "new-default"
    arguments.key_env = None
    new = cli.prepare(arguments)
    assert new.runtime.provider_key_env == "OPENAI_API_KEY"
    arguments.work = setup.work.parent / "legacy"
    arguments.key_env = "DEV30_PROVIDER_KEY"
    legacy = cli.prepare(arguments)
    before = (legacy.directory / "runtime.json").read_bytes()
    arguments.key_env = None
    assert cli.prepare(arguments).runtime.provider_key_env == "DEV30_PROVIDER_KEY"
    assert (legacy.directory / "runtime.json").read_bytes() == before


def test_cli_database_only_lookup_and_sanitized_dotenv_error(
    prepared, monkeypatch, capsys, tmp_path
):
    from incident_platform.experiments import dev30_environment

    setup, _arguments = prepared
    lookups = []
    monkeypatch.delenv(setup.runtime.database_url_env, raising=False)
    monkeypatch.delenv(setup.runtime.provider_key_env, raising=False)

    def local(root, name):
        from pydantic import SecretStr

        lookups.append(name)
        assert name == setup.runtime.database_url_env
        return SecretStr("synthetic-database")

    monkeypatch.setattr(dev30_environment, "_local_value", local)
    cli.credential_check(setup, provider=False)
    assert lookups == [setup.runtime.database_url_env]
    monkeypatch.setattr(cli, "prepare", lambda args: setup)
    monkeypatch.setattr(cli, "transport_check", lambda value: None)

    def invalid(root, name):
        raise dev30_environment.LocalEnvironmentError("secret-sentinel")

    monkeypatch.setattr(dev30_environment, "_local_value", invalid)
    assert cli.main(["run", "--work", str(setup.work)]) == 2
    output = capsys.readouterr().out
    diagnostic = json.loads(output)
    assert diagnostic["code"] == "LOCAL_ENVIRONMENT_INVALID"
    assert diagnostic["stage"] == "credentials"
    assert diagnostic["transport"] == setup.template.common_factors.transport.kind
    assert setup.runtime.database_url_env in diagnostic["fix"]
    assert "secret-sentinel" not in output


@pytest.mark.asyncio
async def test_installed_runtime_loads_local_env_lazily_without_dispatch(
    prepared, monkeypatch, tmp_path
):
    from incident_platform.experiments import dev30_environment as environment_module
    from incident_platform.experiments import observed_runtime_installation as runtime_module

    setup, _arguments = prepared
    config = setup.plans[0].configs[0]
    plan = setup.plans[0]
    runtime = setup.runtime.model_copy(
        update={"database_url_env": "TEST_DB", "provider_key_env": "TEST_KEY"}
    )
    runtime_path = tmp_path / "runtime.json"
    runtime_path.write_bytes(exact(runtime))
    (tmp_path / ".env").write_text(
        "TEST_DB=synthetic-db\nTEST_KEY=synthetic-key\nMODAL_BEARER_TOKEN=wrong-provider\nMODAL_MODEL_ID=must-not-override\nMODAL_ENDPOINT_URL=https://ignored.invalid\n"
    )
    for name in ("TEST_DB", "TEST_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        runtime_module,
        "load_dev30_catalog",
        lambda root: [
            SimpleNamespace(
                case_id=config.scenario.scenario_instance_id,
                scenario_id=config.scenario.scenario_id,
                scenario_version=config.scenario.scenario_version,
            )
        ],
    )
    catalog = runtime_module.load_seed_catalog(ROOT / "scenarios")
    monkeypatch.setattr(runtime_module, "load_seed_catalog", lambda root: catalog)
    resolved_names = []
    original_local_value = environment_module._local_value

    def local_value(root, name):
        resolved_names.append(name)
        return original_local_value(root, name)

    monkeypatch.setattr(environment_module, "_local_value", local_value)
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
    monkeypatch.setattr(runtime_module, "OpenAIResponsesAdapter", provider)
    frozen = exact(plan)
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
    assert exact(plan) == frozen
    assert b"synthetic-key" not in runtime_path.read_bytes()
    await execution.close()

    # Emulate the installation context of a directly installed mixed-case plan.
    # Credential routing must use the selected Responses config, not the first
    # cell's Modal transport context, even without upstream matrix admission.
    runtime_path.write_bytes(
        exact(runtime.model_copy(update={"provider_key_env": "MODAL_BEARER_TOKEN"}))
    )
    original_environment = runtime_module.RuntimeEnvironment

    def modal_installation_context(root, db, key, transport, **kwargs):
        return original_environment(root, db, key, "modal_chat", **kwargs)

    monkeypatch.setattr(runtime_module, "RuntimeEnvironment", modal_installation_context)
    original_process = runtime_module._private_environment

    def no_modal_lookup(name):
        assert name != "MODAL_BEARER_TOKEN", "Responses must not select a Modal credential"
        return original_process(name)

    monkeypatch.setattr(runtime_module, "_private_environment", no_modal_lookup)
    guarded = await runtime_module.install_observed_campaign(**common)
    with pytest.raises(environment_module.LocalEnvironmentError):
        guarded.environment.adapter_factory(config)
    assert key_values == ["synthetic-key"]
    assert "MODAL_BEARER_TOKEN" not in resolved_names
    await guarded.close()
