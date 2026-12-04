"""Check setup using stored run plans and test services."""

from asyncio import CancelledError
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr, ValidationError
from workflow_plan_setup import ROOT, observed_plan_pair

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.runs import set_up_case
from incident_platform.experiments.runs.run_dependencies import (
    ObservedAttemptIds,
    ObservedCampaignInstallation,
)
from incident_platform.experiments.runs.set_up_case import (
    ObservedBatchAllocation,
    ObservedRuntimeConfig,
    _allocation,
    install_observed_campaign,
)
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
from incident_platform.guidance.settings import GuidanceSettings
from incident_platform.inference.model import RunContext
from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult


@pytest.fixture(scope="module")
def plans() -> tuple[ObservedNativePlan, ObservedNativePlan]:
    return observed_plan_pair()


def runtime_for(plans: tuple[ObservedNativePlan, ...]) -> ObservedRuntimeConfig:
    allocations = []
    for plan in plans:
        attempts = calls = tokens = 0
        for config in plan.configs:
            common = config.common_factors
            maximum = common.resources.settings.max_output_tokens
            assert maximum is not None
            count = common.inference.retry.max_attempts
            attempts += count
            calls += count * common.resources.max_calls
            tokens += count * common.resources.max_calls * maximum
        allocations.append(ObservedBatchAllocation(plan_sha256=sha256(write_model_json(plan)).hexdigest(),
            max_attempts=attempts, max_model_calls=calls, max_reserved_output_tokens=tokens))
    return ObservedRuntimeConfig(schema_id="comparison_runtime",
        service_id="sample-run-service", database_url_env="SYNTHETIC_DATABASE_URL", provider_key_env="SYNTHETIC_PROVIDER_KEY",
        allocations=tuple(allocations), max_total_attempts=sum(item.max_attempts for item in allocations),
        max_total_model_calls=sum(item.max_model_calls for item in allocations),
        max_total_reserved_output_tokens=sum(item.max_reserved_output_tokens for item in allocations))


def test_preflight_reports_independent_settings_errors_without_reading_credentials() -> None:
    entry = {"plan_sha256": "a" * 64, "max_attempts": 2, "max_model_calls": 3, "max_reserved_output_tokens": 4}
    with pytest.raises(ValidationError) as invalid:
        ObservedRuntimeConfig.model_validate({
            "schema_id": set_up_case.COMPARISON_RUNTIME, "service_id": "case-runner",
            "database_url_env": "RUN_KEY", "provider_key_env": "RUN_KEY", "allocations": [entry, entry],
            "max_total_attempts": 1, "max_total_model_calls": 1, "max_total_reserved_output_tokens": 1,
        })
    message = invalid.value.errors()[0]["msg"]
    checks = ["different environment variables", "one budget entry for each saved plan", "budget for attempts",
              "budget for model calls", "budget for output tokens"]
    assert [message.index(part) for part in checks] == sorted(message.index(part) for part in checks)


def private_config(tmp_path: Path, plans: tuple[ObservedNativePlan, ...]) -> Path:
    path = tmp_path / "runtime.json"
    path.write_text(runtime_for(plans).model_dump_json(), encoding="utf-8")
    return path


class StoreDouble:
    def __init__(self) -> None:
        self.close = AsyncMock()


def install_private_doubles(
    monkeypatch: pytest.MonkeyPatch, *, store: StoreDouble | None = None,
) -> list[str]:
    read = []

    def private(name: str) -> SecretStr:
        read.append(name)
        assert name == "SYNTHETIC_DATABASE_URL", "inspection accessed a provider credential"
        return SecretStr("postgresql+asyncpg://synthetic.invalid/saved_runs")

    monkeypatch.setattr("incident_platform.experiments.runs.set_up_case.read_process_secret", private)
    monkeypatch.setattr(set_up_case.PostgresStore, "from_url", lambda _: store or StoreDouble())
    return read


async def test_inspection_opens_saved_results_without_run_services_or_model_credentials(tmp_path, monkeypatch, plans):
    reads = install_private_doubles(monkeypatch)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    installed = await install_observed_campaign(plan=plans[0], repository_root=ROOT, authority_directory=authority,
        bundle_directory=bundles, runtime_config=private_config(tmp_path, plans), inspection_only=True)
    config = plans[0].configs[0]
    ids = ObservedAttemptIds(config.config_id, "original-run", "reasoning-trace", "incident", "ingestion-trace",
                            "execution", None)
    with pytest.raises(RawSourceError):
        installed.environment.sources_for(config, ids)
    context = RunContext(run_id=ids.run_id, trace_id=ids.trace_id, incident_id=ids.incident_id, state_version=None, role=None)
    with pytest.raises(CheckpointConflictError):
        installed.environment.raw_for(context)
    with pytest.raises(RuntimeError, match="read-only"):
        installed.environment.adapter_factory(config)
    assert reads == ["SYNTHETIC_DATABASE_URL"]
    assert not authority.exists() and not bundles.exists()
    assert isinstance(installed.environment.clock(), datetime)
    assert installed.environment.clock().tzinfo == UTC
    await installed.close()


@pytest.mark.parametrize(
    ("startup_step", "startup_error", "close_error"),
    [
        pytest.param("open_guidance", ValueError("open guidance"), None, id="open_guidance"),
        pytest.param("build_guidance", ValueError("build guidance"), None, id="build_guidance"),
        pytest.param("read_catalog", OSError("read catalog"), None, id="read_catalog"),
        pytest.param(
            "build_runner", RuntimeError("build runner"), OSError("close guidance"),
            id="runner_and_close_error",
        ),
        pytest.param("build_runner", CancelledError(), None, id="cancel_startup"),
        pytest.param(None, None, None, id="success"),
    ],
)
async def test_campaign_closes_resources_after_failed_start_or_on_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plans: tuple[ObservedNativePlan, ObservedNativePlan],
    startup_step: str | None,
    startup_error: BaseException | None,
    close_error: OSError | None,
) -> None:
    closed: list[str] = []
    store = StoreDouble()
    store.close.side_effect = lambda: closed.append("store")
    reads = install_private_doubles(monkeypatch, store=store)

    def close_guidance() -> None:
        closed.append("guidance")
        if close_error is not None:
            raise close_error

    dispose = AsyncMock(side_effect=close_guidance)
    guidance_store = SimpleNamespace(engine=SimpleNamespace(dispose=dispose))
    monkeypatch.setattr(
        GuidanceSettings, "open_store",
        Mock(return_value=guidance_store,
             side_effect=startup_error if startup_step == "open_guidance" else None),
    )
    if startup_step == "build_guidance":
        monkeypatch.setattr(set_up_case, "GuidanceService", Mock(side_effect=startup_error))
    elif startup_step == "read_catalog":
        monkeypatch.setattr(set_up_case, "load_seed_catalog", Mock(side_effect=startup_error))
    elif startup_step == "build_runner":
        monkeypatch.setattr(set_up_case.RunnerFactory, "create", Mock(side_effect=startup_error))

    async def install() -> ObservedCampaignInstallation:
        return await install_observed_campaign(
            plan=plans[0], repository_root=ROOT, authority_directory=tmp_path / "authority",
            bundle_directory=tmp_path / "bundles", runtime_config=private_config(tmp_path, plans),
            guidance_settings=GuidanceSettings(
                site_id="sample-site", scope_id="sample-scope", policy_id="sample-policy",
                words="Look up the approved guidance.",
            ),
        )

    if startup_error is not None:
        with pytest.raises(type(startup_error)) as caught:
            await install()
        assert caught.value is startup_error
        if close_error is not None:
            assert caught.value.__notes__ == ["Could not close all campaign resources."]
    else:
        installed = await install()
        assert closed == []
        assert installed.environment.store is store
        assert installed.guidance is not None and installed.guidance.store is guidance_store
        await installed.close()

    assert reads == ["SYNTHETIC_DATABASE_URL"]
    store.close.assert_awaited_once()
    if startup_step == "open_guidance":
        assert closed == ["store"]
        dispose.assert_not_awaited()
    else:
        assert closed == ["guidance", "store"]
        dispose.assert_awaited_once()


@pytest.mark.parametrize("baseline", [B1, B2, B3, B4])
async def test_original_ingestion_checkpoint_uses_ingestion_trace_and_prestate_context(tmp_path, monkeypatch, plans, baseline):
    install_private_doubles(monkeypatch)
    installed = await install_observed_campaign(plan=plans[0], repository_root=ROOT, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", runtime_config=private_config(tmp_path, plans))
    config = next(config for config in plans[0].configs if config.configuration == baseline)
    ids = ObservedAttemptIds(config.config_id, "original-run", "reasoning-trace", "incident", "ingestion-trace",
                            "execution", None)
    sources = installed.environment.sources_for(config, ids)

    class NoSubmission:
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            pytest.fail("installing an observer must not submit evidence")

    context = RunContext(run_id=ids.run_id, trace_id=ids.ingestion_trace_id, incident_id=ids.incident_id,
                         state_version=None, role=None)
    case = next(case for case in load_comparison_cases(ROOT) if case.case_id == config.scenario.scenario_instance_id)
    observer = sources.wrap_evidence_sender(context, case.scenario, NoSubmission())
    assert observer.context == context
    await installed.close()


@pytest.mark.parametrize("field", ["max_attempts", "max_model_calls", "max_reserved_output_tokens"])
def test_entire_plan_retry_and_call_reservations_must_fit_exact_allocation(plans, field):
    runtime = runtime_for(plans)
    for plan in plans:
        _allocation(plan, runtime)
    document = runtime.model_dump(mode="json")
    document["allocations"][0][field] -= 1
    smaller = ObservedRuntimeConfig.model_validate(document)
    with pytest.raises(ValueError, match="exceed the run budget"):
        _allocation(plans[0], smaller)


def test_two_batches_cannot_exceed_the_campaign_quota(plans):
    document = runtime_for(plans).model_dump(mode="json")
    document["max_total_model_calls"] -= 1
    with pytest.raises(ValidationError, match="exceed the run budget for model calls"):
        ObservedRuntimeConfig.model_validate(document)


def test_database_inspection_cannot_select_the_provider_credential_variable(plans):
    document = runtime_for(plans).model_dump(mode="json")
    document["database_url_env"] = document["provider_key_env"]
    with pytest.raises(ValidationError, match="different environment variables"):
        ObservedRuntimeConfig.model_validate(document)


async def test_symlink_authority_is_refused_before_private_environment_access(tmp_path, monkeypatch, plans):
    target = tmp_path / "actual"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr("incident_platform.experiments.runs.set_up_case.read_process_secret",
                        lambda *_: pytest.fail("invalid paths must fail before private environment access"))
    with pytest.raises(ValueError, match="symbolic links"):
        await install_observed_campaign(plan=plans[0], repository_root=ROOT, authority_directory=alias / "authority",
            bundle_directory=tmp_path / "bundles", runtime_config=private_config(tmp_path, plans), inspection_only=True)
    assert tuple(target.iterdir()) == ()
