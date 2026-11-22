"""Offline installation boundaries over actual frozen native8 plans; no services."""

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import pytest
from observed_native_fixtures import ROOT, observed_plan_pair
from pydantic import SecretStr, ValidationError

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.observed_native_records import ObservedNativePlan, exact
from incident_platform.experiments.observed_runtime_installation import (
    ObservedBatchAllocation,
    ObservedRuntimeConfig,
    _allocation,
    install_observed_campaign,
)
from incident_platform.experiments.observed_runtime_types import ObservedAttemptIds
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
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
        allocations.append(ObservedBatchAllocation(plan_sha256=sha256(exact(plan)).hexdigest(),
            max_attempts=attempts, max_model_calls=calls, max_reserved_output_tokens=tokens))
    return ObservedRuntimeConfig(schema_id="observed_runtime_installation", schema_version="1.0.0",
        owner_id="synthetic-runtime-owner", database_url_env="SYNTHETIC_DATABASE_URL", provider_key_env="SYNTHETIC_PROVIDER_KEY",
        allocations=tuple(allocations), max_total_attempts=sum(item.max_attempts for item in allocations),
        max_total_model_calls=sum(item.max_model_calls for item in allocations),
        max_total_reserved_output_tokens=sum(item.max_reserved_output_tokens for item in allocations))


def private_config(tmp_path: Path, plans: tuple[ObservedNativePlan, ...]) -> Path:
    path = tmp_path / "runtime.json"
    path.write_text(runtime_for(plans).model_dump_json(), encoding="utf-8")
    return path


class StoreDouble:
    async def close(self) -> None:
        pass


def install_private_doubles(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    read = []

    def private(name: str) -> SecretStr:
        read.append(name)
        assert name == "SYNTHETIC_DATABASE_URL", "inspection accessed a provider credential"
        return SecretStr("postgresql+asyncpg://synthetic.invalid/offline")

    monkeypatch.setattr("incident_platform.experiments.observed_runtime_installation._private_environment", private)
    monkeypatch.setattr("incident_platform.experiments.observed_runtime_installation.PostgresStore.from_url", lambda *_: StoreDouble())
    return read


async def test_inspection_never_creates_original_owners_or_reads_provider_credentials(tmp_path, monkeypatch, plans):
    reads = install_private_doubles(monkeypatch)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    installed = await install_observed_campaign(plan=plans[0], repository_root=ROOT, authority_directory=authority,
        bundle_directory=bundles, runtime_config=private_config(tmp_path, plans), inspection_only=True)
    config = plans[0].configs[0]
    ids = ObservedAttemptIds(config.config_id, "original-run", "reasoning-trace", "incident", "ingestion-trace",
                            "execution", None, None)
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


@pytest.mark.parametrize("baseline", ["B1", "B2", "B3", "B4"])
async def test_original_ingestion_checkpoint_uses_ingestion_trace_and_prestate_context(tmp_path, monkeypatch, plans, baseline):
    install_private_doubles(monkeypatch)
    installed = await install_observed_campaign(plan=plans[0], repository_root=ROOT, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", runtime_config=private_config(tmp_path, plans))
    config = next(config for config in plans[0].configs if config.configuration == baseline)
    ids = ObservedAttemptIds(config.config_id, "original-run", "reasoning-trace", "incident", "ingestion-trace",
                            "execution", None, "reference-b3" if baseline == "B4" else None)
    sources = installed.environment.sources_for(config, ids)

    class NoSubmission:
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            pytest.fail("installing an observer must not submit evidence")

    context = RunContext(run_id=ids.run_id, trace_id=ids.ingestion_trace_id, incident_id=ids.incident_id,
                         state_version=None, role=None)
    case = next(case for case in load_dev30_catalog(ROOT) if case.case_id == config.scenario.scenario_instance_id)
    observer = sources.ingestion_sink(context, case.scenario, NoSubmission())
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
    with pytest.raises(ValueError, match="allocated runtime reservation"):
        _allocation(plans[0], smaller)


def test_two_immutable_batches_cannot_exceed_shared_declared_quota(plans):
    document = runtime_for(plans).model_dump(mode="json")
    document["max_total_model_calls"] -= 1
    with pytest.raises(ValidationError, match="whole-campaign bound"):
        ObservedRuntimeConfig.model_validate(document)


def test_database_inspection_cannot_select_the_provider_credential_variable(plans):
    document = runtime_for(plans).model_dump(mode="json")
    document["database_url_env"] = document["provider_key_env"]
    with pytest.raises(ValidationError, match="distinct environment"):
        ObservedRuntimeConfig.model_validate(document)


async def test_symlink_authority_is_refused_before_private_environment_access(tmp_path, monkeypatch, plans):
    target = tmp_path / "actual"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr("incident_platform.experiments.observed_runtime_installation._private_environment",
                        lambda *_: pytest.fail("invalid paths must fail before private environment access"))
    with pytest.raises(ValueError, match="symbolic links"):
        await install_observed_campaign(plan=plans[0], repository_root=ROOT, authority_directory=alias / "authority",
            bundle_directory=tmp_path / "bundles", runtime_config=private_config(tmp_path, plans), inspection_only=True)
    assert tuple(target.iterdir()) == ()
