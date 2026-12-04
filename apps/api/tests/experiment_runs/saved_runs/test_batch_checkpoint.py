"""Private scheduler boundaries; executor doubles are not campaign outcomes.

These tests author cancellation/reservation/restart checks without any model or
database. Actual source/call execution has separate integration tests.
"""

from datetime import UTC, datetime
from itertools import count
from json import dumps
from types import SimpleNamespace

import pytest
import rfc8785
from workflow_plan_setup import ROOT, observed_plan_pair, observed_template

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B1
from incident_platform.experiments.inputs import build_plan as plan_module
from incident_platform.experiments.inputs import settings as records_module
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import (
    ObservedNativePlan,
)
from incident_platform.experiments.runs.batches import (
    SavedCampaignReader,
)
from incident_platform.experiments.runs.run_dependencies import ObservedCampaignInstallation
from incident_platform.experiments.storage.batch_checkpoints import (
    observed_checkpoint_directory,
)


@pytest.fixture(scope="module")
def single_plan():
    full = observed_plan_pair()[0]
    config = next(value for value in full.configs if value.configuration == B1)
    return ObservedNativePlan.model_validate(full.model_copy(update={"configs": (config,)}))


def installation(plan):
    identities = count()

    async def no_attempt(_config, _attempt):
        pytest.fail("reservation-only tests have no completed native attempt")

    async def no_b4(_config, _head):
        pytest.fail("B1 cannot acquire B4 admission")

    async def close():
        return None

    # Only scheduling methods use this double. It cannot run actual ingestion.
    environment = SimpleNamespace(repository_root=ROOT, new_id=lambda: f"original-{next(identities)}",
                                  clock=lambda: datetime(2026, 11, 18, tzinfo=UTC))
    return ObservedCampaignInstallation(plan, environment, no_attempt, close)


def test_run_hash_cache_checks_changed_values_and_keeps_matching_hashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = plan_module.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_comparison_cases", lambda _root: (case,))
    plan = plan_module.build_observed_plans(ROOT, observed_template())[0]
    config = plan.configs[0]
    original = write_model_json(config)
    expected_config = records_module.hash_run_settings(config)
    expected_shared = records_module.hash_comparison_settings(config)
    document = config.model_dump(mode="json")
    document["config_hash"]["value"] = "0" * 64
    altered = dumps(document)
    original_dumps = rfc8785.dumps
    encodings = 0

    def counted(value: object) -> bytes:
        nonlocal encodings
        encodings += 1
        return original_dumps(value)

    monkeypatch.setattr(rfc8785, "dumps", counted)
    with records_module.reuse_run_hashes():
        reloaded = records_module.load_observed_config(original)
        assert write_model_json(reloaded) == original
        before = encodings
        assert records_module.hash_run_settings(reloaded) == expected_config
        assert records_module.hash_comparison_settings(reloaded) == expected_shared
        assert encodings == before
        with pytest.raises(ValueError, match="hash differs from checked effective values"):
            records_module.load_observed_config(altered)

    assert records_module.hash_run_settings(config) == expected_config
    assert encodings > before
    changed_condition = DIGITAL_TWIN_OFF if config.dt_condition == DIGITAL_TWIN_ON else DIGITAL_TWIN_ON
    other_condition = config.model_copy(update={"dt_condition": changed_condition})
    assert records_module.hash_run_settings(other_condition) != expected_config
    assert records_module.hash_comparison_settings(other_condition) != expected_shared

    other_run = config.model_copy(update={
        "config_id": "different-run-settings-id",
        "repetition_index": config.repetition_index + 1,
    })
    assert records_module.hash_run_settings(other_run) == expected_config
    assert records_module.hash_comparison_settings(other_run) == expected_shared


async def test_unstarted_inspection_creates_no_authority_or_bundle(tmp_path, single_plan):
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    reader = SavedCampaignReader(installation(single_plan), authority_directory=authority)
    assert await reader.inspect() is None
    assert not authority.exists() and not bundles.exists()


def test_original_plan_namespaces_are_distinct_from_sources_and_other_dt_batches(tmp_path):
    on, off = observed_plan_pair()
    assert observed_checkpoint_directory(tmp_path, on) != observed_checkpoint_directory(tmp_path, off)
    assert observed_checkpoint_directory(tmp_path, on).parent == tmp_path / "campaign-checkpoints"
