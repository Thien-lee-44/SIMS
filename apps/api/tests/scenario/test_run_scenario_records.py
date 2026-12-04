"""Check which case fields are saved in run records."""

import copy
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
import rfc8785

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
from incident_platform.experiments.storage import archive
from incident_platform.experiments.storage.archive import _ScenarioRecord, _wire
from incident_platform.output.full_model import FullRecord
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    load_scenario_base_json,
)
from incident_platform.scenario.model import BASE_REPORTS, ScenarioDefinition
from incident_platform.scenario.variants import generate_variant


class SavedScenario(_ScenarioRecord):
    scenario: ScenarioDefinition
    defaulted: str = "keep-default"
    unavailable: str | None = None


class NestedRetention(_ScenarioRecord):
    saved_scenarios: tuple[SavedScenario, ...]


def scenario():
    root = Path(__file__).resolve().parents[4]
    base = load_scenario_base_json((root / "scenarios/fire/smoke_in_corridor/reports_with_copies.json").read_bytes())
    return generate_variant(base, BASE_REPORTS).instance


def test_nested_scenario_roundtrip_keeps_absent_fields_and_ids():
    original = scenario()
    saved = NestedRetention(saved_scenarios=(SavedScenario(scenario=original),))
    document = strict_json_loads(_wire(saved))
    inner = document["saved_scenarios"][0]
    assert inner["defaulted"] == "keep-default"
    assert "unavailable" in inner and inner["unavailable"] is None
    assert inner["scenario"] == dump_scenario(original)
    assert "quality" not in inner["scenario"]["events"][0]["evidence_input"]
    restored = NestedRetention.model_validate(document)
    assert hash_event_sequence(restored.saved_scenarios[0].scenario) == hash_event_sequence(original)
    assert _wire(restored) == _wire(saved)
    assert NestedRetention.model_validate(saved) == saved


@pytest.mark.parametrize("as_model", [
    pytest.param(False, id="from-json"),
    pytest.param(True, id="from-model"),
])
def test_explicit_null_quality_is_rejected_instead_of_silently_removed(as_model):
    original = scenario()
    if as_model:
        evidence = original.events[0].evidence_input.model_copy(update={"quality": None})
        event = original.events[0].model_copy(update={"evidence_input": evidence})
        bad = original.model_copy(update={"events": (event, *original.events[1:])})
    else:
        bad = copy.deepcopy(dump_scenario(original))
        bad["events"][0]["evidence_input"]["quality"] = None
    with pytest.raises((ValueError, ScenarioValidationError)):
        SavedScenario.model_validate({"scenario": bad})


def test_unregistered_scenario_model_attributes_are_not_serialized_away():
    original = scenario()
    original.events[0].evidence_input.__dict__["unexpected"] = "reject"
    with pytest.raises(ValueError):
        SavedScenario(scenario=original)


def test_records_without_scenarios_keep_existing_bytes_including_unset_null():
    class OtherRecord(FullRecord):
        defaulted: str = "unchanged"
        unavailable: str | None = None

    value = OtherRecord()
    assert _wire(value) == rfc8785.dumps(value.model_dump(mode="json"))


async def test_saved_scenario_source_keeps_fields_absent(tmp_path, monkeypatch):
    """Isolate source-file emission; native plan/admission has separate integration tests."""
    class Config(FullRecord):
        config_id: str = "sample-source-record"

    class Manifest(FullRecord):
        pass

    config = Config()
    plan = SimpleNamespace(configs=(config,))
    monkeypatch.setattr(archive.ObservedNativePlan, "model_validate", lambda value: value)
    monkeypatch.setattr(archive, "check_run_settings_hashes", lambda value: None)
    monkeypatch.setattr(archive, "ObservedArchiveManifest", lambda **kwargs: Manifest())
    written_files = {}

    async def publish(
        directory: Path, files: Mapping[str, bytes], inspect: Callable[[Path], Awaitable[object]]
    ) -> None:
        written_files.update(files)

    monkeypatch.setattr(archive, "publish_inspected_files", publish)
    original = scenario()
    await archive.save_run(tmp_path / "bundle", plan=plan, attempts=(),
        source=lambda _: original, check_run_artifacts=None,
        export_id="sample-source-record", created_at="2026-01-01T00:00:00Z")
    raw = written_files["sources/sample-source-record.json"]
    assert raw == rfc8785.dumps(dump_scenario(original))
    restored = ScenarioDefinition.model_validate(strict_json_loads(raw))
    assert hash_event_sequence(restored) == hash_event_sequence(original)
