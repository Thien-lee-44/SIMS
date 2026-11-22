"""Scenario omissions survive observed retention without changing other wires."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import rfc8785

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments import observed_native_archive as archive
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.observed_native_archive import _ScenarioRecord, _wire
from incident_platform.output.full_model import FullRecord
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    load_scenario_base_json,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.variants import generate_variant


class RetainedScenario(_ScenarioRecord):
    scenario: ScenarioDefinition
    defaulted: str = "keep-default"
    unavailable: str | None = None


class NestedRetention(_ScenarioRecord):
    pending: tuple[RetainedScenario, ...]


def scenario():
    root = Path(__file__).resolve().parents[3]
    base = load_scenario_base_json((root / "scenarios/fire/fire-corridor-smoke-01/r1.json").read_bytes())
    return generate_variant(base, "clean").instance


def test_nested_scenario_roundtrip_preserves_omissions_identity_and_other_defaults():
    original = scenario()
    retained = NestedRetention(pending=(RetainedScenario(scenario=original),))
    document = strict_json_loads(_wire(retained))
    inner = document["pending"][0]
    assert inner["defaulted"] == "keep-default"
    assert "unavailable" in inner and inner["unavailable"] is None
    assert inner["scenario"] == dump_scenario(original)
    assert "quality" not in inner["scenario"]["events"][0]["evidence_input"]
    restored = NestedRetention.model_validate(document)
    assert hash_event_sequence(restored.pending[0].scenario) == hash_event_sequence(original)
    assert _wire(restored) == _wire(retained)
    assert NestedRetention.model_validate(retained) == retained


@pytest.mark.parametrize("as_model", [False, True])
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
        RetainedScenario.model_validate({"scenario": bad})


def test_unregistered_scenario_model_attributes_are_not_serialized_away():
    original = scenario()
    original.events[0].evidence_input.__dict__["unexpected"] = "reject"
    with pytest.raises(ValueError):
        RetainedScenario(scenario=original)


def test_records_without_scenarios_keep_existing_bytes_including_unset_null():
    class OtherRecord(FullRecord):
        defaulted: str = "unchanged"
        unavailable: str | None = None

    value = OtherRecord()
    assert _wire(value) == rfc8785.dumps(value.model_dump(mode="json"))


async def test_standalone_source_file_uses_the_same_absence_preserving_wire(tmp_path, monkeypatch):
    """Isolate source-file emission; native plan/admission has separate integration tests."""
    class Config(FullRecord):
        config_id: str = "source-wire-fixture"

    class Manifest(FullRecord):
        pass

    config = Config()
    plan = SimpleNamespace(configs=(config,))
    monkeypatch.setattr(archive.ObservedNativePlan, "model_validate", lambda value: value)
    monkeypatch.setattr(archive, "require_frozen_config", lambda value: None)
    monkeypatch.setattr(archive, "ObservedArchiveManifest", lambda **kwargs: Manifest())
    captured = {}

    async def publish(directory, files, inspect):
        captured.update(files)

    monkeypatch.setattr(archive, "publish_inspected_files", publish)
    original = scenario()
    await archive.write_observed_archive(tmp_path / "bundle", plan=plan, attempts=(),
        source=lambda _: original, verify_owned_artifacts=None,
        export_id="source-wire-fixture", created_at="2026-01-01T00:00:00Z")
    raw = captured["sources/source-wire-fixture.json"]
    assert raw == rfc8785.dumps(dump_scenario(original))
    restored = ScenarioDefinition.model_validate(strict_json_loads(raw))
    assert hash_event_sequence(restored) == hash_event_sequence(original)
