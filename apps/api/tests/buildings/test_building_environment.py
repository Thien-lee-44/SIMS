"""Check explicit building settings without calling a model or importing env code."""

import os
from pathlib import Path

import pytest

from incident_platform.buildings import __main__ as command
from incident_platform.common.environment import EnvironmentSettingsError, load_environment_file


def test_environment_keeps_literal_values_and_rejects_duplicates(tmp_path: Path) -> None:
    source = tmp_path / ".env"
    source.write_text('FIRST=selected\nSECOND=$FIRST\n', encoding="utf-8")
    assert load_environment_file(source) == {"FIRST": "selected", "SECOND": "$FIRST"}
    source.write_text('FIRST=one\nFIRST=two\n', encoding="utf-8")
    with pytest.raises(EnvironmentSettingsError, match="one assigned value"):
        load_environment_file(source)


def test_dotenv_module_name_cannot_run_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.buildings.simulation import demo_view

    source = tmp_path / ".env"
    source.write_text(
        "DATABASE_URL=postgresql+asyncpg://unused/unused\n"
        "BUILDING_ANALYSIS_SETUP=untrusted.module\nBUILDING_ANALYSIS_ENABLED=false\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(os, "environ", {})
    seen = []
    monkeypatch.setattr(demo_view, "serve_demo", lambda **values: seen.append(values))
    def reject_import(*args: object) -> None:
        pytest.fail("dotenv must not choose a Python module")
    monkeypatch.setattr(command, "_load_analysis_setup", reject_import)
    assert command.main([
        "serve-demo", "catalog.json", "models", "web",
        "--address", "http://127.0.0.1:5000", "--database-env", "DATABASE_URL",
        "--collect-every", "2", "--env-file", str(source),
    ]) == 0
    assert seen[0]["installation"] is None


def test_process_settings_take_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.buildings.simulation import demo_view

    source = tmp_path / ".env"
    source.write_text("DATABASE_URL=from-file\nBUILDING_ANALYSIS_ENABLED=false\n", encoding="utf-8")
    monkeypatch.setattr(os, "environ", {"DATABASE_URL": "from-process"})
    seen = []
    monkeypatch.setattr(demo_view, "serve_demo", lambda **values: seen.append(values))
    assert command.main([
        "serve-demo", "catalog.json", "models", "web",
        "--address", "http://127.0.0.1:5000", "--database-env", "DATABASE_URL",
        "--collect-every", "2", "--env-file", str(source),
    ]) == 0
    assert seen[0]["database_url"] == "from-process"


def test_procedure_tool_uses_one_resource_and_map_tool_accepts_building_resources() -> None:
    from pydantic import ValidationError

    from incident_platform.buildings.analysis.environment_setup import (
        BuildingLocationSelection,
        BuildingProcedureSelection,
        building_tool_registry,
    )
    from incident_platform.contracts.source_operations import (
        DIGITAL_TWIN_SOURCE_TOOL,
        SOP_CHECK_TOOL,
    )
    from incident_platform.tools.source_contracts import source_tool_definition

    registry = building_tool_registry()
    for name, input_type in (
        (DIGITAL_TWIN_SOURCE_TOOL, BuildingLocationSelection),
        (SOP_CHECK_TOOL, BuildingProcedureSelection),
    ):
        definition = registry.resolve(source_tool_definition(name, lambda: None).declaration)
        assert definition is not None and definition.input_type is input_type
    location = BuildingLocationSelection(resource_id="building_air_supply_training")
    assert location.resource_id == "building_air_supply_training"
    assert BuildingProcedureSelection(resource_id="building_procedure").resource_id == "building_procedure"
    with pytest.raises(ValidationError):
        BuildingLocationSelection(resource_id="not a resource id")
    with pytest.raises(ValidationError):
        BuildingProcedureSelection(resource_id=location.resource_id)


@pytest.mark.parametrize("configured, expected", [(None, 8192), ("16384", 16384)])
def test_output_budget_flows_from_environment_into_fixed_profile(monkeypatch, configured, expected):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from incident_platform.buildings.analysis import environment_setup
    from incident_platform.buildings.analysis.analysis_profile import build_analysis_profile
    from incident_platform.tools.source_settings import state_source_profile

    monkeypatch.setenv("BUILDING_ANALYSIS_MODEL", "installed-test-model")
    monkeypatch.setenv("BUILDING_ANALYSIS_SOURCE_PROFILE", "checked-catalog.json")
    if configured is None:
        monkeypatch.delenv("BUILDING_ANALYSIS_MAX_OUTPUT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("BUILDING_ANALYSIS_MAX_OUTPUT_TOKENS", configured)
    sources = SimpleNamespace(buildings={})
    seen = {}
    def setup(database_url, sources, model, *, max_output_tokens):
        seen["profile"] = build_analysis_profile(
            model, state_source_profile({}, {}), max_output_tokens=max_output_tokens,
        )
        return SimpleNamespace(
            check_sources=AsyncMock(), make_runner=Mock(), engine=Mock(),
            read_source_history=AsyncMock(),
        )
    monkeypatch.setattr(environment_setup, "load_analysis_sources", lambda _: sources)
    monkeypatch.setattr(environment_setup, "BuildingAnalysisSetup", setup)
    environment_setup.build_analysis_installation(database_url="unused-in-unit-test")
    assert seen["profile"].settings.max_output_tokens == expected
    assert seen["profile"].acceptance.assessor.settings["settings"]["max_output_tokens"] == expected


@pytest.mark.parametrize("configured", ["", "0", "-1", "1.5", "not-an-integer"])
def test_invalid_output_budget_fails_before_loading_sources(monkeypatch, configured):
    from incident_platform.buildings.analysis import environment_setup

    monkeypatch.setenv("BUILDING_ANALYSIS_MODEL", "installed-test-model")
    monkeypatch.setenv("BUILDING_ANALYSIS_SOURCE_PROFILE", "checked-catalog.json")
    monkeypatch.setenv("BUILDING_ANALYSIS_MAX_OUTPUT_TOKENS", configured)
    monkeypatch.setattr(environment_setup, "load_analysis_sources", lambda _: pytest.fail("must reject first"))
    with pytest.raises(ValueError, match="BUILDING_ANALYSIS_MAX_OUTPUT_TOKENS"):
        environment_setup.build_analysis_installation(database_url="unused-in-unit-test")


def test_verifier_supervision_covers_storage_without_extending_provider_deadline():
    from incident_platform.buildings.analysis.analysis_profile import build_analysis_profile
    from incident_platform.tools.source_settings import state_source_profile

    profile = build_analysis_profile("installed-test-model", state_source_profile({}, {}))
    assert profile.timeout_ms == profile.limits.max_timeout_ms == 120000
    assert profile.acceptance.assessor.settings["timeout_ms"] == 120000
    assert profile.acceptance.assessor_timeout_ms == 240000
    # The recorded failure spent about 93 s preparing a verifier request. The
    # supervisor must still allow its configured 120 s call and bounded storage.
    assert profile.acceptance.assessor_timeout_ms - 93000 >= profile.timeout_ms
