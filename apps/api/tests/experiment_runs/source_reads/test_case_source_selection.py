"""Source-only preparation; these fixtures neither execute nor authorize a campaign."""

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from incident_state_test_data import initial_state

from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.contracts.procedure_check_codes import SOURCE_POLICY_UNAVAILABLE
from incident_platform.contracts.raw_evidence import (
    PROFILE_SOURCE_MISMATCH,
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.sop.location_models import RawCaseContextClaim
from incident_platform.sop.source_check_inputs import ScenarioEvidenceReader
from incident_platform.sop.source_profile import InstalledCaseSources, install_case_sources
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.json_bytes import incident_state_json_bytes

ROOT = Path(__file__).resolve().parents[5]
CASE = "smoke-in-corridor-complete-evidence"


def raw_input() -> tuple[ScenarioEvidenceReader, RawEvidenceScope]:
    key = RawSelectionKey(run_id="source-test", incident_id="source-incident",
                          selection_id="delivered", selection_policy_id="complete")
    reader = ScenarioEvidenceReader(key, ())
    return reader, bind_raw_evidence(key, reader)


def test_case_source_links_match_with_digital_twin_on_and_off() -> None:
    for case in load_comparison_cases(ROOT):
        on = load_case_sources(ROOT, case.case_id, DIGITAL_TWIN_ON)
        off = load_case_sources(ROOT, case.case_id, DIGITAL_TWIN_OFF)
        assert (on.scenario_id, on.scenario_input_id) == (case.scenario_id, case.scenario_input_id)
        assert on.sop == off.sop and on.sop_bytes == off.sop_bytes
        assert on.step_ids == off.step_ids and len(on.step_ids) == 8
        assert on.location_queries == off.location_queries
        assert on.available_queries and on.map_bytes
        assert off.available_queries == () and off.map_bytes is None


def test_dt_off_keeps_location_unknown_and_entire_sop_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("incident_platform.experiments.sources.case_sources.load_incident_state_json",
                        lambda *_: pytest.fail("raw source preparation must not read State"))
    monkeypatch.setattr("incident_platform.sop.location_evaluation.load_incident_state_json",
                        lambda *_: pytest.fail("raw source evaluation must not read State"))
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("raw source preparation must not construct State"))
    binding = load_case_sources(ROOT, CASE, DIGITAL_TWIN_OFF)
    evidence, scope = raw_input()
    prepared = binding.prepare_raw(evidence=evidence, scope=scope,
                                   new_context_id=lambda: pytest.fail("DT-off cannot retrieve"))
    assert prepared.contexts is None and prepared.queries == ()
    result = prepared.service.evaluate("raw-off", prepared.selection)
    assert tuple(step.step_id for step in result.steps) == binding.step_ids
    location = result.steps[1]
    assert location.applicability == SOP_APPLICABILITY_UNKNOWN
    assert all(fact.status == "unknown" and fact.value is None
               and fact.reason_code == SOURCE_POLICY_UNAVAILABLE for fact in location.requirements)
    assert not hasattr(result, "receipt_id")


def test_dt_setup_reads_only_the_selected_case_queries() -> None:
    binding = load_case_sources(ROOT, CASE, DIGITAL_TWIN_ON)
    evidence, scope = raw_input()
    prepared = binding.prepare_raw(evidence=evidence, scope=scope, new_context_id=lambda: "room_context")
    assert prepared.contexts is not None
    assert tuple(query.query for query in prepared.queries) == binding.location_queries
    context = prepared.contexts.retrieve(prepared.queries[0])
    reference = prepared.sources.save_raw_context(context)
    selection = prepared.selection.model_copy(update={
        "contexts": (RawCaseContextClaim(context=reference, query=prepared.queries[0].query),),
    })
    result = prepared.service.evaluate("raw-on", selection)
    assert tuple(step.step_id for step in result.steps) == binding.step_ids
    assert result.selection.contexts[0].context == reference


@pytest.mark.parametrize("mode", ["on", "off"])
def test_state_preparation_keeps_actual_basis_and_never_produces_receipts(mode: DigitalTwinCondition) -> None:
    binding = load_case_sources(ROOT, CASE, mode)
    state = initial_state()
    basis = bind_incident_state(state)
    prepared = binding.prepare_state(state=basis, state_bytes=incident_state_json_bytes(state),
                                     evidence={}, new_context_id=lambda: "state-context")
    assert prepared.selection.state == basis
    assert prepared.selection.step_ids == binding.step_ids
    assert (prepared.contexts is not None) == (mode == "on")
    assert tuple(query.to_graph_query() for query in prepared.queries) == binding.available_queries
    result = prepared.service.evaluate("state-source-only", prepared.selection)
    assert result.selection.state == basis
    assert not hasattr(result, "receipt_id")


def test_reconstructed_case_binding_cannot_install_another_cases_sources() -> None:
    binding = load_case_sources(ROOT, CASE, DIGITAL_TWIN_ON)
    evidence, scope = raw_input()
    forged = replace(binding, case_index=(binding.case_index + 1) % 8)
    with pytest.raises(RawSourceError) as rejected:
        forged.prepare_raw(evidence=evidence, scope=scope, new_context_id=lambda: "never")
    assert rejected.value.code == "CASE_SOURCE_MISMATCH"


@pytest.mark.parametrize("mode", [None, True, "ON", "disabled"])
def test_dt_mode_requires_an_explicit_supported_choice(mode: object) -> None:
    with pytest.raises(ValueError, match="explicitly on or off"):
        load_case_sources(ROOT, CASE, cast(DigitalTwinCondition, mode))


def test_case_outside_the_checked_set_is_rejected() -> None:
    with pytest.raises(RawSourceError) as rejected:
        load_case_sources(ROOT, "smoke-in-room-complete-evidence", DIGITAL_TWIN_ON)
    assert rejected.value.code == "SOURCE_CASE_MISMATCH"


def test_source_binding_checks_files_after_case_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.experiments.sources import case_catalog as case_catalog_module
    from incident_platform.experiments.sources import case_sources as case_sources_module

    install = case_sources_module.install_case_sources
    find_key = case_sources_module.find_case_key
    read_bytes = Path.read_bytes
    read_changed_source = False
    installations = 0

    def count_install(root: Path) -> InstalledCaseSources:
        nonlocal installations
        installations += 1
        return install(root)

    def change_after_selection(
        installed: InstalledCaseSources, case_id: str,
    ) -> case_catalog_module._CaseKey | None:
        nonlocal read_changed_source
        selected = find_key(installed, case_id)
        read_changed_source = True
        return selected

    def read(path: Path) -> bytes:
        raw = read_bytes(path)
        if read_changed_source and path == ROOT / "digital_twin/seed/campus_buildings.json":
            return raw + b"\n"
        return raw

    monkeypatch.setattr(case_sources_module, "install_case_sources", count_install)
    monkeypatch.setattr(case_sources_module, "find_case_key", change_after_selection)
    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(RawSourceError) as caught:
        load_case_sources(ROOT, CASE, DIGITAL_TWIN_ON)
    assert caught.value.code == PROFILE_SOURCE_MISMATCH
    assert installations == 1


def test_case_lookup_reuses_keys_until_source_bytes_change() -> None:
    from incident_platform.experiments.sources import case_catalog as case_catalog_module

    installed = install_case_sources(ROOT)
    choices = installed.selection.comparison_cases
    original = installed.scenario_bytes
    changed = (original[0] + b"\n", *original[1:])
    case_catalog_module._read_case_keys.cache_clear()
    try:
        expected = case_catalog_module.find_case_key(installed, CASE)
        assert expected is not None
        assert case_catalog_module.find_case_key(installed, CASE) == expected
        assert case_catalog_module._read_case_keys.cache_info().hits == 1
        updated = case_catalog_module._read_case_keys(choices, changed, installed.document.purpose)
        assert expected in updated
        assert case_catalog_module._read_case_keys.cache_info().misses == 2
        reordered = case_catalog_module._read_case_keys(choices[::-1], changed, installed.document.purpose)
        assert reordered == updated[::-1]
        assert case_catalog_module._read_case_keys.cache_info().misses == 3
        assert case_catalog_module._read_case_keys.cache_info().currsize == 1
    finally:
        case_catalog_module._read_case_keys.cache_clear()
