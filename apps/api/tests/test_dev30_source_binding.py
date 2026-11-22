"""Source-only preparation; these fixtures neither execute nor authorize a campaign."""

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from state_fixtures import initial_state

from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
)
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import DtMode, bind_dev30_sources
from incident_platform.sop.development_owners import ReplayEvidenceOwner
from incident_platform.sop.location_models import RawContextClaimV2
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes

ROOT = Path(__file__).resolve().parents[3]
CASE = "fire-corridor-smoke-01.clean"


def raw_input() -> tuple[ReplayEvidenceOwner, RawEvidenceScope]:
    key = RawSelectionKey(run_id="source-test", incident_id="source-incident",
                          selection_id="delivered", selection_policy_id="complete", selection_policy_version="r1")
    owner = ReplayEvidenceOwner(key, ())
    return owner, bind_raw_evidence(key, owner)


def test_every_dev30_case_binds_exact_same_targets_in_both_dt_modes() -> None:
    for case in load_dev30_catalog(ROOT):
        on = bind_dev30_sources(ROOT, case.case_id, "on")
        off = bind_dev30_sources(ROOT, case.case_id, "off")
        assert (on.scenario_id, on.scenario_version) == (case.scenario_id, case.scenario_version)
        assert on.sop == off.sop and on.sop_bytes == off.sop_bytes
        assert on.step_ids == off.step_ids and len(on.step_ids) == 8
        assert on.location_queries == off.location_queries
        assert on.available_queries and on.snapshot_bytes
        assert off.available_queries == () and off.snapshot_bytes is None
        for binding in (on, off):
            with pytest.raises(RawSourceError) as rejected:
                binding.require_native_source_compatibility()
            assert rejected.value.code == "DEV30_NATIVE_SOURCE_V2_UNSUPPORTED"


def test_dt_off_keeps_location_unknown_and_entire_sop_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("incident_platform.experiments.dev30_source_binding.load_incident_state_json",
                        lambda *_: pytest.fail("raw source preparation must not read State"))
    monkeypatch.setattr("incident_platform.sop.location_services.load_incident_state_json",
                        lambda *_: pytest.fail("raw source evaluation must not read State"))
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("raw source preparation must not construct State"))
    binding = bind_dev30_sources(ROOT, CASE, "off")
    evidence, scope = raw_input()
    prepared = binding.prepare_raw(evidence=evidence, scope=scope,
                                   new_context_id=lambda: pytest.fail("DT-off cannot retrieve"))
    assert prepared.contexts is None and prepared.queries == ()
    result = prepared.service.evaluate("raw-off", prepared.selection)
    assert tuple(step.step_id for step in result.steps) == binding.step_ids
    location = result.steps[1]
    assert location.applicability == "unknown"
    assert all(fact.status == "unknown" and fact.value is None
               and fact.reason_code == "SOURCE_POLICY_UNAVAILABLE" for fact in location.requirements)
    assert not hasattr(result, "receipt_id")


def test_dt_on_prepares_only_case_queries_with_independent_context_owners() -> None:
    binding = bind_dev30_sources(ROOT, CASE, "on")
    evidence, scope = raw_input()
    prepared = binding.prepare_raw(evidence=evidence, scope=scope, new_context_id=lambda: "owned-context")
    assert prepared.contexts is not None
    assert tuple(query.query for query in prepared.queries) == binding.location_queries
    context = prepared.contexts.retrieve(prepared.queries[0])
    reference = prepared.sources.retain_raw(context)
    selection = prepared.selection.model_copy(update={
        "contexts": (RawContextClaimV2(context=reference, query=prepared.queries[0].query),),
    })
    result = prepared.service.evaluate("raw-on", selection)
    assert tuple(step.step_id for step in result.steps) == binding.step_ids
    assert result.selection.contexts[0].context == reference


@pytest.mark.parametrize("mode", ["on", "off"])
def test_state_preparation_preserves_actual_basis_and_never_produces_receipts(mode: DtMode) -> None:
    binding = bind_dev30_sources(ROOT, CASE, mode)
    state = initial_state()
    basis = bind_incident_state(state)
    prepared = binding.prepare_state(state=basis, state_bytes=canonical_incident_state_bytes(state),
                                     evidence={}, new_context_id=lambda: "state-context")
    assert prepared.selection.state == basis
    assert prepared.selection.step_ids == binding.step_ids
    assert (prepared.contexts is not None) == (mode == "on")
    assert tuple(query.to_graph_query() for query in prepared.queries) == binding.available_queries
    result = prepared.service.evaluate("state-source-only", prepared.selection)
    assert result.selection.state == basis
    assert not hasattr(result, "receipt_id")


def test_reconstructed_case_binding_cannot_install_another_cases_sources() -> None:
    binding = bind_dev30_sources(ROOT, CASE, "on")
    evidence, scope = raw_input()
    forged = replace(binding, case_index=(binding.case_index + 1) % 8)
    with pytest.raises(RawSourceError) as rejected:
        forged.prepare_raw(evidence=evidence, scope=scope, new_context_id=lambda: "never")
    assert rejected.value.code == "DEV30_BINDING_MISMATCH"


@pytest.mark.parametrize("mode", [None, True, "ON", "disabled"])
def test_dt_mode_requires_an_explicit_supported_choice(mode: object) -> None:
    with pytest.raises(ValueError, match="explicitly on or off"):
        bind_dev30_sources(ROOT, CASE, cast(DtMode, mode))


def test_case_outside_dev30_is_rejected() -> None:
    with pytest.raises(RawSourceError) as rejected:
        bind_dev30_sources(ROOT, "fire-smoke-room-01.clean", "on")
    assert rejected.value.code == "DEV30_CASE_MISMATCH"


def test_bound_source_rereads_original_bytes_after_catalog_build(monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.experiments import dev30_catalog, dev30_source_binding

    install = dev30_catalog.install_development_source_profile
    catalog = dev30_source_binding._catalog_from_installed_profile
    read_bytes = Path.read_bytes
    read_changed_source = False
    installations = 0

    def count_install(root: Path):
        nonlocal installations
        installations += 1
        return install(root)

    def build_then_change(installed):
        nonlocal read_changed_source
        cases = catalog(installed)
        read_changed_source = True
        return cases

    def read(path: Path) -> bytes:
        raw = read_bytes(path)
        if read_changed_source and path == ROOT / "digital_twin/seed/dev-campus/r1.json":
            return raw + b"\n"
        return raw

    monkeypatch.setattr(dev30_catalog, "install_development_source_profile", count_install)
    monkeypatch.setattr(dev30_source_binding, "_catalog_from_installed_profile", build_then_change)
    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(RawSourceError) as caught:
        bind_dev30_sources(ROOT, CASE, "on")
    assert caught.value.code == "PROFILE_SOURCE_MISMATCH"
    assert installations == 1
