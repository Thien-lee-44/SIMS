"""Freeze the reviewed DEV30 scheduling matrix without applying a scoring oracle."""

from collections import Counter
from pathlib import Path

import pytest

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.sop.development_profile import PROFILE_PATH

_REPO = Path(__file__).resolve().parents[3]
_CASE_IDS = (
    "fire-corridor-smoke-01.clean",
    "fire-multiarea-smoke-01.clean",
    "fire-panel-smoke-01.clean",
    "equipment-ahu-fan-fault-01.clean",
    "equipment-cooling-degradation-01.clean",
    "fire-multiarea-smoke-01.delayed",
    "fire-panel-smoke-01.delayed",
    "equipment-cooling-degradation-01.delayed",
    "equipment-coupled-power-cooling-01.delayed",
    "equipment-ups-power-01.delayed",
    "fire-panel-smoke-01.duplicate",
    "fire-smoke-room-01.duplicate",
    "fire-corridor-smoke-01.duplicate",
    "equipment-ahu-fan-fault-01.duplicate",
    "equipment-cooling-degradation-01.duplicate",
    "fire-corridor-smoke-01.stale_irrelevant",
    "fire-multiarea-smoke-01.stale_irrelevant",
    "equipment-cooling-degradation-01.stale_irrelevant",
    "equipment-coupled-power-cooling-01.stale_irrelevant",
    "equipment-ups-power-01.stale_irrelevant",
    "fire-multiarea-smoke-01.missing",
    "fire-panel-smoke-01.missing",
    "fire-smoke-room-01.missing",
    "equipment-ups-power-01.missing",
    "equipment-ahu-fan-fault-01.missing",
    "fire-smoke-room-01.conflicting",
    "fire-corridor-smoke-01.conflicting",
    "equipment-coupled-power-cooling-01.conflicting",
    "equipment-ups-power-01.conflicting",
    "equipment-ahu-fan-fault-01.conflicting",
)


def test_dev30_cases_keep_reviewed_order_and_native_chronology() -> None:
    cases = load_dev30_catalog(_REPO)
    assert tuple(case.case_id for case in cases) == _CASE_IDS
    assert Counter(case.family for case in cases) == {"fire_smoke": 15, "equipment_utility": 15}
    assert {case.scenario_id for case in cases if case.scenario_version == "r2"} == {
        "fire-smoke-room-01",
        "equipment-ahu-fan-fault-01",
    }
    for case in cases:
        chronology = [event.received_offset_ms for event in case.scenario.events]
        assert chronology == sorted(chronology) and chronology
        assert case.scenario.split == "development"
        assert case.case_id == f"{case.scenario_id}.{case.evidence_variant}"


def test_dev30_rejects_byte_drift_before_installing_any_source(tmp_path: Path) -> None:
    profile = tmp_path / PROFILE_PATH
    profile.parent.mkdir(parents=True)
    profile.write_bytes((_REPO / PROFILE_PATH).read_bytes() + b"\n")
    with pytest.raises(RawSourceError) as caught:
        load_dev30_catalog(tmp_path)
    assert caught.value.code == "DEV30_PROFILE_MISMATCH"
