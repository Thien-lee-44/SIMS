"""Source replay covers DEV30 without making a model-quality claim."""

from dataclasses import replace
from pathlib import Path

import pytest

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments import dev30_replay
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.sop.development_profile import InstalledDevelopmentProfile
from incident_platform.sop.development_replay import (
    install_development_replay,
    replay_compatibility_case,
)
from incident_platform.sop.development_report import (
    CaseCompatibility,
    RepresentationDiagnostic,
    finding_signature,
)

ROOT = Path(__file__).resolve().parents[3]


def _unavailable(
    scenario_id: str, version: str, variant: EvidenceVariant,
) -> CaseCompatibility:
    return CaseCompatibility(
        scenario_id=scenario_id,
        scenario_version=version,
        variant=variant,
        raw=RepresentationDiagnostic(
            representation="raw",
            run_id="raw-test",
            ingestion_status="completed",
            outcomes=(),
            canonical_evidence_sha256=(),
            evaluation=None,
            failure_code="TEST_SOURCE_UNAVAILABLE",
        ),
        state=RepresentationDiagnostic(
            representation="state",
            run_id="state-test",
            ingestion_status="failed",
            outcomes=(),
            canonical_evidence_sha256=(),
            evaluation=None,
            failure_code="TEST_INGESTION_FAILED",
        ),
        parity="unavailable",
    )


@pytest.mark.asyncio
async def test_dev30_dispatches_every_selected_case_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = load_dev30_catalog(ROOT)
    selected = tuple(
        (case.scenario_id, case.scenario_version, case.evidence_variant)
        for case in cases
    )
    calls: list[tuple[str, str, EvidenceVariant]] = []

    async def probe(
        installed: InstalledDevelopmentProfile,
        catalog: ValidatedCatalog,
        case_index: int,
        variant: EvidenceVariant,
    ) -> CaseCompatibility:
        case = installed.document.cases[case_index]
        assert catalog.find(case.scenario_id, case.scenario_version) is not None
        calls.append((case.scenario_id, case.scenario_version, variant))
        return _unavailable(case.scenario_id, case.scenario_version, variant)

    monkeypatch.setattr(dev30_replay, "replay_compatibility_case", probe)
    rows = await dev30_replay.replay_dev30(ROOT)
    assert len(rows) == len(set(selected)) == 30
    assert tuple(calls) == selected
    assert tuple((row.scenario_id, row.scenario_version, row.variant) for row in rows) == selected
    assert all(row.parity == "unavailable" for row in rows)
    assert all(row.state.failure_code == "TEST_INGESTION_FAILED" for row in rows)


@pytest.mark.asyncio
async def test_replay_rejects_profile_drift_after_catalog_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed, catalog = install_development_replay(ROOT)

    def switched(_: Path) -> tuple[InstalledDevelopmentProfile, ValidatedCatalog]:
        return replace(installed, original_profile_sha256="0" * 64), catalog

    monkeypatch.setattr(dev30_replay, "install_development_replay", switched)
    with pytest.raises(RawSourceError) as rejection:
        await dev30_replay.replay_dev30(ROOT)
    assert rejection.value.code == "DEV30_PROFILE_MISMATCH"


@pytest.mark.asyncio
async def test_nonstock_dev30_case_uses_the_existing_source_service_in_both_forms() -> None:
    installed, catalog = install_development_replay(ROOT)
    case_index = next(
        i for i, case in enumerate(installed.document.cases)
        if case.scenario_id == "fire-corridor-smoke-01"
    )
    row = await replay_compatibility_case(installed, catalog, case_index, "clean")
    assert row.parity == "equal_findings"
    assert row.raw.representation == "raw"
    assert row.state.representation == "state"
    assert row.raw.ingestion_status == row.state.ingestion_status == "completed"
    assert row.raw.failure_code is None
    assert row.state.failure_code is None
    assert row.raw.canonical_evidence_sha256
    assert row.raw.canonical_evidence_sha256 == row.state.canonical_evidence_sha256
    assert row.raw.evaluation is not None
    assert row.state.evaluation is not None
    assert finding_signature(row.raw) == finding_signature(row.state)
    assert len(row.raw.evaluation.steps) == 8
    # The profile does not supply operational permission or the remaining facts.
    assert all(step.applicability == "unknown" for step in row.raw.evaluation.steps[2:])


def test_source_diagnostics_retains_failure_rows_and_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "dev30.txt"
    rows = (_unavailable("fire-corridor-smoke-01", "r1", "clean"),)
    dev30_replay.write_diagnostics(output, rows)
    original = output.read_text(encoding="utf-8")
    assert "no B1/B2/B3/B4 agent or model execution" in original
    assert "equal_findings: 0" in original
    assert "unavailable: 1" in original
    assert "SOP step observations: 0 (0/1 available raw evaluations)" in original
    assert (
        "fire-corridor-smoke-01\tr1\tclean\tunavailable\t"
        "TEST_SOURCE_UNAVAILABLE\tTEST_INGESTION_FAILED\tn/a\tn/a\tn/a\tn/a"
    ) in original
    with pytest.raises(FileExistsError):
        dev30_replay.write_diagnostics(output, rows)
    assert output.read_text(encoding="utf-8") == original
