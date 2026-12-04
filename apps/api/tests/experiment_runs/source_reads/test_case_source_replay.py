"""Check source reads for the cases selected for comparison."""

from dataclasses import replace
from pathlib import Path

import pytest

from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.contracts.raw_evidence import CASE_SOURCE_PROFILE_CHANGED, RawSourceError
from incident_platform.experiments.commands import check_case_sources as source_check
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.source_check import (
    check_case_source_reads,
    install_case_replay,
)
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.scheduler import REPLAY_COMPLETED, REPLAY_FAILED
from incident_platform.sop.source_check_report import (
    CaseCompatibility,
    SourceCheckResult,
    finding_signature,
)
from incident_platform.sop.source_profile import InstalledCaseSources

ROOT = Path(__file__).resolve().parents[5]


def _unavailable(
    scenario_id: str, version: str, variant: EvidenceVariant,
) -> CaseCompatibility:
    return CaseCompatibility(
        scenario_id=scenario_id,
        scenario_input_id=version,
        variant=variant,
        raw=SourceCheckResult(
            representation="raw",
            run_id="raw-test",
            ingestion_status=REPLAY_COMPLETED,
            outcomes=(),
            evidence_record_hashes=(),
            evaluation=None,
            failure_code="TEST_SOURCE_UNAVAILABLE",
        ),
        state=SourceCheckResult(
            representation="state",
            run_id="state-test",
            ingestion_status=REPLAY_FAILED,
            outcomes=(),
            evidence_record_hashes=(),
            evaluation=None,
            failure_code="TEST_INGESTION_FAILED",
        ),
        parity="unavailable",
    )


@pytest.mark.asyncio
async def test_source_check_runs_selected_cases_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = load_comparison_cases(ROOT)
    selected = tuple(
        (case.scenario_id, case.scenario_input_id, case.evidence_variant)
        for case in cases
    )
    calls: list[tuple[str, str, EvidenceVariant]] = []

    async def probe(
        installed: InstalledCaseSources,
        catalog: ValidatedCatalog,
        case_index: int,
        variant: EvidenceVariant,
    ) -> CaseCompatibility:
        case = installed.document.cases[case_index]
        assert catalog.find(case.scenario_id, case.scenario_input_id) is not None
        calls.append((case.scenario_id, case.scenario_input_id, variant))
        return _unavailable(case.scenario_id, case.scenario_input_id, variant)

    monkeypatch.setattr(source_check, "check_case_source_reads", probe)
    profile_hash, rows = await source_check.compare_case_sources(ROOT)
    assert profile_hash == install_case_replay(ROOT)[0].selection.profile.sha256
    assert len(rows) == len(set(selected)) == 30
    assert tuple(calls) == selected
    assert tuple((row.scenario_id, row.scenario_input_id, row.variant) for row in rows) == selected
    assert all(row.parity == "unavailable" for row in rows)
    assert all(row.state.failure_code == "TEST_INGESTION_FAILED" for row in rows)


@pytest.mark.asyncio
async def test_replay_rejects_profile_drift_after_catalog_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed, catalog = install_case_replay(ROOT)

    def switched(_: Path) -> tuple[InstalledCaseSources, ValidatedCatalog]:
        return replace(installed, original_profile_sha256="0" * 64), catalog

    monkeypatch.setattr(source_check, "install_case_replay", switched)
    with pytest.raises(RawSourceError) as rejection:
        await source_check.compare_case_sources(ROOT)
    assert rejection.value.code == CASE_SOURCE_PROFILE_CHANGED


@pytest.mark.asyncio
async def test_additional_case_uses_the_source_service_with_both_inputs() -> None:
    installed, catalog = install_case_replay(ROOT)
    case_index = next(
        i for i, case in enumerate(installed.document.cases)
        if case.scenario_id == "smoke_in_corridor"
    )
    row = await check_case_source_reads(installed, catalog, case_index, "clean")
    assert row.parity == "equal_findings"
    assert row.raw.representation == "raw"
    assert row.state.representation == "state"
    assert row.raw.ingestion_status == row.state.ingestion_status == REPLAY_COMPLETED
    assert row.raw.failure_code is None
    assert row.state.failure_code is None
    assert row.raw.evidence_record_hashes
    assert row.raw.evidence_record_hashes == row.state.evidence_record_hashes
    assert row.raw.evaluation is not None
    assert row.state.evaluation is not None
    assert finding_signature(row.raw) == finding_signature(row.state)
    assert len(row.raw.evaluation.steps) == 8
    # The profile does not supply operational permission or the remaining facts.
    assert all(step.applicability == SOP_APPLICABILITY_UNKNOWN for step in row.raw.evaluation.steps[2:])


def test_source_report_keeps_failure_rows_and_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "case-source-errors.txt"
    rows = (_unavailable("smoke_in_corridor", REPORTS_WITH_COPIES, "clean"),)
    profile_hash = "a" * 64
    source_check.write_source_check_report(output, profile_hash, rows)
    original = output.read_text(encoding="utf-8")
    assert "Check saved case reports and source links without calling a model." in original
    assert f"Source profile checksum: {profile_hash}" in original
    assert "equal_findings: 0" in original
    assert "unavailable: 1" in original
    assert "SOP step observations: 0 (0/1 available raw evaluations)" in original
    assert (
        "smoke_in_corridor\treports_with_copies\tclean\tunavailable\t"
        "TEST_SOURCE_UNAVAILABLE\tTEST_INGESTION_FAILED\tn/a\tn/a\tn/a\tn/a"
    ) in original
    with pytest.raises(FileExistsError):
        source_check.write_source_check_report(output, profile_hash, rows)
    assert output.read_text(encoding="utf-8") == original
