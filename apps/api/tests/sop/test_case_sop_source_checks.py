"""Check that a source report covers every required step and rule."""

import json
from collections import Counter
from pathlib import Path

import pytest
import test_case_source_settings
from pydantic import ValidationError

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.sop.source_check_report import (
    CaseSourceReport,
    check_report_requirements,
    load_case_source_report,
)
from incident_platform.sop.source_profile import install_case_sources

ROOT = Path(__file__).resolve().parents[4]
case_source_report = test_case_source_settings.report


@pytest.mark.parametrize("slots", [("raw",), ("state",), ("raw", "state")])
@pytest.mark.parametrize("change", ["missing", "duplicate", "order"])
def test_report_rejects_a_changed_step_list(slots: tuple[str, ...], change: str, case_source_report: CaseSourceReport) -> None:
    doc = case_source_report.model_dump(mode="json")
    row = doc["rows"][0]
    for slot in slots:
        steps = row[slot]["evaluation"]["steps"]
        if change == "missing":
            del steps[2:]
        elif change == "duplicate":
            steps[-1] = steps[0]
        else:
            steps[0], steps[1] = steps[1], steps[0]
    row["parity"] = "equal_findings" if len(slots) == 2 else "different_findings"
    counts = Counter(
        s["applicability"] for r in doc["rows"] for s in r["raw"]["evaluation"]["steps"]
    )
    doc["applicability_counts"] = {k: counts[k] for k in doc["applicability_counts"]}
    with pytest.raises(ValidationError, match="evaluated steps differ"):
        load_case_source_report(json.dumps(doc))


@pytest.mark.parametrize("change", ["missing", "duplicate", "order"])
def test_report_rejects_a_changed_requirement_list(change: str, case_source_report: CaseSourceReport) -> None:
    doc = case_source_report.model_dump(mode="json")
    for slot in ("raw", "state"):
        requirements = doc["rows"][0][slot]["evaluation"]["steps"][0]["requirements"]
        assert len(requirements) >= 2
        if change == "missing":
            requirements.pop()
        elif change == "duplicate":
            requirements[-1] = requirements[0]
        else:
            requirements.reverse()
    with pytest.raises(ValidationError, match="requirement"):
        load_case_source_report(json.dumps(doc))


def test_source_check_rejects_missing_requirements_in_a_consistent_report(case_source_report: CaseSourceReport) -> None:
    doc = case_source_report.model_dump(mode="json")
    base = doc["rows"][0]["scenario_id"]
    for row in doc["rows"]:
        if row["scenario_id"] == base:
            for slot in ("raw", "state"):
                row[slot]["evaluation"]["steps"][0]["requirements"].pop()
    # Each row tells the same story, so only the original procedure can show which row is missing.
    report = load_case_source_report(json.dumps(doc))
    with pytest.raises(RawSourceError, match="original SOP requirement list"):
        check_report_requirements(report, install_case_sources(ROOT))


def test_report_can_show_an_unavailable_source(case_source_report: CaseSourceReport) -> None:
    installed = install_case_sources(ROOT)
    report = load_case_source_report(case_source_report.model_dump_json())
    check_report_requirements(report, installed)
    doc = report.model_dump(mode="json")
    for slot in ("raw", "state"):
        evaluation = doc["rows"][0][slot]["evaluation"]
        if slot == "raw":
            for step in evaluation["steps"]:
                doc["applicability_counts"][step["applicability"]] -= 1
        doc["rows"][0][slot]["evaluation"] = None
        doc["rows"][0][slot]["failure_code"] = "SOURCE_UNAVAILABLE"
    doc["rows"][0]["parity"] = "unavailable"
    check_report_requirements(load_case_source_report(json.dumps(doc)), installed)
    doc["original_profile_sha256"] = "0" * 64
    with pytest.raises(RawSourceError, match="installed source settings"):
        check_report_requirements(load_case_source_report(json.dumps(doc)), installed)
