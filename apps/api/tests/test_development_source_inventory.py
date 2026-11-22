"""Inventory admission regressions against the unchanged retained compatibility packet."""

import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.sop.development_profile import install_development_source_profile
from incident_platform.sop.development_report import (
    check_owned_report_inventory,
    load_development_source_report,
)

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "experiments/dev8-source-profile-r1/source-compatibility.json"


@pytest.mark.parametrize("slots", [("raw",), ("state",), ("raw", "state")])
@pytest.mark.parametrize("change", ["omit", "duplicate", "order"])
def test_completed_inventory_must_match_selected_steps(slots: tuple[str, ...], change: str) -> None:
    doc = json.loads(REPORT.read_bytes())
    row = doc["rows"][0]
    for slot in slots:
        steps = row[slot]["evaluation"]["steps"]
        if change == "omit":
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
    with pytest.raises(ValidationError, match="evaluated step inventory"):
        load_development_source_report(json.dumps(doc))


@pytest.mark.parametrize("change", ["omit", "duplicate", "order"])
def test_requirement_inventory_is_unique_and_consistent(change: str) -> None:
    doc = json.loads(REPORT.read_bytes())
    for slot in ("raw", "state"):
        requirements = doc["rows"][0][slot]["evaluation"]["steps"][0]["requirements"]
        assert len(requirements) >= 2
        if change == "omit":
            requirements.pop()
        elif change == "duplicate":
            requirements[-1] = requirements[0]
        else:
            requirements.reverse()
    with pytest.raises(ValidationError, match="requirement"):
        load_development_source_report(json.dumps(doc))


def test_consistent_forged_requirements_need_independent_owned_source_check() -> None:
    doc = json.loads(REPORT.read_bytes())
    base = doc["rows"][0]["scenario_id"]
    for row in doc["rows"]:
        if row["scenario_id"] == base:
            for slot in ("raw", "state"):
                row[slot]["evaluation"]["steps"][0]["requirements"].pop()
    # No SOP requirement document lives in the wire profile; cross-row equality
    # alone is not source completeness or authority.
    forged = load_development_source_report(json.dumps(doc))
    with pytest.raises(RawSourceError, match="original owned SOP inventory"):
        check_owned_report_inventory(forged, install_development_source_profile(ROOT))


def test_original_report_and_explicit_unavailable_row_keep_their_meaning() -> None:
    installed = install_development_source_profile(ROOT)
    report = load_development_source_report(REPORT.read_bytes())
    check_owned_report_inventory(report, installed)
    doc = report.model_dump(mode="json")
    for slot in ("raw", "state"):
        evaluation = doc["rows"][0][slot]["evaluation"]
        if slot == "raw":
            for step in evaluation["steps"]:
                doc["applicability_counts"][step["applicability"]] -= 1
        doc["rows"][0][slot]["evaluation"] = None
        doc["rows"][0][slot]["failure_code"] = "SOURCE_UNAVAILABLE"
    doc["rows"][0]["parity"] = "unavailable"
    check_owned_report_inventory(load_development_source_report(json.dumps(doc)), installed)
    doc["original_profile_sha256"] = "0" * 64
    with pytest.raises(RawSourceError, match="owned installation"):
        check_owned_report_inventory(load_development_source_report(json.dumps(doc)), installed)
