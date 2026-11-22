"""Source-byte ownership and DEV8 target completeness; no gold or inference access."""

import asyncio
import json
import shutil
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.digital_twin.model import DtSnapshot
from incident_platform.digital_twin.query_model import SnapshotIdentity
from incident_platform.sop import development_profile
from incident_platform.sop.development_profile import (
    PROFILE_PATH,
    install_development_source_profile,
    load_development_source_profile,
)
from incident_platform.sop.development_replay import validate_development_source_profile
from incident_platform.sop.development_report import (
    DevelopmentSourceReport,
    load_development_source_report,
)
from incident_platform.sop.location_definition import load_sop_definition_v2, sop_reference_v2

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def report() -> DevelopmentSourceReport:
    return asyncio.run(validate_development_source_profile(ROOT))


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    for name in ("scenarios", "sops", "digital_twin"):
        shutil.copytree(ROOT / name, tmp_path / name)
    destination = tmp_path / PROFILE_PATH
    destination.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / PROFILE_PATH, destination)
    return tmp_path


def write_profile(root: Path, doc: dict) -> None:
    (root / PROFILE_PATH).write_text(json.dumps(doc))


def test_installation_hashes_snapshot_once_for_all_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    original_identity = development_profile.snapshot_identity
    identities: list[SnapshotIdentity] = []

    def count_identity(snapshot: DtSnapshot) -> SnapshotIdentity:
        identity = original_identity(snapshot)
        identities.append(identity)
        return identity

    monkeypatch.setattr(development_profile, "snapshot_identity", count_identity)
    installed = install_development_source_profile(ROOT)

    assert sum(len(case.location_queries) for case in installed.document.cases) > 1
    assert identities == [installed.document.snapshot]


def test_actual_complete_matrix_and_honest_unknowns(report: DevelopmentSourceReport) -> None:
    assert len(report.rows) == 48
    assert all(r.parity == "equal_findings" for r in report.rows)
    assert report.applicability_counts == {"applicable": 83, "unknown": 301, "not_applicable": 0}
    for row in report.rows:
        assert row.raw.evaluation is not None and row.state.evaluation is not None
        assert len(row.raw.evaluation.steps) == 8
        assert row.raw.canonical_evidence_sha256 == row.state.canonical_evidence_sha256
        assert all(s.applicability == "unknown" for s in row.raw.evaluation.steps[2:])
        assert row.raw.evaluation.steps[1].applicability == (
            "unknown" if row.scenario_id == "fire-multiarea-smoke-01" else "applicable"
        )
    assert load_development_source_report(report.model_dump_json()) == report


def test_native_and_tagged_intake_disagreements_are_not_pilot_labels(
    report: DevelopmentSourceReport,
) -> None:
    for row in report.rows:
        intake = row.raw.evaluation.steps[0]
        if row.scenario_id == "fire-smoke-room-01":
            expected = "unknown" if row.variant == "stale_irrelevant" else "applicable"
        elif row.scenario_id == "equipment-ahu-fan-fault-01":
            expected = "applicable"
        else:
            expected = "unknown" if row.variant == "conflicting" else "applicable"
        assert intake.applicability == expected
    stale = next(
        r
        for r in report.rows
        if r.scenario_id == "fire-smoke-room-01" and r.variant == "stale_irrelevant"
    )
    assert stale.raw.evaluation.steps[0].requirements[1].status == "conflicted"


@pytest.mark.parametrize("field", ["variant", "gold", "operator_granted", "model_output"])
def test_profile_has_no_post_outcome_selection_fields(field: str) -> None:
    doc = json.loads((ROOT / PROFILE_PATH).read_bytes())
    doc["cases"][0][field] = "forbidden"
    with pytest.raises(ValidationError):
        load_development_source_profile(json.dumps(doc))


@pytest.mark.parametrize("path", ["../secret", "/tmp/secret", "a\\b", "a/./b", ""])
def test_unsafe_paths_rejected(path: str) -> None:
    doc = json.loads((ROOT / PROFILE_PATH).read_bytes())
    doc["cases"][0]["scenario_file"]["path"] = path
    with pytest.raises(ValidationError):
        load_development_source_profile(json.dumps(doc))


@pytest.mark.parametrize(
    "change",
    [
        "hash",
        "missing_downstream",
        "transition",
        "scope_prune",
        "scope_expand",
        "as_of",
        "query_snapshot",
        "origin",
        "alternative",
        "scenario_path",
        "dt_path",
        "duplicate_query",
        "baseline",
    ],
)
def test_installation_rejects_forged_or_incomplete_manifest(registry: Path, change: str) -> None:
    doc = json.loads((registry / PROFILE_PATH).read_bytes())
    case = doc["cases"][0]
    if change == "hash":
        case["scenario_file"]["sha256"] = "0" * 64
    elif change == "missing_downstream":
        case["step_ids"][-1] = "fake"
    elif change == "scope_prune":
        case["location_queries"][0]["permitted_relation_ids"] = []
    elif change == "scope_expand":
        case["location_queries"][0]["permitted_entity_ids"].append("unrelated")
    elif change == "as_of":
        case["location_queries"][0]["query"]["as_of"] = "2026-10-24T00:00:00Z"
    elif change == "query_snapshot":
        case["location_queries"][0]["query"]["snapshot"]["dt_snapshot_id"] = "wrong-snapshot"
    elif change == "origin":
        doc["replay_origin"] = "2026-10-24T00:00:00Z"
    elif change == "alternative":
        case["unselected_alternative_step_ids"][0] = "fake"
    elif change == "scenario_path":
        case["scenario_file"]["path"] = "scenarios/other.json"
    elif change == "dt_path":
        doc["dt_file"]["path"] = "digital_twin/other.json"
    elif change == "duplicate_query":
        case["location_queries"][1]["query"]["query_id"] = case["location_queries"][0]["query"][
            "query_id"
        ]
    elif change == "baseline":
        case["baseline_sop_file"]["sha256"] = "0" * 64
    else:
        path = registry / case["sop_file"]["path"]
        sop = json.loads(path.read_bytes())
        sop["steps"][0]["transitions"][0]["target_step_id"] = sop["steps"][3]["step_id"]
        raw = json.dumps(sop).encode()
        path.write_bytes(raw)
        for c in doc["cases"]:
            if c["sop_file"]["path"] == case["sop_file"]["path"]:
                c["sop_file"]["sha256"] = sha256(raw).hexdigest()
                c["sop"] = sop_reference_v2(load_sop_definition_v2(raw)).model_dump(mode="json")
    write_profile(registry, doc)
    with pytest.raises(RawSourceError) as failure:
        install_development_source_profile(registry)
    if change == "query_snapshot":
        assert failure.value.code == "PROFILE_QUERY_MISMATCH"


def test_rehashed_sop_cannot_remove_downstream_questions(registry: Path) -> None:
    doc = json.loads((registry / PROFILE_PATH).read_bytes())
    case = doc["cases"][0]
    path = registry / case["sop_file"]["path"]
    sop = json.loads(path.read_bytes())
    sop["steps"][-1]["requirements"] = []
    sop["steps"][-1]["applicability"] = {"op": "literal", "value": True}
    raw = json.dumps(sop).encode()
    path.write_bytes(raw)
    for c in doc["cases"]:
        if c["sop_file"]["path"] == case["sop_file"]["path"]:
            c["sop_file"]["sha256"] = sha256(raw).hexdigest()
            c["sop"] = sop_reference_v2(load_sop_definition_v2(raw)).model_dump(mode="json")
    write_profile(registry, doc)
    with pytest.raises(RawSourceError, match="baseline meaning"):
        install_development_source_profile(registry)


@pytest.mark.parametrize("change", ["counts", "parity", "missing", "run", "digest", "selection"])
def test_report_cannot_lie_about_its_included_results(
    report: DevelopmentSourceReport, change: str
) -> None:
    doc = report.model_dump(mode="json")
    if change == "counts":
        doc["applicability_counts"]["unknown"] = 0
    elif change == "parity":
        doc["rows"][0]["parity"] = "different_findings"
    elif change == "missing":
        doc["rows"].pop()
    elif change == "run":
        doc["rows"][0]["raw"]["run_id"] = "other"
    elif change == "digest":
        doc["rows"][0]["raw"]["canonical_evidence_sha256"][0] = "0" * 64
    else:
        doc["rows"][0]["raw"]["evaluation"]["selection"]["step_ids"][0] = "other"
    with pytest.raises(ValidationError):
        load_development_source_report(json.dumps(doc))


@pytest.mark.parametrize(
    "reader", [load_development_source_profile, load_development_source_report]
)
def test_exact_readers_refuse_nonobjects_and_unknown_versions(reader: object) -> None:
    from incident_platform.contracts.envelope import EnvelopeError

    with pytest.raises(RawSourceError):
        reader("[]")
    with pytest.raises(EnvelopeError):
        reader('{"schema_id":"dev_source_profile","schema_version":"9.0.0"}')


def test_diagnostic_preserves_unavailable_row_without_false_parity(
    report: DevelopmentSourceReport,
) -> None:
    doc = report.model_dump(mode="json")
    original = doc["rows"][0]["raw"]["evaluation"]
    doc["rows"][0]["raw"]["evaluation"] = None
    doc["rows"][0]["raw"]["failure_code"] = "SOURCE_UNAVAILABLE"
    doc["rows"][0]["parity"] = "unavailable"
    for step in original["steps"]:
        doc["applicability_counts"][step["applicability"]] -= 1
    parsed = load_development_source_report(json.dumps(doc))
    assert len(parsed.rows) == 48 and parsed.rows[0].parity == "unavailable"
    assert sum(parsed.applicability_counts.values()) == 376
    assert (
        parsed.rows[0].raw.canonical_evidence_sha256 == report.rows[0].raw.canonical_evidence_sha256
    )


@pytest.mark.parametrize("change", ["failure", "representation", "ingestion", "slot", "queries"])
def test_report_additional_shape_guards(report: DevelopmentSourceReport, change: str) -> None:
    doc = report.model_dump(mode="json")
    raw = doc["rows"][0]["raw"]
    if change == "failure":
        raw["failure_code"] = "failed-but-assessment-present"
    elif change == "representation":
        raw["representation"] = "state"
    elif change == "ingestion":
        raw["ingestion_status"] = "failed"
    elif change == "slot":
        doc["rows"][0]["raw"] = doc["rows"][0]["state"]
    else:
        raw["evaluation"]["selection"]["contexts"][0]["query"]["max_nodes"] = 15
    with pytest.raises(ValidationError):
        load_development_source_report(json.dumps(doc))


def test_cli_does_not_overwrite_an_existing_report(
    report: DevelopmentSourceReport, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import incident_platform.sop.development_replay as replay

    async def actual_report(root: Path) -> DevelopmentSourceReport:
        return report

    monkeypatch.setattr(replay, "validate_development_source_profile", actual_report)
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["replay", "--repository", str(ROOT), "--output", str(output)])
    replay.main()
    original = output.read_bytes()
    assert b"\r\n" not in original
    with pytest.raises(FileExistsError):
        replay.main()
    assert output.read_bytes() == original


def test_finding_parity_preserves_boolean_numeric_distinction(
    report: DevelopmentSourceReport,
) -> None:
    from incident_platform.sop.development_report import finding_signature

    original = report.rows[0].raw
    boolean_document = original.model_dump(mode="json")
    numeric_document = original.model_dump(mode="json")
    boolean_document["evaluation"]["steps"][0]["requirements"][0]["value"] = True
    numeric_document["evaluation"]["steps"][0]["requirements"][0]["value"] = 1
    boolean = type(original).model_validate(boolean_document)
    # The wire rejects numbers. A deliberate post-validation mutation probe also
    # verifies the pure parity signature never uses Python's true == 1 equality.
    with pytest.raises(ValidationError):
        type(original).model_validate(numeric_document)
    numeric = boolean.model_copy(deep=True)
    object.__setattr__(numeric.evaluation.steps[0].requirements[0], "value", 1)
    assert finding_signature(boolean) != finding_signature(numeric)
