"""Check test case source paths, file bytes and required SOP steps."""

import asyncio
import json
import shutil
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.raw_evidence import PROFILE_SOURCE_MISMATCH, RawSourceError
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.digital_twin.query_model import MapIdentity
from incident_platform.experiments.sources.source_check import (
    check_case_source_profile,
    install_case_replay,
)
from incident_platform.scenario.case_sets import AIR_HANDLER_FAN_FAULT, SMOKE_IN_ROOM
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.sop import source_profile
from incident_platform.sop.location_definition import (
    case_procedure_reference,
    load_case_source_procedure,
)
from incident_platform.sop.source_check_report import (
    CaseSourceReport,
    load_case_source_report,
)
from incident_platform.sop.source_profile import (
    SELECTED_SOURCES_PATH,
    case_source_path,
    install_case_sources,
    load_case_source_profile,
    reuse_case_source_checks,
)

ROOT = Path(__file__).resolve().parents[4]
PROFILE_PATH = json.loads((ROOT / SELECTED_SOURCES_PATH).read_bytes())["profile"]["path"]


@pytest.fixture(scope="module")
def report() -> CaseSourceReport:
    return asyncio.run(check_case_source_profile(ROOT))


@pytest.fixture
def case_folder(tmp_path: Path) -> Path:
    for name in ("scenarios", "sops", "digital_twin"):
        shutil.copytree(ROOT / name, tmp_path / name)
    destination = tmp_path / PROFILE_PATH
    destination.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / PROFILE_PATH, destination)
    shutil.copyfile(ROOT / SELECTED_SOURCES_PATH, tmp_path / SELECTED_SOURCES_PATH)
    return tmp_path


def write_profile(root: Path, doc: dict) -> None:
    raw = json.dumps(doc).encode()
    (root / PROFILE_PATH).write_bytes(raw)
    choice = root / SELECTED_SOURCES_PATH
    selection = json.loads(choice.read_bytes())
    selection["profile"]["sha256"] = sha256(raw).hexdigest()
    choice.write_text(json.dumps(selection))


def test_source_setup_hashes_one_graph_once_for_all_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    original_identity = source_profile.get_map_identity
    identities: list[MapIdentity] = []

    def count_identity(building_map: DigitalTwinMap) -> MapIdentity:
        identity = original_identity(building_map)
        identities.append(identity)
        return identity

    monkeypatch.setattr(source_profile, "get_map_identity", count_identity)
    installed = install_case_sources(ROOT)

    assert sum(len(case.location_queries) for case in installed.document.cases) > 1
    assert identities == [installed.document.map_ref]


def test_editing_a_returned_profile_cannot_change_later_reads() -> None:
    expected = load_case_source_profile((ROOT / PROFILE_PATH).read_bytes())
    with reuse_case_source_checks():
        first = install_case_sources(ROOT)
        first_case = first.document.cases[0]
        assert first.document == expected
        object.__setattr__(first_case.sop.artifact_hash, "value", "9" * 64)

        second = install_case_sources(ROOT)
        second_case = second.document.cases[0]
        assert second.document == expected and second_case.sop is not first_case.sop
        object.__setattr__(second_case.location_queries[0].query, "max_depth", 99)
        assert install_case_sources(ROOT).document == expected


@pytest.mark.parametrize("source_name", ["selection", "profile", "map", "scenario", "baseline", "sop"])
def test_reused_profile_rejects_changed_source_bytes(case_folder: Path, source_name: str) -> None:
    with reuse_case_source_checks():
        profile = install_case_sources(case_folder).document
        case = profile.cases[0]
        paths = {
            "selection": SELECTED_SOURCES_PATH,
            "profile": PROFILE_PATH,
            "map": profile.dt_file.path,
            "scenario": case.scenario_file.path,
            "baseline": case.baseline_sop_file.path,
            "sop": case.sop_file.path,
        }
        changed = case_source_path(case_folder, paths[source_name])
        changed.write_bytes(changed.read_bytes() + b"\n")

        with pytest.raises(RawSourceError) as error:
            install_case_sources(case_folder)
        assert error.value.code == PROFILE_SOURCE_MISMATCH


@pytest.mark.parametrize(
    ("move_outside", "code"),
    [(True, "PROFILE_PATH_ESCAPE"), (False, "PROFILE_PATH_LINK")],
    ids=["links outside the source folder", "links inside the source folder"],
)
def test_reused_profile_rejects_a_link_at_a_selected_path(
    case_folder: Path, move_outside: bool, code: str,
) -> None:
    with reuse_case_source_checks():
        profile = install_case_sources(case_folder).document
        source = case_source_path(case_folder, profile.cases[0].sop_file.path)
        assert source.is_relative_to(case_folder / "sops/sample_procedures")
        destination = (case_folder.parent if move_outside else case_folder) / "other_procedure.json"
        source.rename(destination)
        source.symlink_to(destination)

        with pytest.raises(RawSourceError) as error:
            install_case_sources(case_folder)
        assert error.value.code == code


def test_another_profile_checks_its_selected_source_files(tmp_path: Path) -> None:
    def write_data(path: str, data: dict) -> dict[str, str]:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(data).encode()
        destination.write_bytes(raw)
        return {"path": path, "sha256": sha256(raw).hexdigest()}

    profile = json.loads((ROOT / PROFILE_PATH).read_bytes())
    case = profile["cases"][0]
    scenario_path = case["scenario_file"]["path"]
    old_case_id, case_id = case["scenario_id"], "warehouse_fan_alarm"
    old_site, site = "bldg-a", "warehouse"

    def read_new_data(path: str) -> dict:
        return json.loads((ROOT / path).read_text().replace(old_case_id, case_id).replace(old_site, site))

    map_data = read_new_data(profile["dt_file"]["path"])
    map_data.update(map_id="warehouse_map", map_revision="aisles_and_vents")
    profile["dt_file"] = write_data("sources/maps/warehouse.json", map_data)
    current_map = load_dt_map_json((tmp_path / profile["dt_file"]["path"]).read_bytes())
    profile["map_ref"] = source_profile.get_map_identity(current_map).model_dump(mode="json")

    case = json.loads(json.dumps(case).replace(old_case_id, case_id).replace(old_site, site))
    case["unselected_alternative_step_ids"] = []
    scenario = read_new_data(scenario_path)
    scenario["scenario_input_id"] = "warehouse_reports"
    case["scenario_input_id"] = scenario["scenario_input_id"]
    case["scenario_file"] = write_data(
        f"scenarios/equipment/{case_id}/warehouse_reports.json", scenario,
    )
    baseline = read_new_data(case["baseline_sop_file"]["path"])
    baseline["sop_id"] = "warehouse_general_review"
    case["baseline_sop_file"] = write_data("sources/procedures/general_review.json", baseline)
    procedure = read_new_data(case["sop_file"]["path"])
    procedure["sop_id"] = "warehouse_fan_review"
    procedure["steps"] = [step for step in procedure["steps"] if step["step_id"] in case["step_ids"]]
    case["sop_file"] = write_data("sources/procedures/fan_review.json", procedure)
    procedure_bytes = (tmp_path / case["sop_file"]["path"]).read_bytes()
    case["sop"] = case_procedure_reference(load_case_source_procedure(procedure_bytes)).model_dump(
        mode="json",
    )
    for query in case["location_queries"]:
        query["query"]["map_ref"] = profile["map_ref"]
    profile["cases"] = [case]

    selected = write_data("sources/warehouse_case.json", profile)
    choices = {
        "profile": selected,
        "comparison_cases": [{"scenario_id": case_id, "evidence_variant": BASE_REPORTS,
                              "standard": True, "b4_check": True}],
    }
    write_data(SELECTED_SOURCES_PATH, choices)

    installed, catalog = install_case_replay(tmp_path)
    assert installed.original_profile_sha256 == selected["sha256"]
    assert installed.original_profile_sha256 != install_case_sources(ROOT).original_profile_sha256
    assert installed.document.cases[0].sop.sop_id == "warehouse_fan_review"
    assert installed.document.map_ref.map_id == "warehouse_map"
    assert [seed.base.scenario_id for seed in catalog] == [case_id]
    report = asyncio.run(check_case_source_profile(tmp_path))
    assert report.planned_cases == len(EVIDENCE_VARIANTS)
    assert all(row.parity == "equal_findings" for row in report.rows)

    selected["sha256"] = "0" * 64
    write_data(SELECTED_SOURCES_PATH, choices)
    with pytest.raises(RawSourceError, match="profile checksum differs"):
        install_case_sources(tmp_path)


def test_actual_complete_matrix_and_honest_unknowns(report: CaseSourceReport) -> None:
    assert len(report.rows) == 48
    assert all(r.parity == "equal_findings" for r in report.rows)
    assert report.applicability_counts == {SOP_APPLIES: 83, SOP_APPLICABILITY_UNKNOWN: 301, SOP_DOES_NOT_APPLY: 0}
    for row in report.rows:
        assert row.raw.evaluation is not None and row.state.evaluation is not None
        assert len(row.raw.evaluation.steps) == 8
        assert row.raw.evidence_record_hashes == row.state.evidence_record_hashes
        assert all(s.applicability == SOP_APPLICABILITY_UNKNOWN for s in row.raw.evaluation.steps[2:])
        assert row.raw.evaluation.steps[1].applicability == (
            SOP_APPLICABILITY_UNKNOWN if row.scenario_id == "smoke_in_several_areas" else SOP_APPLIES
        )
    assert load_case_source_report(report.model_dump_json()) == report


def test_intake_conflict_is_read_from_evidence_across_input_formats(
    report: CaseSourceReport,
) -> None:
    for row in report.rows:
        intake = row.raw.evaluation.steps[0]
        if row.scenario_id == SMOKE_IN_ROOM:
            expected = "unknown" if row.variant == "stale_irrelevant" else "applicable"
        elif row.scenario_id == AIR_HANDLER_FAN_FAULT:
            expected = "applicable"
        else:
            expected = "unknown" if row.variant == "conflicting" else "applicable"
        assert intake.applicability == expected
    stale = next(
        r
        for r in report.rows
        if r.scenario_id == SMOKE_IN_ROOM and r.variant == "stale_irrelevant"
    )
    assert stale.raw.evaluation.steps[0].requirements[1].status == "conflicted"


@pytest.mark.parametrize("field", ["variant", "expected_answer", "operator_granted", "model_output"])
def test_profile_has_no_post_outcome_selection_fields(field: str) -> None:
    doc = json.loads((ROOT / PROFILE_PATH).read_bytes())
    doc["cases"][0][field] = "forbidden"
    with pytest.raises(ValidationError):
        load_case_source_profile(json.dumps(doc))


@pytest.mark.parametrize("path", ["../secret", "/tmp/secret", "a\\b", "a/./b", ""])
def test_source_profile_rejects_unsafe_paths(path: str) -> None:
    doc = json.loads((ROOT / PROFILE_PATH).read_bytes())
    doc["cases"][0]["scenario_file"]["path"] = path
    with pytest.raises(ValidationError):
        load_case_source_profile(json.dumps(doc))


@pytest.mark.parametrize(
    "change",
    [
        "hash",
        "missing_downstream",
        "transition",
        "scope_prune",
        "scope_expand",
        "as_of",
        "query_map",
        "origin",
        "alternative",
        "scenario_path",
        "dt_path",
        "duplicate_query",
        "baseline",
    ],
)
def test_installation_rejects_forged_or_incomplete_manifest(case_folder: Path, change: str) -> None:
    doc = json.loads((case_folder / PROFILE_PATH).read_bytes())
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
    elif change == "query_map":
        case["location_queries"][0]["query"]["map_ref"]["map_id"] = "wrong_map"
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
        path = case_source_path(case_folder, case["sop_file"]["path"])
        sop = json.loads(path.read_bytes())
        sop["steps"][0]["transitions"][0]["target_step_id"] = sop["steps"][3]["step_id"]
        raw = json.dumps(sop).encode()
        path.write_bytes(raw)
        for c in doc["cases"]:
            if c["sop_file"]["path"] == case["sop_file"]["path"]:
                c["sop_file"]["sha256"] = sha256(raw).hexdigest()
                c["sop"] = case_procedure_reference(load_case_source_procedure(raw)).model_dump(mode="json")
    write_profile(case_folder, doc)
    with pytest.raises(RawSourceError) as failure:
        install_case_sources(case_folder)
    if change == "query_map":
        assert failure.value.code == "PROFILE_QUERY_MISMATCH"


def test_rehashed_sop_cannot_remove_downstream_questions(case_folder: Path) -> None:
    doc = json.loads((case_folder / PROFILE_PATH).read_bytes())
    case = doc["cases"][0]
    path = case_source_path(case_folder, case["sop_file"]["path"])
    sop = json.loads(path.read_bytes())
    sop["steps"][-1]["requirements"] = []
    sop["steps"][-1]["applicability"] = {"op": "literal", "value": True}
    raw = json.dumps(sop).encode()
    path.write_bytes(raw)
    for c in doc["cases"]:
        if c["sop_file"]["path"] == case["sop_file"]["path"]:
            c["sop_file"]["sha256"] = sha256(raw).hexdigest()
            c["sop"] = case_procedure_reference(load_case_source_procedure(raw)).model_dump(mode="json")
    write_profile(case_folder, doc)
    with pytest.raises(RawSourceError, match="steps must keep their meaning"):
        install_case_sources(case_folder)


@pytest.mark.parametrize("change", ["counts", "parity", "missing", "run", "digest", "selection"])
def test_report_cannot_lie_about_its_included_results(
    report: CaseSourceReport, change: str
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
        doc["rows"][0]["raw"]["evidence_record_hashes"][0] = "0" * 64
    else:
        doc["rows"][0]["raw"]["evaluation"]["selection"]["step_ids"][0] = "other"
    with pytest.raises(ValidationError):
        load_case_source_report(json.dumps(doc))


@pytest.mark.parametrize(
    "reader", [load_case_source_profile, load_case_source_report]
)
def test_source_readers_reject_nonobjects_and_old_fields(reader: object) -> None:
    with pytest.raises(RawSourceError):
        reader("[]")
    with pytest.raises(ValidationError):
        reader('{"schema_id":"case_source_profile","schema_version":"unexpected_format"}')


def test_check_report_marks_unavailable_row_without_claiming_a_match(
    report: CaseSourceReport,
) -> None:
    doc = report.model_dump(mode="json")
    original = doc["rows"][0]["raw"]["evaluation"]
    doc["rows"][0]["raw"]["evaluation"] = None
    doc["rows"][0]["raw"]["failure_code"] = "SOURCE_UNAVAILABLE"
    doc["rows"][0]["parity"] = "unavailable"
    for step in original["steps"]:
        doc["applicability_counts"][step["applicability"]] -= 1
    parsed = load_case_source_report(json.dumps(doc))
    assert len(parsed.rows) == 48 and parsed.rows[0].parity == "unavailable"
    assert sum(parsed.applicability_counts.values()) == 376
    assert (
        parsed.rows[0].raw.evidence_record_hashes == report.rows[0].raw.evidence_record_hashes
    )


@pytest.mark.parametrize("change", ["failure", "representation", "ingestion", "slot", "queries"])
def test_report_additional_shape_guards(report: CaseSourceReport, change: str) -> None:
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
        load_case_source_report(json.dumps(doc))


def test_cli_does_not_overwrite_an_existing_report(
    report: CaseSourceReport, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import incident_platform.experiments.sources.source_check as replay

    async def actual_report(root: Path) -> CaseSourceReport:
        return report

    monkeypatch.setattr(replay, "check_case_source_profile", actual_report)
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["replay", "--repository", str(ROOT), "--output", str(output)])
    replay.main()
    original = output.read_bytes()
    assert b"\r\n" not in original
    with pytest.raises(FileExistsError):
        replay.main()
    assert output.read_bytes() == original


def test_finding_parity_keeps_boolean_numeric_distinction(
    report: CaseSourceReport,
) -> None:
    from incident_platform.sop.source_check_report import finding_signature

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
