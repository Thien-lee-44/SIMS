"""Compare every repeated case with the published report measurements."""

import csv
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from incident_platform.common.json_bytes import write_stable_json

from .files import Record, read_object, read_records, write_json
from .settings import BUDGETS, EPISODE_COUNT, WORLDS, DepthPolicy, Policy


def rounded_values(value: object) -> object:
    """Keep raw outputs separate from fingerprints rounded at twelve decimal places."""
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, Mapping):
        return {str(key): rounded_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded_values(item) for item in value]
    return value


def record_hash(row: Record, fields: list[str]) -> str:
    missing = set(fields) - row.keys()
    if missing:
        raise ValueError(f"Result fields are missing: {sorted(missing)}")
    data = {field: row[field] for field in fields}
    return sha256(write_stable_json(rounded_values(data))).hexdigest()


def check_generated_inputs(data: Path, reference: Path) -> dict[str, object]:
    expected = read_object(reference)
    checked = []
    for entry in expected["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("An input check path must stay inside the input folder.")
        path = data / relative
        raw = read_object(path) if entry["container"] == "object" else read_records(path)
        if isinstance(raw, dict):
            selected: object = {field: raw[field] for field in entry["fields"]}
        else:
            selected = [{field: row[field] for field in entry["fields"]} for row in raw]
        actual = sha256(write_stable_json(selected)).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"Generated scientific inputs differ: {relative}")
        checked.append(str(relative))
    return {"files_checked": len(checked), "all_match": True, "files": checked}


def compare_with_report(results: Path, reference: Path, output: Path) -> dict[str, object]:
    settings = read_object(reference / "report_reference.json")
    expected: dict[tuple[str, ...], str] = {}
    with (reference / "report_case_checks.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            identity = tuple(row[field] for field in settings["identity_fields"])
            if identity in expected:
                raise ValueError("The report reference repeats a case identity.")
            expected[identity] = row["sha256"]
    actual: dict[tuple[str, ...], str] = {}
    changed = []
    for folder, fields in settings["quality_fields"].items():
        paths = sorted((results / folder).glob("*.json"))
        if not paths:
            raise ValueError(f"No saved results found in {folder}.")
        for path in paths:
            for row in read_records(path):
                values = {**row, "result_kind": folder}
                if folder == "automatic":
                    values.update(budget="all_received", policy="all_received")
                identity = tuple(str(values[field]) for field in settings["identity_fields"])
                if identity in actual:
                    raise ValueError("The repeated run contains a duplicate case identity.")
                actual[identity] = record_hash(row, fields)
                if identity in expected and actual[identity] != expected[identity]:
                    changed.append(dict(zip(settings["identity_fields"], identity, strict=True)))
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    report: dict[str, object] = {
        "expected_records": len(expected),
        "actual_records": len(actual),
        "changed_records": len(changed),
        "missing_records": missing,
        "extra_records": extra,
        "changed_case_ids": changed,
        "all_quality_records_match": not changed and not missing and not extra,
        "timing_comparison": "CPU and elapsed process time are measured again, not compared for equality.",
        "numeric_fingerprints": "Numbers in fingerprints are rounded to twelve decimal places; saved results stay unrounded.",
        "claim_scope": "The report two-step policy and its research ranking comparisons, using current repository reading types.",
        "application_detector_measured": False,
    }
    write_json(output, report)
    return report


def compare_two_steps_with_report(
    results: Path, reference: Path, output: Path
) -> dict[str, object]:
    """Check the repeated two-step arm against every matching report record."""
    settings = read_object(reference / "report_reference.json")
    expected: dict[tuple[str, ...], str] = {}
    with (reference / "report_case_checks.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["result_kind"] != "rows" or row["policy"] != Policy.APPLEWORM:
                continue
            identity = tuple(row[field] for field in settings["identity_fields"])
            if identity in expected:
                raise ValueError("The report repeats a two-step identity.")
            expected[identity] = row["sha256"]
    actual: dict[tuple[str, ...], str] = {}
    changed = []
    for path in sorted((results / "rows").glob("*.json")):
        for row in read_records(path):
            if row["policy"] != DepthPolicy.TWO_STEPS:
                continue
            values = {**row, "result_kind": "rows", "policy": Policy.APPLEWORM}
            identity = tuple(str(values[field]) for field in settings["identity_fields"])
            if identity in actual:
                raise ValueError("The depth run repeats a two-step identity.")
            actual[identity] = record_hash(values, settings["quality_fields"]["rows"])
            if identity in expected and actual[identity] != expected[identity]:
                changed.append(dict(zip(settings["identity_fields"], identity, strict=True)))
    planned = EPISODE_COUNT * len(WORLDS) * len(BUDGETS)
    if len(expected) != planned:
        raise ValueError("The report check needs every two-step setting for each episode.")
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    report: dict[str, object] = {
        "expected_records": len(expected),
        "actual_records": len(actual),
        "changed_records": len(changed),
        "missing_records": missing,
        "extra_records": extra,
        "changed_case_ids": changed,
        "all_quality_records_match": not changed and not missing and not extra,
        "claim_scope": "Only the repeated two-step arm is checked against the report; one-step outcomes are new measurements.",
        "timing_comparison": "CPU and elapsed process time are measured again, not compared for equality.",
        "application_detector_measured": False,
    }
    write_json(output, report)
    return report
