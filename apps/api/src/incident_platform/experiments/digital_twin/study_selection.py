"""Check the supplied case plan and keep its paired execution order."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from .common import JsonObject, load_json, sha256_file
from .dataset import check_input_files

CASE_FIELDS = {"case_id", "split", "group", "building_id", "layout_group", "room_count"}


def _checked_file(root: Path, setting: object, name: str) -> Path:
    if not isinstance(setting, dict):
        raise TypeError(f"{name} must give a relative path and SHA-256 checksum")
    relative, checksum = setting.get("path"), setting.get("sha256")
    if not isinstance(relative, str) or not isinstance(checksum, str):
        raise TypeError(f"{name} must give a relative path and SHA-256 checksum")
    root = root.resolve()
    path = (root / relative).resolve()
    if (
        Path(relative).is_absolute()
        or "\\" in relative
        or not path.is_relative_to(root)
        or not path.is_file()
        or sha256_file(path) != checksum
    ):
        raise ValueError(f"{name} file changed or is outside the workspace")
    return path


def _metadata(value: object) -> list[JsonObject]:
    if not isinstance(value, list):
        raise TypeError("Selected cases must be a list of case metadata")
    result: list[JsonObject] = []
    for row in value:
        if (
            not isinstance(row, dict)
            or set(row) != CASE_FIELDS
            or type(row["room_count"]) is not int
            or any(not isinstance(row[key], str) for key in CASE_FIELDS - {"room_count"})
        ):
            raise ValueError("Selected case metadata has invalid fields or types")
        result.append(row)
    return result


def _parts(manifest: JsonObject) -> tuple[list[JsonObject], list[JsonObject]]:
    primary = _metadata(manifest.get("cases"))
    supplemental = manifest.get("supplemental")
    if not isinstance(supplemental, dict):
        raise TypeError("Selection must include its supplemental case order")
    extras = _metadata(supplemental.get("cases"))
    if [row["case_id"] for row in primary] != manifest.get("case_ids") or [
        row["case_id"] for row in extras
    ] != supplemental.get("case_ids"):
        raise ValueError("Case metadata and planned case order differ")
    return primary, extras


def selected_cases(
    root: Path, config: JsonObject, cases: list[JsonObject]
) -> tuple[list[JsonObject], JsonObject | None]:
    """Check exact input files and public case metadata before selecting a set."""
    spec = config.get("selection")
    if spec is None:
        return cases, None
    path = _checked_file(root, spec, "Selection")
    checks_path = _checked_file(root, config.get("input_checks"), "Input checks")
    checks = check_input_files(root, checks_path)
    if not checks["ok"]:
        raise ValueError("Input files differ from the declared experiment data")
    manifest = load_json(path)
    if not isinstance(manifest, dict):
        raise TypeError("Selection must be an object")
    if (
        manifest.get("protocol") != "paired-context-48-one-pass"
        or type(config.get("repeats")) is not int
        or config["repeats"] != 1
        or config.get("order_seed") != manifest.get("seed")
        or config.get("methods") != manifest.get("methods")
    ):
        raise ValueError("Selection protocol, method order or execution seed changed")
    if checks["data_hash"] != manifest.get("original_data_hash"):
        raise ValueError("Selection refers to a different input and answer set")
    primary, extras = _parts(manifest)
    if len(primary) != 48 or len({row["case_id"] for row in primary}) != 48:
        raise ValueError("Primary set needs forty-eight distinct cases")
    cells = Counter((row["group"], row["room_count"], row["layout_group"]) for row in primary)
    buildings = Counter(row["building_id"] for row in primary)
    if (
        len(cells) != 48
        or set(cells.values()) != {1}
        or len(buildings) != 16
        or set(buildings.values()) != {3}
    ):
        raise ValueError("Primary case coverage changed")
    all_metadata = primary + extras
    planned_ids = {row["case_id"] for row in all_metadata}
    if len(all_metadata) != 240 or len(planned_ids) != 240:
        raise ValueError("Primary and supplemental cases must partition evaluation")
    by_id = {case["case_id"]: case for case in cases}
    if len(by_id) != len(cases) or set(by_id) != planned_ids:
        raise ValueError("Selected metadata must cover the complete evaluation input")
    for metadata in all_metadata:
        case = by_id[metadata["case_id"]]
        if case["split"] != "evaluation" or any(
            case.get(key) != value for key, value in metadata.items()
        ):
            raise ValueError("Selected metadata differs from the evaluation inputs")
    set_name = spec.get("set")
    if set_name not in {"all", "primary", "supplemental"}:
        raise ValueError("Unknown selection set")
    chosen = all_metadata if set_name == "all" else primary if set_name == "primary" else extras
    return [by_id[row["case_id"]] for row in chosen], manifest


def build_schedule(
    cases: list[JsonObject], methods: list[str], repeats: int, seed: int
) -> list[JsonObject]:
    """Keep six method entries together and use the supplied shuffle seed."""
    rng = random.Random(seed)
    ordered = sorted(cases, key=lambda case: case["case_id"])
    rng.shuffle(ordered)
    schedule: list[JsonObject] = []
    for repeat in range(repeats):
        for case in ordered:
            order = methods.copy()
            rng.shuffle(order)
            for method in order:
                schedule.append(
                    {
                        "slot_id": f"{case['case_id']}--{method}--{repeat}",
                        "case_id": case["case_id"],
                        "building_id": case["building_id"],
                        "group": case["group"],
                        "layout_group": case["layout_group"],
                        "split": case["split"],
                        "room_count": case.get("room_count"),
                        "method": method,
                        "repeat": repeat,
                    }
                )
    return schedule


def build_study_schedule(
    cases: list[JsonObject], config: JsonObject, manifest: JsonObject | None
) -> list[JsonObject]:
    """Join the original two schedules without reshuffling the combined case set."""
    methods, repeats, seed = config["methods"], config["repeats"], config["order_seed"]
    if manifest is None:
        return build_schedule(cases, methods, repeats, seed)
    primary, supplemental = _parts(manifest)
    by_id = {case["case_id"]: case for case in cases}
    set_name = config["selection"]["set"]
    if set_name not in {"all", "primary", "supplemental"}:
        raise ValueError("Unknown selection set")
    schedule: list[JsonObject] = []
    if set_name in {"all", "primary"}:
        schedule.extend(
            build_schedule([by_id[row["case_id"]] for row in primary], methods, repeats, seed)
        )
    if set_name in {"all", "supplemental"}:
        extras = build_schedule(
            [by_id[row["case_id"]] for row in supplemental], methods, repeats, seed
        )
        priority = {row["case_id"]: index for index, row in enumerate(supplemental)}
        extras.sort(key=lambda row: priority[row["case_id"]])
        schedule.extend(extras)
    return schedule
