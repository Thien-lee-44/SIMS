"""Validate history and selected coverage: `<root> [--select <id>=<revision>]...`.

Prints a JSON report and exits 0 when every file is valid, 1 when any is invalid,
2 on usage errors and 3 when the catalog cannot be read (an operational failure,
reported by exception type only). Uncovered matrix cells are reported but are not
errors.
"""

import json
import sys
from pathlib import Path

from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    SeedCatalogError,
    coverage_matrix,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.development_release import select_development_release


def main(argv: list[str]) -> int:
    named_release = len(argv) == 3 and argv[1] == "--development-release"
    if (not argv or not Path(argv[0]).is_dir() or len(argv[1:]) % 2
            or (not named_release and (
                any(flag != "--select" for flag in argv[1::2])
                or any(value.count("=") != 1 or not all(value.split("=")) for value in argv[2::2])
            ))):
        print("usage: python -m incident_platform.scenario.validate <scenarios-directory> "
              "[--select <scenario-id>=<revision>]... | --development-release <release-id>",
              file=sys.stderr)
        return 2
    try:
        catalog = load_seed_catalog(Path(argv[0]))
    except SeedCatalogError as exc:
        print(_to_json({"valid": False, **exc.to_dict()}))
        return 1
    except OSError as exc:
        error = {"code": "CATALOG_IO_ERROR", "error_type": type(exc).__name__}
        print(_to_json({"valid": False, "error": error}))
        return 3
    try:
        if named_release:
            catalog = select_development_release(catalog, release_id=argv[2])
        elif len(argv) > 1:
            selections = [(value.split("=", 1)[0], value.split("=", 1)[1])
                          for value in argv[2::2]]
            catalog = select_catalog_release(catalog, selections)
        matrix = coverage_matrix(catalog)
    except ReleaseSelectionError as exc:
        print(_to_json({"valid": False, "error": exc.to_dict()}))
        return 1
    report = {
        "valid": True,
        "seeds": [seed.path for seed in catalog],
        "coverage": [
            {"family": family, "condition": condition, "instances": list(ids)}
            for (family, condition), ids in matrix.items()
        ],
        "uncovered_cells": [
            {"family": family, "condition": condition}
            for (family, condition), ids in matrix.items()
            if not ids
        ],
    }
    print(_to_json(report))
    return 0


def _to_json(report: dict[str, object]) -> str:
    # ASCII escapes keep the report printable on any console encoding (e.g. cp1252),
    # since messages and authored content may contain non-ASCII characters.
    return json.dumps(report, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
