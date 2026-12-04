"""Write checksums for the building files selected for analysis."""

import argparse
import os
from pathlib import Path

from incident_platform.buildings.analysis.analysis_sources import (
    BuildingAnalysisSources,
    check_analysis_sources,
    read_source_file,
)
from incident_platform.buildings.analysis.calibrated_readings import ReadingCalibration
from incident_platform.buildings.analysis.reading_reference import ReadingReferenceFiles
from incident_platform.buildings.design.spec import load_building_spec
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.files import write_new_file
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.strict_json import strict_json_loads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--procedure", required=True, type=Path)
    parser.add_argument("--building", nargs=2, action="append", required=True,
                        metavar=("DESIGN", "MAP"))
    parser.add_argument("--reading-model", type=Path, action="append", default=[])
    parser.add_argument("--reading-reference", type=Path, action="append", default=[])
    args = parser.parse_args()

    def checked(path: Path) -> dict[str, str]:
        path = path.resolve(strict=True)
        return {"path": os.path.relpath(path, args.output.resolve().parent), "checksum": hash_bytes(read_source_file(path))}

    reading_models: dict[str, list[dict[str, str]]] = {}
    for path in args.reading_model:
        model = ReadingCalibration.model_validate(strict_json_loads(read_source_file(path)))
        reading_models.setdefault(model.building_id, []).append(checked(path))

    reading_references: dict[str, list[dict[str, str]]] = {}
    for path in args.reading_reference:
        reference = ReadingReferenceFiles.model_validate(strict_json_loads(read_source_file(path)))
        reading_references.setdefault(reference.reference_run.source.building_id, []).append(checked(path))

    value = {
        "schema_id": "building_analysis_sources",
        "procedure": checked(args.procedure),
        "buildings": [
            {"design": checked(Path(design)), "map": checked(Path(graph)),
             "reading_models": reading_models.pop(load_building_spec(read_source_file(Path(design))).building_id, []),
             "reading_references": reading_references.pop(load_building_spec(read_source_file(Path(design))).building_id, [])}
            for design, graph in args.building
        ],
    }
    if reading_models or reading_references:
        parser.error("A reading model or reference refers to a building absent from this catalog.")
    check_analysis_sources(BuildingAnalysisSources.model_validate(value), args.output.resolve().parent)
    write_new_file(args.output, write_stable_json(value))
    print("The selected building sources and their checksums are ready.")


if __name__ == "__main__":
    main()
