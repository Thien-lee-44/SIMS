"""Check the procedure and building files selected by the operator."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingHash
from incident_platform.buildings.design.spec import (
    BuildingSpec,
    building_spec_hash,
    load_building_spec,
)
from incident_platform.buildings.design.static_map import BUILDING_MAP_FILE, build_static_artifacts
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.files import open_file_for_reading
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.digital_twin.query import get_map_identity
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import SopDefinition

_FILE_LIMIT = 4 * 1024 * 1024


def read_source_file(path: Path) -> bytes:
    with os.fdopen(open_file_for_reading(path), "rb") as stream:
        raw = stream.read(_FILE_LIMIT + 1)
    if len(raw) > _FILE_LIMIT:
        raise ValueError("The building source file is too large.")
    return raw


class SourceFile(DesignRecord):
    path: str
    checksum: BuildingHash

    def read(self, root: Path) -> bytes:
        raw = read_source_file(root / self.path)
        if hash_bytes(raw) != self.checksum:
            raise ValueError("The selected source file differs from its checked checksum.")
        return raw


class BuildingFiles(DesignRecord):
    design: SourceFile
    map: SourceFile
    reading_models: tuple[SourceFile, ...] = ()
    reading_references: tuple[SourceFile, ...] = ()


class BuildingAnalysisSources(DesignRecord):
    schema_id: Literal["building_analysis_sources"]
    procedure: SourceFile
    buildings: Annotated[tuple[BuildingFiles, ...], Field(min_length=1)]


@dataclass(frozen=True)
class CheckedBuilding:
    design: BuildingSpec
    map: DigitalTwinMap
    map_bytes: bytes
    reading_models: tuple[bytes, ...] = ()
    reading_references: tuple[tuple[bytes, Path], ...] = ()


@dataclass(frozen=True)
class CheckedSources:
    procedure: SopDefinition
    procedure_bytes: bytes
    buildings: dict[str, CheckedBuilding]

    def for_run(self, source: object) -> CheckedBuilding:
        from incident_platform.buildings.design.scene import BuildingSource

        selected = BuildingSource.model_validate(source)
        building = self.buildings.get(selected.building_id)
        if building is None or (
            selected.design_revision != building.design.design_revision
            or selected.building_hash != building_spec_hash(building.design)
            or selected.map_ref != get_map_identity(building.map)
        ):
            raise ValueError("The report does not match an installed building source.")
        return building


def load_analysis_sources(path: Path) -> CheckedSources:
    raw = read_source_file(path)
    profile = BuildingAnalysisSources.model_validate(strict_json_loads(raw))
    return check_analysis_sources(profile, path.parent)


def check_analysis_sources(profile: BuildingAnalysisSources, root: Path) -> CheckedSources:
    procedure_bytes = profile.procedure.read(root)
    procedure = load_sop_definition_json(procedure_bytes)
    buildings = {}
    for selected in profile.buildings:
        design = load_building_spec(selected.design.read(root))
        raw = selected.map.read(root)
        graph = load_dt_map_json(raw)
        expected = load_dt_map_json(
            build_static_artifacts(design, data_as_of=graph.data_as_of)[BUILDING_MAP_FILE]
        )
        if graph != expected or design.building_id in buildings:
            raise ValueError("The building map must match one distinct checked design.")
        buildings[design.building_id] = CheckedBuilding(
            design, graph, raw, tuple(model.read(root) for model in selected.reading_models),
            tuple((item.read(root), (root / item.path).parent) for item in selected.reading_references),
        )
    return CheckedSources(procedure, procedure_bytes, buildings)
