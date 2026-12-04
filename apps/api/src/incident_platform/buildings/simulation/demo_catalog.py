"""Select a checked building design and a schedule for a demo run."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, StrictStr, StringConstraints, model_validator

from incident_platform.buildings.design.components import AirHandler, DesignRecord
from incident_platform.buildings.design.scene import BuildingHash, BuildingScene, build_scene
from incident_platform.buildings.design.spec import (
    BuildingSpec,
    building_spec_hash,
    load_building_spec,
)
from incident_platform.buildings.reports.reading_map import ReadingMap, load_reading_map
from incident_platform.buildings.simulation.fire_smoke import VerticalSmokeRoute
from incident_platform.buildings.simulation.recording import (
    ProvisionedCase,
    RunSchedule,
    check_build,
    schedule_inputs,
)
from incident_platform.buildings.simulation.signal_map import SIGNAL_MAP_FILE, SignalMap
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import strict_json_loads


class CheckedFile(DesignRecord):
    path: Annotated[StrictStr, StringConstraints(min_length=1)]
    checksum: BuildingHash


class ReportTime(DesignRecord):
    observed_second: Annotated[StrictInt, Field(ge=0)]
    send_second: Annotated[StrictInt, Field(ge=0)]

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.send_second <= self.observed_second:
            raise ValueError("A report must be sent after its reading is saved.")
        return self


class AuthoredReport(ReportTime):
    source_id: StableId
    entity_ids: Annotated[tuple[StableId, ...], Field(min_length=1)]
    text: Annotated[StrictStr, StringConstraints(min_length=1)]

    @model_validator(mode="after")
    def check_entity_ids(self) -> Self:
        reject_duplicates(self.entity_ids)
        return self


class DemoScenario(DesignRecord):
    id: StableId
    name: Annotated[StrictStr, StringConstraints(min_length=1)]
    schedule: CheckedFile
    source_type: Literal["sensor"] | None = None
    reading_ids: tuple[StableId, ...] = ()
    report_times: tuple[ReportTime, ...] = ()
    focus_ids: tuple[StableId, ...] = ()
    authored_reports: tuple[AuthoredReport, ...] = ()

    @model_validator(mode="after")
    def check_ids_and_times(self) -> Self:
        if (bool(self.reading_ids) != bool(self.report_times)
            or bool(self.reading_ids) != (self.source_type == "sensor")):
            raise ValueError("Choose sensor readings, written reports, or both.")
        reject_duplicates(self.reading_ids)
        reject_duplicates(self.focus_ids)
        reject_duplicates(tuple(time.observed_second for time in self.report_times))
        return self


class DemoProfile(DesignRecord):
    id: StableId
    name: Annotated[StrictStr, StringConstraints(min_length=1)]
    design: CheckedFile
    scenarios: Annotated[tuple[DemoScenario, ...], Field(min_length=1)]
    smoke_routes: tuple[VerticalSmokeRoute, ...] = ()

    @model_validator(mode="after")
    def check_scenarios(self) -> Self:
        reject_duplicates(tuple(scenario.id for scenario in self.scenarios))
        return self


class DemoCatalogFile(DesignRecord):
    profiles: Annotated[tuple[DemoProfile, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_profiles(self) -> Self:
        reject_duplicates(tuple(profile.id for profile in self.profiles))
        return self


@dataclass(frozen=True, slots=True)
class SelectedDemo:
    profile: DemoProfile
    scenario: DemoScenario
    design_file: Path
    schedule_file: Path
    map_folder: Path
    scene_file: Path
    model_folder: Path
    signal_file: Path
    build_folder: Path
    provision_file: Path
    design: BuildingSpec
    schedule: RunSchedule
    scene: BuildingScene
    signals: SignalMap
    provision: ProvisionedCase
    reading_map: ReadingMap
    signal_checksum: str
    reading_points: dict[str, str]


class BuildingDemoCatalog:
    def __init__(self, catalog_file: Path) -> None:
        self._folder = catalog_file.resolve().parent
        self._data = DemoCatalogFile.model_validate(strict_json_loads(catalog_file.read_bytes()))
        self._profiles = {profile.id: profile for profile in self._data.profiles}
        self._designs: dict[str, tuple[Path, BuildingSpec]] = {}
        self._schedules: dict[tuple[str, str], tuple[Path, RunSchedule]] = {}
        for profile in self._data.profiles:
            design_file = self._checked_file(profile.design)
            design = load_building_spec(design_file.read_bytes())
            if design.building_id != profile.id:
                raise ValueError("The profile and building design have different IDs.")
            self._designs[profile.id] = (design_file, design)
            sensor_ids = {sensor.entity_id for sensor in design.sensors}
            entity_ids = {
                *(item.entity_id for item in (*design.floors, *design.spaces, *design.objects,
                                                *design.equipment, *design.sensors)),
                *(part.entity_id for item in design.equipment if isinstance(item, AirHandler)
                  for part in (item.fan, item.cooling_coil)),
            }
            for scenario in profile.scenarios:
                schedule_file = self._checked_file(scenario.schedule)
                schedule = RunSchedule.model_validate(strict_json_loads(schedule_file.read_bytes()))
                if not set(scenario.reading_ids) <= sensor_ids or not set(scenario.focus_ids) <= entity_ids:
                    raise ValueError("A scenario names a sensor or object outside its building.")
                if any(not set(report.entity_ids) <= entity_ids for report in scenario.authored_reports):
                    raise ValueError("A report names an object outside its building.")
                for time in (*scenario.report_times, *scenario.authored_reports):
                    if (
                        time.send_second >= schedule.duration_seconds
                        or time.observed_second % schedule.step_seconds
                        or time.send_second >= time.observed_second + schedule.step_seconds
                    ):
                        raise ValueError("A report needs a saved frame before the next simulation step.")
                self._schedules[profile.id, scenario.id] = (schedule_file, schedule)

    def _checked_file(self, ref: CheckedFile) -> Path:
        path = (self._folder / ref.path).resolve()
        if not path.is_relative_to(self._folder) or not path.is_file():
            raise ValueError("A catalog file must exist inside its catalog folder.")
        if hash_bytes(path.read_bytes()) != ref.checksum:
            raise ValueError(f"The catalog file changed: {ref.path}.")
        return path

    def list_profiles(self) -> list[dict[str, object]]:
        return [
            {
                "id": profile.id,
                "name": profile.name,
                "scenarios": [{"id": case.id, "name": case.name} for case in profile.scenarios],
            }
            for profile in self._data.profiles
        ]

    def select_building(self, profile_id: str, work_folder: Path) -> SelectedDemo:
        """Check a building's prepared assets without starting its simulator."""
        profile = self._profiles.get(profile_id)
        if profile is None or not profile.scenarios:
            raise ValueError("Choose a building profile from the catalog.")
        return self.select(profile_id, profile.scenarios[0].id, work_folder)

    def select(self, profile_id: str, scenario_id: str, work_folder: Path) -> SelectedDemo:
        profile = self._profiles.get(profile_id)
        if profile is None:
            raise ValueError("Choose a building profile from the catalog.")
        scenario = next((item for item in profile.scenarios if item.id == scenario_id), None)
        if scenario is None:
            raise ValueError("Choose a scenario for the selected building.")
        design_file, design = self._designs[profile.id]
        schedule_file, schedule = self._schedules[profile.id, scenario.id]
        self._checked_file(profile.design)
        self._checked_file(scenario.schedule)
        map_folder = work_folder / "map"
        scene_file = map_folder / "building_scene.json"
        model_folder = work_folder / "model"
        signal_file = model_folder / SIGNAL_MAP_FILE
        build_folder = work_folder / "build"
        provision_file = work_folder / "provision.json"
        scene = BuildingScene.model_validate(strict_json_loads(scene_file.read_bytes()))
        signal_data = signal_file.read_bytes()
        signals = SignalMap.model_validate(strict_json_loads(signal_data))
        provision = ProvisionedCase.model_validate(strict_json_loads(provision_file.read_bytes()))
        source = (design.building_id, design.design_revision, building_spec_hash(design))
        if (
            (scene.building_id, scene.design_revision, scene.building_hash) != source
            or (signals.building_id, signals.design_revision, signals.building_hash) != source
            or scene != build_scene(design, scene)
        ):
            raise ValueError("The building design, map scene and signals must match.")
        check_build(build_folder, signal_data, signals, provision)
        reading_map = load_reading_map(map_folder, design, scene, signals)
        schedule_inputs(schedule, signals)
        points = {item.entity_id: item.point for item in signals.measurements}
        if not set(scenario.reading_ids) <= points.keys():
            raise ValueError("A selected sensor has no simulator measurement.")
        return SelectedDemo(
            profile=profile, scenario=scenario, design_file=design_file, schedule_file=schedule_file,
            map_folder=map_folder, scene_file=scene_file, model_folder=model_folder,
            signal_file=signal_file, build_folder=build_folder, provision_file=provision_file,
            design=design, schedule=schedule, scene=scene, signals=signals, provision=provision,
            reading_map=reading_map, signal_checksum=hash_bytes(signal_data),
            reading_points={sensor_id: points[sensor_id] for sensor_id in scenario.reading_ids},
        )


def load_demo_catalog(catalog_file: Path) -> BuildingDemoCatalog:
    return BuildingDemoCatalog(catalog_file)
