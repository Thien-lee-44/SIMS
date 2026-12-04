"""Load test case sources and check their paths and contents."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.errors import NOT_AN_OBJECT
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.raw_evidence import (
    CASE_SOURCE_PROFILE_CHANGED,
    PROFILE_SOURCE_MISMATCH,
    Digest,
    RawRecord,
    RawSourceError,
    raw_documents_equal,
    raw_record_json_bytes,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.digital_twin.query import get_map_identity
from incident_platform.digital_twin.query_model import GraphQuery, MapIdentity
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import SAMPLE_CASE_GROUP, EvidenceVariant
from incident_platform.scenario.variants import ScenarioWithCopyRule
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import SopDefinition
from incident_platform.sop.location_definition import (
    CaseProcedureRef,
    CaseSourceProcedure,
    DtLocationSourceSpec,
    case_procedure_reference,
    load_case_source_procedure,
)

SELECTED_SOURCES_PATH = "run_data/source_profiles/selected_sources.json"
SourceProfilePurpose = Literal["research_comparison", "source_check"]
RESEARCH_COMPARISON: Final[SourceProfilePurpose] = "research_comparison"
SOURCE_CHECK: Final[SourceProfilePurpose] = "source_check"
Ids = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class CheckedSourceFile(RawRecord):
    path: str
    sha256: Digest

    @model_validator(mode="after")
    def _path(self) -> Self:
        path = PurePosixPath(self.path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in self.path
            or (not path.parts or path.as_posix() != self.path)
        ):
            raise ValueError("Use the file path relative to the case folder.")
        return self


class ComparisonCaseSelection(RawRecord):
    scenario_id: StableId
    evidence_variant: EvidenceVariant
    standard: StrictBool
    b4_check: StrictBool


class ModelToolCase(RawRecord):
    scenario_id: StableId
    target_entity_id: StableId


class SelectedCaseSources(RawRecord):
    """Source files chosen by the operator's installation settings."""

    profile: CheckedSourceFile
    comparison_cases: Annotated[tuple[ComparisonCaseSelection, ...], Field(min_length=1)]
    fixed_role_case: StableId | None = None
    model_tool_cases: tuple[ModelToolCase, ...] = ()


class ProfileLocationQuery(RawRecord):
    query: GraphQuery
    permitted_entity_ids: Ids
    permitted_relation_ids: Ids
    permitted_attribute_ids: Annotated[tuple[StableId, ...], Field(max_length=0)]


class CaseSourceSteps(RawRecord):
    scenario_id: StableId
    scenario_input_id: StableId
    scenario_file: CheckedSourceFile
    sop_file: CheckedSourceFile
    baseline_sop_file: CheckedSourceFile
    sop: CaseProcedureRef
    step_ids: Annotated[Ids, Field(min_length=3)]
    unselected_alternative_step_ids: Ids
    location_queries: Annotated[tuple[ProfileLocationQuery, ...], Field(min_length=1, max_length=6)]


class CaseSourceProfile(RawRecord):
    schema_id: Literal["case_source_profile"]
    purpose: SourceProfilePurpose = RESEARCH_COMPARISON
    replay_origin: UtcTimestamp
    dt_file: CheckedSourceFile
    map_ref: MapIdentity
    cases: Annotated[tuple[CaseSourceSteps, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({c.scenario_id for c in self.cases}) != len(self.cases):
            raise ValueError("Each base case must have one source entry.")
        return self


def load_case_source_profile(raw: str | bytes) -> CaseSourceProfile:
    doc = strict_json_loads(raw)
    if not isinstance(doc, Mapping):
        raise RawSourceError(NOT_AN_OBJECT, "profile must be an object")
    return CaseSourceProfile.model_validate(doc)


def case_source_path(root: Path, relative: str) -> Path:
    """Find the profile's file within the case folder."""
    root = root.resolve()
    requested = root / relative
    path = requested.resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise RawSourceError("PROFILE_PATH_ESCAPE", "The source is outside the case folder.")
    if path != requested:
        raise RawSourceError("PROFILE_PATH_LINK", "Use a source path without links.")
    return path


def _read_checked_source_file(root: Path, file_reference: CheckedSourceFile) -> bytes:
    path = case_source_path(root, file_reference.path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise RawSourceError(PROFILE_SOURCE_MISMATCH, "A source file is missing.") from error
    if hash_bytes(raw) != file_reference.sha256:
        raise RawSourceError(PROFILE_SOURCE_MISMATCH, "The source file has changed.")
    return raw


def location_scope(building_map: DigitalTwinMap, target: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Find every possible location and the places that contain it."""
    entities = {target}
    relations = {}
    for relation in building_map.relations:
        if relation.kind == "located_in" and relation.from_entity_id == target:
            entities.add(relation.to_entity_id)
            relations[relation.relation_id] = relation
    while True:
        prior = len(entities)
        for relation in building_map.relations:
            if relation.kind == "contains" and relation.to_entity_id in entities:
                entities.add(relation.from_entity_id)
                relations[relation.relation_id] = relation
        if len(entities) == prior:
            break
    return tuple(sorted(entities)), tuple(sorted(relations))


def _check_case_steps_and_queries(
    case: CaseSourceSteps,
    sop: CaseSourceProcedure,
    building_map: DigitalTwinMap,
    installed_map_identity: MapIdentity,
    baseline: SopDefinition,
) -> None:
    # The first two steps cover intake and location. Later steps follow the general SOP.
    later_steps = baseline.steps[2:]
    steps = {step.step_id: step for step in sop.steps}
    if not later_steps or any(
        step.step_id not in steps
        or raw_record_json_bytes(step) != raw_record_json_bytes(steps[step.step_id])
        for step in later_steps
    ):
        raise RawSourceError(
            "PROFILE_LATER_STEPS_MISMATCH",
            "The later steps must keep their meaning from the general procedure.",
        )
    if len({q.query.query_id for q in case.location_queries}) != len(case.location_queries):
        raise RawSourceError("PROFILE_QUERY_MISMATCH", "Each location query needs a unique ID.")
    expected = (
        f"intake_{case.scenario_id}",
        f"location_{case.scenario_id}",
        *(step.step_id for step in later_steps),
    )
    if (
        case.step_ids != expected
        or not set(expected).issubset(steps)
        or set(case.unselected_alternative_step_ids) != set(steps) - set(expected)
    ):
        raise RawSourceError(
            "PROFILE_STEPS_MISMATCH", "Choose the intake and location steps and all later steps."
        )
    for index, step_id in enumerate(expected):
        targets = tuple(change.target_step_id for change in steps[step_id].transitions)
        if targets != expected[index + 1:index + 2]:
            raise RawSourceError(
                "PROFILE_STEPS_MISMATCH", "Each step must lead to the next selected step."
            )
    location = steps[expected[1]]
    targets = tuple(
        spec.entity_id
        for req in location.requirements
        for spec in req.source_specs
        if isinstance(spec, DtLocationSourceSpec)
    )
    if not all(r.mandatory for r in location.requirements) or len(targets) != len(
        location.requirements
    ):
        raise RawSourceError(
            "PROFILE_STEPS_MISMATCH", "Each location question needs one required target."
        )
    if tuple(q.query.target_entity_id for q in case.location_queries) != targets:
        raise RawSourceError(
            "PROFILE_QUERY_MISMATCH", "The queries must match every location check in the procedure."
        )
    for selected in case.location_queries:
        query = selected.query
        if (
            query.map_ref != installed_map_identity
            or query.kind != "location"
            or query.selected_attribute_ids
            or query.max_depth != 3
            or query.max_nodes != 16
            or query.as_of != building_map.data_as_of
            or query.map_age_limit.max_age_ms != 0
        ):
            raise RawSourceError(
                "PROFILE_QUERY_MISMATCH", "The query does not match the rules for checking the map."
            )
        entities, relations = location_scope(building_map, query.target_entity_id)
        if set(selected.permitted_entity_ids) != set(entities) or set(
            selected.permitted_relation_ids
        ) != set(relations):
            raise RawSourceError(
                "PROFILE_SCOPE_MISMATCH",
                "Read access must cover exactly the possible locations and the places that contain them.",
            )


@dataclass(frozen=True)
class InstalledCaseSources:
    """Source files checked against the settings supplied by the installation."""

    root: Path
    selection: SelectedCaseSources
    selection_bytes: bytes
    document: CaseSourceProfile
    original_profile_sha256: str
    map_bytes: bytes
    sop_bytes: tuple[bytes, ...]
    scenario_bytes: tuple[bytes, ...]
    original_profile_bytes: bytes
    baseline_sop_bytes: tuple[bytes, ...]


@dataclass
class _SourceInspection:
    installed: InstalledCaseSources | None = None
    active: bool = True


_source_inspection: ContextVar[_SourceInspection | None] = ContextVar(
    "case_source_checks", default=None,
)


@contextmanager
def reuse_case_source_checks() -> Iterator[None]:
    """Reuse source checks within one read operation."""
    inspection = _SourceInspection()
    token = _source_inspection.set(inspection)
    try:
        yield
    finally:
        inspection.active = False
        inspection.installed = None
        _source_inspection.reset(token)


def _read_selected_sources_bytes(root: Path) -> bytes:
    return case_source_path(root, SELECTED_SOURCES_PATH).read_bytes()


def _read_profile_bytes(root: Path, selection: SelectedCaseSources) -> bytes:
    return case_source_path(root, selection.profile.path).read_bytes()


def check_installed_case_source_bytes(installed: InstalledCaseSources) -> None:
    """Check again that the installed files still match the original bytes."""
    root, profile = installed.root, installed.document
    if _read_selected_sources_bytes(root) != installed.selection_bytes:
        raise RawSourceError(PROFILE_SOURCE_MISMATCH, "The source selection has changed.")
    if _read_profile_bytes(root, installed.selection) != installed.original_profile_bytes:
        raise RawSourceError(PROFILE_SOURCE_MISMATCH, "The source profile has changed.")
    if _read_checked_source_file(root, profile.dt_file) != installed.map_bytes:
        raise RawSourceError(PROFILE_SOURCE_MISMATCH, "The Digital Twin map has changed.")
    for case, scenario, baseline, sop in zip(
        profile.cases, installed.scenario_bytes, installed.baseline_sop_bytes,
        installed.sop_bytes, strict=True,
    ):
        if (
            _read_checked_source_file(root, case.scenario_file) != scenario
            or _read_checked_source_file(root, case.baseline_sop_file) != baseline
            or _read_checked_source_file(root, case.sop_file) != sop
        ):
            raise RawSourceError(PROFILE_SOURCE_MISMATCH, "A case report or SOP has changed.")


def install_case_sources(root: Path) -> InstalledCaseSources:
    """Reuse source checks while the source files match exactly."""
    inspection = _source_inspection.get()
    if inspection is None or not inspection.active:
        return _install_case_sources(root)
    resolved = root.resolve(strict=True)
    installed = inspection.installed
    if installed is not None and installed.root == resolved:
        check_installed_case_source_bytes(installed)
    else:
        installed = _install_case_sources(resolved)
        if inspection.installed is not None:
            return replace(installed, root=root)
        inspection.installed = installed
    # Give each caller a copy so changes cannot affect the checked profile.
    return replace(
        installed, root=root,
        selection=installed.selection.model_copy(deep=True),
        document=installed.document.model_copy(deep=True),
    )


def _install_case_sources(root: Path) -> InstalledCaseSources:
    selection_bytes = _read_selected_sources_bytes(root)
    selection = SelectedCaseSources.model_validate(strict_json_loads(selection_bytes))
    raw = _read_profile_bytes(root, selection)
    if hash_bytes(raw) != selection.profile.sha256:
        raise RawSourceError(CASE_SOURCE_PROFILE_CHANGED, "The source profile checksum differs.")
    profile = load_case_source_profile(raw)
    map_bytes = _read_checked_source_file(root, profile.dt_file)
    source_map = load_dt_map_json(map_bytes)
    installed_map_identity = get_map_identity(source_map)
    if profile.map_ref != installed_map_identity or profile.replay_origin != source_map.data_as_of:
        raise RawSourceError(
            PROFILE_SOURCE_MISMATCH,
            "The Digital Twin map or its time differs from the source profile.",
        )
    sources = []
    scenario_sources = []
    baseline_sources = []
    for case in profile.cases:
        scenario_source = _read_checked_source_file(root, case.scenario_file)
        scenario_sources.append(scenario_source)
        base = load_scenario_base_json(scenario_source)
        if (
            (base.scenario_id, base.scenario_input_id) != (case.scenario_id, case.scenario_input_id)
            or base.split != SAMPLE_CASE_GROUP
            or not isinstance(base, ScenarioWithCopyRule)
        ):
            raise RawSourceError(
                PROFILE_SOURCE_MISMATCH, "The case file differs from the selected source."
            )
        baseline_source = _read_checked_source_file(root, case.baseline_sop_file)
        baseline_sources.append(baseline_source)
        baseline = load_sop_definition_json(baseline_source)
        source = _read_checked_source_file(root, case.sop_file)
        sop = load_case_source_procedure(source)
        if (
            base.incident_families != (sop.incident_family,)
            or baseline.incident_family != sop.incident_family
        ):
            raise RawSourceError(
                PROFILE_SOURCE_MISMATCH,
                "The case and both procedures must cover the same incident type.",
            )
        if not raw_documents_equal(case_procedure_reference(sop), case.sop):
            raise RawSourceError(
                PROFILE_SOURCE_MISMATCH, "The procedure differs from the one in the profile."
            )
        _check_case_steps_and_queries(case, sop, source_map, installed_map_identity, baseline)
        sources.append(source)
    if _read_selected_sources_bytes(root) != selection_bytes:
        raise RawSourceError(PROFILE_SOURCE_MISMATCH, "The source selection has changed.")
    return InstalledCaseSources(
        root,
        selection,
        selection_bytes,
        profile,
        selection.profile.sha256,
        map_bytes,
        tuple(sources),
        tuple(scenario_sources),
        raw,
        tuple(baseline_sources),
    )
