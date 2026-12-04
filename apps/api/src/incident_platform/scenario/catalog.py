"""Check all scenario files before a run can choose a case.

The scenario ID and input set ID give the installed file path.
It rejects links and keeps file access errors separate from invalid case data.
"""

import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Never, final

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import EvidenceVariant, IncidentFamily
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, ScenarioBaseArtifact, instance_id

FAMILY_DIRECTORIES: Mapping[str, IncidentFamily] = {
    "fire": "fire_smoke",
    "equipment": "equipment_utility",
}
IGNORED_FILE_NAMES = frozenset({".gitkeep"})

@dataclass(frozen=True)
class SeedScenario:
    path: str  # Case path recorded in run artifacts
    file_path: str  # File path relative to the installed catalog
    base: ScenarioBaseArtifact


# Only the loader can issue a catalog it has checked.
_LOADER_TOKEN = object()


@final
class ValidatedCatalog:
    """A read-only list of checked scenario files in path order.

    A selected set keeps the checks from the full catalog, including the files
    outside that set.
    """

    __slots__ = ("_by_identity", "_seeds")
    _seeds: tuple[SeedScenario, ...]
    _by_identity: Mapping[tuple[str, str], SeedScenario]

    def __init__(self, seeds: tuple[SeedScenario, ...], *, _token: object = None) -> None:
        if _token is not _LOADER_TOKEN:
            raise TypeError("Load and check the catalog before using it.")
        object.__setattr__(self, "_seeds", seeds)
        # Each file path must match its ID, and each ID belongs to one family
        # directory, so each (scenario_id, scenario_input_id) names exactly one seed.
        by_identity = {(s.base.scenario_id, s.base.scenario_input_id): s for s in seeds}
        # Read-only view: the index must not drift from `seeds` after construction.
        object.__setattr__(self, "_by_identity", MappingProxyType(by_identity))

    def __init_subclass__(cls) -> None:
        raise TypeError("ValidatedCatalog cannot be subclassed")

    def __setattr__(self, name: str, value: object) -> Never:
        raise AttributeError("ValidatedCatalog is immutable")

    def __delattr__(self, name: str) -> Never:
        raise AttributeError("ValidatedCatalog is immutable")

    def __copy__(self) -> "ValidatedCatalog":
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> "ValidatedCatalog":
        return self

    def __reduce__(self) -> Never:
        # Unpickling would rebuild the catalog outside the loader's checks.
        raise TypeError("a ValidatedCatalog cannot be pickled; load the catalog again")

    @property
    def seeds(self) -> tuple[SeedScenario, ...]:
        return self._seeds

    def find(self, scenario_id: str, scenario_input_id: str) -> SeedScenario | None:
        """Find the named input set for this scenario."""
        return self._by_identity.get((scenario_id, scenario_input_id))

    def input_ids(self, scenario_id: str) -> list[str]:
        return sorted(input_id for case_id, input_id in self._by_identity if case_id == scenario_id)

    def __iter__(self) -> Iterator[SeedScenario]:
        return iter(self._seeds)

    def __len__(self) -> int:
        return len(self._seeds)

    def __repr__(self) -> str:
        return f"ValidatedCatalog({[seed.path for seed in self._seeds]!r})"


@dataclass(frozen=True)
class CatalogProblem:
    path: str
    code: str
    detail: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, "code": self.code, "detail": self.detail}


class SeedCatalogError(ArtifactRejectedError):
    def __init__(self, problems: tuple[CatalogProblem, ...]) -> None:
        super().__init__(", ".join(f"{p.path}: {p.code}" for p in problems))
        self.problems = problems

    def to_dict(self) -> dict[str, object]:
        return {"problems": [p.to_dict() for p in self.problems]}


def _layout_problems(relative: str, recorded_path: str, base: ScenarioBaseArtifact) -> list[CatalogProblem]:
    if relative != recorded_path:
        return [
            CatalogProblem(
                relative,
                "PATH_IDENTITY_MISMATCH",
                {"expected_path": recorded_path},
            )
        ]
    family = FAMILY_DIRECTORIES[recorded_path.split("/")[0]]
    if family not in base.incident_families:
        return [
            CatalogProblem(
                relative,
                "FAMILY_DIRECTORY_MISMATCH",
                {"directory_family": family, "incident_families": list(base.incident_families)},
            )
        ]
    return []


def _raise_os_error(error: OSError) -> None:
    raise error


def _catalog_files(root: Path, problems: list[CatalogProblem]) -> list[tuple[str, Path]]:
    """Regular files under root; links are reported, not followed or read."""
    files: list[tuple[str, Path]] = []
    # os.walk silently skips unreadable directories unless onerror re-raises.
    for directory, dirnames, filenames in os.walk(root, onerror=_raise_os_error):
        here = Path(directory)
        for name in list(dirnames):
            if (here / name).is_symlink():
                dirnames.remove(name)
                relative = (here / name).relative_to(root).as_posix()
                problems.append(CatalogProblem(relative, "SYMLINK_NOT_ALLOWED", {}))
        for name in filenames:
            path = here / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                problems.append(CatalogProblem(relative, "SYMLINK_NOT_ALLOWED", {}))
            elif not path.is_file():
                # A FIFO or device would block or mislead a reader.
                problems.append(CatalogProblem(relative, UNEXPECTED_CATALOG_FILE, {}))
            elif name not in IGNORED_FILE_NAMES:
                files.append((relative, path))
    return files


def load_seed_catalog(root: Path) -> ValidatedCatalog:
    """Validate every file under root and return the seeds in path order.

    All problems are collected and sorted by path (then code) before raising, so one
    run reports every invalid file in path order. A missing root is an error,
    not an empty catalog: a mistyped path must not look like "no scenarios". Paths
    in problems are catalog-relative ("." is the root), so they can be exported.
    """
    # The no-links policy covers the root itself: is_dir() and os.walk() would follow
    # a linked root to whatever directory it points at.
    if root.is_symlink():
        raise SeedCatalogError((CatalogProblem(".", "SYMLINK_NOT_ALLOWED", {}),))
    if not root.is_dir():
        raise SeedCatalogError((CatalogProblem(".", "CATALOG_ROOT_NOT_FOUND", {}),))
    problems: list[CatalogProblem] = []
    seeds: list[SeedScenario] = []
    file_paths: dict[str, str] = {}
    for relative, path in _catalog_files(root, problems):
        if path.suffix != ".json":
            problems.append(CatalogProblem(relative, UNEXPECTED_CATALOG_FILE, {}))
            continue
        if relative.split("/")[0] not in FAMILY_DIRECTORIES:
            problems.append(
                CatalogProblem(
                    relative,
                    "UNKNOWN_FAMILY_DIRECTORY",
                    {"known_directories": sorted(FAMILY_DIRECTORIES)},
                )
            )
            continue
        try:
            base = load_scenario_base_json(path.read_bytes())
        except ArtifactRejectedError as exc:
            problems.append(CatalogProblem(relative, "INVALID_ARTIFACT", exc.to_dict()))
            continue
        family = relative.split("/")[0]
        recorded_path = f"{family}/{base.scenario_id}/{base.scenario_input_id}.json"
        layout = _layout_problems(relative, recorded_path, base)
        problems.extend(layout)
        if not layout:
            if recorded_path in file_paths:
                problems.append(CatalogProblem(relative, "DUPLICATE_SCENARIO_FILE", {
                    "other_file": file_paths[recorded_path],
                }))
                continue
            file_paths[recorded_path] = relative
            seeds.append(SeedScenario(relative, relative, base))

    directories_by_id: dict[str, set[str]] = {}
    for seed in seeds:
        directories_by_id.setdefault(seed.base.scenario_id, set()).add(seed.path.split("/")[0])
    for seed in seeds:
        directories = directories_by_id[seed.base.scenario_id]
        if len(directories) > 1:
            problems.append(
                CatalogProblem(
                    seed.path,
                    "SCENARIO_ID_IN_SEVERAL_FAMILIES",
                    {"directories": sorted(directories)},
                )
            )
    if problems:
        raise SeedCatalogError(tuple(sorted(problems, key=lambda p: (p.path, p.code))))
    return ValidatedCatalog(tuple(sorted(seeds, key=lambda s: s.path)), _token=_LOADER_TOKEN)


SCENARIO_INPUT_NOT_FOUND: Final = "SCENARIO_INPUT_NOT_FOUND"
UNEXPECTED_CATALOG_FILE: Final = "UNEXPECTED_FILE"


SCENARIO_SELECTED_TWICE: Final = "SCENARIO_SELECTED_TWICE"


class ScenarioInputSelectionError(ArtifactRejectedError):
    def __init__(self, code: str, detail: dict[str, object]) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "detail": self.detail}


def select_scenario_inputs(
    catalog: ValidatedCatalog, selections: Sequence[tuple[str, str]],
) -> ValidatedCatalog:
    """Select one named input set per scenario from the checked catalog."""
    if not isinstance(catalog, ValidatedCatalog):
        raise TypeError("select_scenario_inputs needs a ValidatedCatalog")
    if isinstance(selections, (str, bytes)) or not isinstance(selections, Sequence):
        raise TypeError("selections must be a sequence of (scenario_id, scenario_input_id) pairs")
    selected: list[SeedScenario] = []
    seen: set[str] = set()
    for selection in selections:
        if (not isinstance(selection, tuple) or len(selection) != 2
                or not all(isinstance(value, str) for value in selection)):
            raise TypeError("each selection must be a (scenario_id, scenario_input_id) string pair")
        scenario_id, input_id = selection
        if scenario_id in seen:
            raise ScenarioInputSelectionError(SCENARIO_SELECTED_TWICE, {"scenario_id": scenario_id})
        seed = catalog.find(scenario_id, input_id)
        if seed is None:
            raise ScenarioInputSelectionError(SCENARIO_INPUT_NOT_FOUND, {
                "scenario_id": scenario_id, "scenario_input_id": input_id,
                "available_input_ids": catalog.input_ids(scenario_id),
            })
        seen.add(scenario_id)
        selected.append(seed)
    if len(catalog) and not selected:
        raise ScenarioInputSelectionError("SCENARIO_INPUT_SELECTION_REQUIRED", {})
    return ValidatedCatalog(tuple(sorted(selected, key=lambda seed: seed.path)), _token=_LOADER_TOKEN)


def coverage_matrix(
    catalog: ValidatedCatalog,
) -> dict[tuple[IncidentFamily, EvidenceVariant], tuple[str, ...]]:
    """Instance IDs per family × condition cell; an empty tuple marks an uncovered cell.

    Validation already generated every condition of every base in the catalog, so the
    Build the expected IDs directly from the seed case and condition.
    """
    if not isinstance(catalog, ValidatedCatalog):
        # Annotations are not enforced at runtime; generated IDs are only right for a
        # catalog that was validated as a whole.
        raise TypeError("coverage_matrix needs the catalog returned by load_seed_catalog")
    seen: set[str] = set()
    for seed in catalog:
        scenario_id = seed.base.scenario_id
        if scenario_id in seen:
            raise ScenarioInputSelectionError("SCENARIO_INPUT_SELECTION_REQUIRED", {"scenario_id": scenario_id})
        seen.add(scenario_id)
    matrix: dict[tuple[IncidentFamily, EvidenceVariant], list[str]] = {
        (family, condition): []
        for family in FAMILY_DIRECTORIES.values()
        for condition in EVIDENCE_VARIANTS
    }
    for seed in catalog:
        for condition in EVIDENCE_VARIANTS:
            case_id = instance_id(seed.base.scenario_id, condition)
            for family in seed.base.incident_families:
                matrix[(family, condition)].append(case_id)
    return {cell: tuple(ids) for cell, ids in matrix.items()}
