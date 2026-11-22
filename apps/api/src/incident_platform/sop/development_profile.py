"""Exact authored DEV source profile inspection and independently owned installation."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.raw_evidence import (
    Digest,
    RawRecord,
    RawSourceError,
    canonical_raw_document,
    raw_documents_equal,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.digital_twin.model import DtSnapshot
from incident_platform.digital_twin.query import snapshot_identity
from incident_platform.digital_twin.query_model import GraphQuery, SnapshotIdentity
from incident_platform.scenario.development_release import DEVELOPMENT_RELEASES
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.location_definition import (
    DtLocationSourceSpec,
    SopDefinitionV2,
    SopSourceRefV2,
    load_sop_definition_v2,
    sop_reference_v2,
)
from incident_platform.sop.model import SopDefinition

PROFILE_PATH = "experiments/dev8-source-profile-r1/profile.json"
DOWNSTREAM = {
    "fire_smoke": (
        "reporting",
        "occupancy",
        "route-information",
        "hazard-boundary",
        "authorized-response-review",
        "handoff",
    ),
    "equipment_utility": (
        "impact",
        "dependency-information",
        "hazard-screen",
        "authorized-maintenance-review",
        "restoration-review",
        "handoff",
    ),
}
Ids = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class OwnedFile(RawRecord):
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
            raise ValueError("source requires a canonical confined relative POSIX path")
        return self


class ProfileLocationQuery(RawRecord):
    query: GraphQuery
    permitted_entity_ids: Ids
    permitted_relation_ids: Ids
    permitted_attribute_ids: Annotated[tuple[StableId, ...], Field(max_length=0)]


class DevelopmentSourceCase(RawRecord):
    scenario_id: StableId
    scenario_version: StableId
    scenario_file: OwnedFile
    sop_file: OwnedFile
    baseline_sop_file: OwnedFile
    sop: SopSourceRefV2
    step_ids: Annotated[Ids, Field(min_length=8, max_length=8)]
    unselected_alternative_step_ids: Annotated[Ids, Field(min_length=6, max_length=6)]
    unselected_reason: Literal["different_authored_incident_binding_not_false_or_not_applicable"]
    location_queries: Annotated[tuple[ProfileLocationQuery, ...], Field(min_length=1, max_length=6)]


class DevelopmentSourceProfile(RawRecord):
    schema_id: Literal["dev_source_profile"]
    schema_version: Literal["1.0.0"]
    profile_id: Literal["dev8-source-profile"]
    profile_version: Literal["r1"]
    purpose: Literal[
        "synthetic_source_compatibility_only_not_model_quality_or_operational_authority"
    ]
    release_id: Literal["dev8-r1"]
    replay_origin: UtcTimestamp
    dt_file: OwnedFile
    snapshot: SnapshotIdentity
    cases: Annotated[tuple[DevelopmentSourceCase, ...], Field(min_length=8, max_length=8)]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({(c.scenario_id, c.scenario_version) for c in self.cases}) != 8:
            raise ValueError("one frozen incident binding per DEV base")
        return self


def load_development_source_profile(raw: str | bytes) -> DevelopmentSourceProfile:
    doc = strict_json_loads(raw)
    if not isinstance(doc, Mapping):
        raise RawSourceError("NOT_AN_OBJECT", "profile must be an object")
    check_envelope(doc, "dev_source_profile", frozenset({"1.0.0"}))
    return DevelopmentSourceProfile.model_validate(doc)


def _owned_bytes(root: Path, source: OwnedFile) -> bytes:
    path = (root / source.path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RawSourceError("PROFILE_PATH_ESCAPE", "owned source escapes installed root")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != source.sha256:
        raise RawSourceError("PROFILE_SOURCE_MISMATCH", "original owned source bytes differ")
    return raw


def location_scope(snapshot: DtSnapshot, target: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """All authored candidates and complete ancestry, never a favorable chosen location."""
    entities = {target}
    relations = {}
    for relation in snapshot.relations:
        if relation.kind == "located_in" and relation.from_entity_id == target:
            entities.add(relation.to_entity_id)
            relations[relation.relation_id] = relation
    while True:
        prior = len(entities)
        for relation in snapshot.relations:
            if relation.kind == "contains" and relation.to_entity_id in entities:
                entities.add(relation.from_entity_id)
                relations[relation.relation_id] = relation
        if len(entities) == prior:
            break
    return tuple(sorted(entities)), tuple(sorted(relations))


def _case_sources(
    case: DevelopmentSourceCase,
    sop: SopDefinitionV2,
    snapshot: DtSnapshot,
    installed_snapshot_identity: SnapshotIdentity,
    baseline: SopDefinition,
) -> None:
    downstream = DOWNSTREAM[sop.incident_family]
    original = {s.step_id: s for s in baseline.steps}
    revised = {s.step_id: s for s in sop.steps}
    if any(
        identity not in original
        or identity not in revised
        or canonical_raw_document(original[identity]) != canonical_raw_document(revised[identity])
        for identity in downstream
    ):
        raise RawSourceError(
            "PROFILE_DOWNSTREAM_MISMATCH",
            "all downstream questions and transitions must retain their baseline meaning",
        )
    if len({q.query.query_id for q in case.location_queries}) != len(case.location_queries):
        raise RawSourceError("PROFILE_QUERY_MISMATCH", "location query identities must be unique")
    expected = ("intake-" + case.scenario_id, "location-" + case.scenario_id, *downstream)
    steps = {step.step_id: step for step in sop.steps}
    if case.step_ids != expected or set(case.unselected_alternative_step_ids) != set(steps) - set(
        expected
    ):
        raise RawSourceError(
            "PROFILE_TARGET_MISMATCH", "one intake/location and all downstream targets required"
        )
    if not set(expected).issubset(steps) or len(steps) != 14:
        raise RawSourceError(
            "PROFILE_TARGET_MISMATCH",
            "profile requires the complete authored alternative inventory",
        )
    for index, identity in enumerate(expected):
        transitions = steps[identity].transitions
        targets = tuple(t.target_step_id for t in transitions)
        if targets != (() if index == 7 else (expected[index + 1],)):
            raise RawSourceError(
                "PROFILE_TARGET_MISMATCH", "selected transition leaves the exact closed chain"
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
            "PROFILE_TARGET_MISMATCH", "every location question must have one mandatory target"
        )
    if tuple(q.query.target_entity_id for q in case.location_queries) != targets:
        raise RawSourceError(
            "PROFILE_QUERY_MISMATCH", "queries differ from all authored location requirements"
        )
    for selected in case.location_queries:
        query = selected.query
        if (
            query.snapshot != installed_snapshot_identity
            or query.kind != "location"
            or query.selected_attribute_ids
            or query.max_depth != 3
            or query.max_nodes != 16
            or query.as_of != snapshot.data_as_of
            or query.freshness_policy.max_age_ms != 0
            or (query.freshness_policy.policy_id, query.freshness_policy.policy_version)
            != ("dev8-topology-snapshot-instant", "r1")
        ):
            raise RawSourceError(
                "PROFILE_QUERY_MISMATCH", "query differs from frozen synthetic topology policy"
            )
        entities, relations = location_scope(snapshot, query.target_entity_id)
        if set(selected.permitted_entity_ids) != set(entities) or set(
            selected.permitted_relation_ids
        ) != set(relations):
            raise RawSourceError(
                "PROFILE_SCOPE_MISMATCH",
                "read scope must include exactly all location candidates and ancestors",
            )


@dataclass(frozen=True)
class InstalledDevelopmentProfile:
    """Application installation result, not a wire capability or an operator grant.

    Only the validation entrypoint installs source services from its independently
    selected controlled repository. Deserializing this shape never installs policy.
    """

    root: Path
    document: DevelopmentSourceProfile
    original_profile_sha256: str
    snapshot_bytes: bytes
    sop_bytes: tuple[bytes, ...]
    scenario_bytes: tuple[bytes, ...]
    original_profile_bytes: bytes
    baseline_sop_bytes: tuple[bytes, ...]


@dataclass
class _SourceInspection:
    installed: InstalledDevelopmentProfile | None = None
    active: bool = True


_source_inspection: ContextVar[_SourceInspection | None] = ContextVar(
    "development_source_inspection", default=None,
)


@contextmanager
def memoize_development_source_inspection() -> Iterator[None]:
    """Retain semantic proof for one read operation, never original owner state."""
    inspection = _SourceInspection()
    token = _source_inspection.set(inspection)
    try:
        yield
    finally:
        inspection.active = False
        inspection.installed = None
        _source_inspection.reset(token)


def _profile_bytes(root: Path) -> bytes:
    path = (root / PROFILE_PATH).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RawSourceError("PROFILE_PATH_ESCAPE", "owned profile escapes installed root")
    return path.read_bytes()


def recheck_installed_development_source_bytes(installed: InstalledDevelopmentProfile) -> None:
    """Repeat original file/path checks without repeating semantic validation."""
    root, profile = installed.root, installed.document
    if _profile_bytes(root) != installed.original_profile_bytes:
        raise RawSourceError("PROFILE_SOURCE_MISMATCH", "original development profile bytes differ")
    if _owned_bytes(root, profile.dt_file) != installed.snapshot_bytes:
        raise RawSourceError("PROFILE_SOURCE_MISMATCH", "original DT seed bytes differ")
    for case, scenario, baseline, sop in zip(profile.cases, installed.scenario_bytes,
            installed.baseline_sop_bytes, installed.sop_bytes, strict=True):
        if (_owned_bytes(root, case.scenario_file) != scenario
            or _owned_bytes(root, case.baseline_sop_file) != baseline
            or _owned_bytes(root, case.sop_file) != sop):
            raise RawSourceError("PROFILE_SOURCE_MISMATCH", "original owned source bytes differ")


def install_development_source_profile(root: Path) -> InstalledDevelopmentProfile:
    """Read the owned profile; reuse only semantics for freshly equal inputs."""
    inspection = _source_inspection.get()
    if inspection is None or not inspection.active:
        return _install_development_source_profile(root)
    resolved = root.resolve(strict=True)
    installed = inspection.installed
    if installed is not None and installed.root == resolved:
        recheck_installed_development_source_bytes(installed)
        # This parse detaches caller-visible data from the scoped static proof.
        return replace(installed, root=root, document=load_development_source_profile(installed.original_profile_bytes))
    installed = _install_development_source_profile(resolved)
    if inspection.installed is None:
        inspection.installed = replace(installed, document=load_development_source_profile(installed.original_profile_bytes))
    return replace(installed, root=root)


def _install_development_source_profile(root: Path) -> InstalledDevelopmentProfile:
    raw = _profile_bytes(root)
    profile = load_development_source_profile(raw)
    if profile.dt_file.path != "digital_twin/seed/dev-campus/r1.json":
        raise RawSourceError("PROFILE_SOURCE_MISMATCH", "profile must select the owned DEV seed")
    snapshot_bytes = _owned_bytes(root, profile.dt_file)
    snapshot = load_dt_snapshot_json(snapshot_bytes)
    installed_snapshot_identity = snapshot_identity(snapshot)
    if profile.snapshot != installed_snapshot_identity or profile.replay_origin != snapshot.data_as_of:
        raise RawSourceError(
            "PROFILE_SOURCE_MISMATCH",
            "snapshot/replay instant differs from the new synthetic profile",
        )
    expected_release = set(DEVELOPMENT_RELEASES[profile.release_id])
    if {(c.scenario_id, c.scenario_version) for c in profile.cases} != expected_release:
        raise RawSourceError(
            "PROFILE_SOURCE_MISMATCH", "profile must cover the complete explicit DEV release"
        )
    sources = []
    scenario_sources = []
    baseline_sources = []
    for case in profile.cases:
        directory = "fire" if case.scenario_id.startswith("fire-") else "equipment"
        expected_path = f"scenarios/{directory}/{case.scenario_id}/{case.scenario_version}.json"
        if case.scenario_file.path != expected_path:
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH",
                "scenario path differs from independently selected catalog",
            )
        scenario_source = _owned_bytes(root, case.scenario_file)
        scenario_sources.append(scenario_source)
        base = load_scenario_base_json(scenario_source)
        if (
            (base.scenario_id, base.scenario_version) != (case.scenario_id, case.scenario_version)
            or base.split != "development"
            or base.schema_version != "2.0.0"
        ):
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH", "owned scenario identity/split/version differs"
            )
        family = "fire-smoke" if case.scenario_id.startswith("fire-") else "equipment-utility"
        if case.sop_file.path != f"sops/synthetic-dev/{family}/r2.json":
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH", "SOP path differs from authored incident family"
            )
        if case.baseline_sop_file.path != f"sops/synthetic-dev/{family}/r1.json":
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH", "downstream baseline differs from owned original SOP"
            )
        baseline_source = _owned_bytes(root, case.baseline_sop_file)
        baseline_sources.append(baseline_source)
        baseline = load_sop_definition_json(baseline_source)
        source = _owned_bytes(root, case.sop_file)
        sop = load_sop_definition_v2(source)
        if not raw_documents_equal(sop_reference_v2(sop), case.sop):
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH", "SOP differs from exact profile reference"
            )
        _case_sources(case, sop, snapshot, installed_snapshot_identity, baseline)
        sources.append(source)
    return InstalledDevelopmentProfile(
        root,
        profile,
        sha256(raw).hexdigest(),
        snapshot_bytes,
        tuple(sources),
        tuple(scenario_sources),
        raw,
        tuple(baseline_sources),
    )
