"""Search building geometry and links after checking access to the exact source."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Protocol

from pydantic import StrictBool, ValidationError
from shapely.geometry import Polygon

from incident_platform.buildings.design.components import DesignRecord, Positive
from incident_platform.buildings.design.geometry import horizontal_footprint
from incident_platform.buildings.design.scene import (
    BuildingHash,
    BuildingScene,
    BuildingSource,
    FloorOutline,
    PlacedShape,
    SceneObject,
)
from incident_platform.buildings.design.static_map import (
    ADJACENT_TO,
    BuildingRelations,
    ExtraLink,
    ExtraLinkKind,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.map_check_codes import (
    CONTEXT_UNUSABLE,
    DT_IDENTITY_MISMATCH,
    DT_PERMISSION_DENIED,
    INVALID_DT_QUERY,
    UNTRUSTED_DT_PERMISSION,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.digital_twin.map_io import MapValidationError, load_dt_map_json
from incident_platform.digital_twin.query import get_map_identity


class _BuildingQuery(DesignRecord):
    source: BuildingSource
    target_entity_id: StableId


class NearbyQuery(_BuildingQuery):
    radius_m: Positive


class BuildingLinksQuery(_BuildingQuery):
    link_kind: ExtraLinkKind
    incoming: StrictBool = False


type BuildingQuery = NearbyQuery | BuildingLinksQuery


class BuildingReadScope(DesignRecord):
    """The installed policy grants access to this query and exact extension file."""

    allowed_query: BuildingQuery
    permitted_entity_ids: frozenset[StableId]
    permitted_geometry_ids: frozenset[StableId]
    permitted_link_ids: frozenset[StableId]
    extension_hash: BuildingHash
    scope_complete: StrictBool


class BuildingSourceReader(Protocol):
    """Read generated artifacts from the source installed by the app."""

    def read_map(self, source: BuildingSource, /) -> bytes: ...
    def read_scene(self, source: BuildingSource, /) -> bytes: ...
    def read_relations(self, source: BuildingSource, /) -> bytes: ...


class BuildingQueryError(ArtifactRejectedError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


@dataclass(frozen=True, slots=True)
class NearbyMatch:
    entity_id: str
    distance_m: float


@dataclass(frozen=True, slots=True)
class BuildingLinkMatch:
    entity_id: str
    relation_id: str


class BuildingQueryStatus(StrEnum):
    MATCHES_CHECKED = "matches_checked"
    INCOMPLETE = "incomplete"
    MISSING_TARGET = "missing_target"


@dataclass(frozen=True, slots=True)
class BuildingQueryResult:
    source: BuildingSource
    data_as_of: str
    status: BuildingQueryStatus
    matches: tuple[NearbyMatch | BuildingLinkMatch, ...]


def _source_mismatch() -> BuildingQueryError:
    return BuildingQueryError(
        DT_IDENTITY_MISMATCH, "The building files differ from the allowed source."
    )


def _source_unavailable() -> BuildingQueryError:
    return BuildingQueryError(CONTEXT_UNUSABLE, "The allowed building source could not be read.")


def _check_source(expected: BuildingSource, file: BuildingSource) -> None:
    if (
        file.building_id != expected.building_id
        or file.design_revision != expected.design_revision
        or file.building_hash != expected.building_hash
        or file.map_ref != expected.map_ref
    ):
        raise _source_mismatch()


def _shape(item: SceneObject) -> Polygon:
    shape = item.shape
    if isinstance(shape, PlacedShape):
        x, _, z = shape.position_m
        return horizontal_footprint(x, z, shape.size_m, shape.heading_degrees)
    return Polygon(shape.outline_xz_m)


def _nearby(
    query: NearbyQuery, scene: BuildingScene, geometry_ids: frozenset[str]
) -> tuple[NearbyMatch, ...] | None:
    visible = {
        item.entity_id: item
        for item in scene.objects
        if item.entity_id in geometry_ids and not isinstance(item.shape, FloorOutline)
    }
    target = visible.get(query.target_entity_id)
    if target is None:
        return None
    target_shape = _shape(target)
    matches = []
    for item in visible.values():
        if item.floor_id != target.floor_id or item.entity_id == target.entity_id:
            continue
        distance = target_shape.distance(_shape(item))
        if not isfinite(distance):
            raise _source_mismatch()
        if distance <= query.radius_m:
            matches.append(NearbyMatch(item.entity_id, distance))
    return tuple(sorted(matches, key=lambda match: (match.distance_m, match.entity_id)))


def _other_end(query: BuildingLinksQuery, link: ExtraLink) -> str | None:
    if query.target_entity_id == link.from_entity_id and (
        not query.incoming or query.link_kind == ADJACENT_TO
    ):
        return link.to_entity_id
    if query.target_entity_id == link.to_entity_id and (
        query.incoming or query.link_kind == ADJACENT_TO
    ):
        return link.from_entity_id
    return None


def _links(
    query: BuildingLinksQuery,
    relations: BuildingRelations,
    entity_ids: frozenset[str],
    link_ids: frozenset[str],
) -> tuple[BuildingLinkMatch, ...]:
    matches = []
    for link in relations.relations:
        if link.kind != query.link_kind or link.relation_id not in link_ids:
            continue
        other = _other_end(query, link)
        if other is not None and other in entity_ids:
            matches.append(BuildingLinkMatch(other, link.relation_id))
    return tuple(sorted(matches, key=lambda match: (match.entity_id, match.relation_id)))


def search_building(
    query: BuildingQuery,
    *,
    authorize: Callable[[BuildingQuery], BuildingReadScope | None],
    sources: BuildingSourceReader,
) -> BuildingQueryResult:
    """Use a trusted policy decision before loading or measuring the building."""
    query_type = NearbyQuery if isinstance(query, NearbyQuery) else BuildingLinksQuery
    try:
        request = query_type.model_validate(query.model_dump(mode="python"))
    except ValidationError:
        raise BuildingQueryError(INVALID_DT_QUERY, "The building query is invalid.") from None

    scope = authorize(request)
    if scope is None or scope.allowed_query != request:
        raise BuildingQueryError(
            UNTRUSTED_DT_PERMISSION, "The building query has no checked access."
        )
    if request.target_entity_id not in scope.permitted_entity_ids or (
        isinstance(request, NearbyQuery)
        and request.target_entity_id not in scope.permitted_geometry_ids
    ):
        raise BuildingQueryError(
            DT_PERMISSION_DENIED, "The building query is outside the allowed scope."
        )

    source = request.source
    try:
        building_map = load_dt_map_json(sources.read_map(source))
    except OSError:
        raise _source_unavailable() from None
    except (InvalidJsonError, MapValidationError):
        raise _source_mismatch() from None
    if (
        get_map_identity(building_map) != source.map_ref
        or building_map.map_id != source.building_id
        or building_map.map_revision != str(source.design_revision)
        or not any(
            citation.source_id == source.building_id
            and citation.source_revision == building_map.map_revision
            and citation.record_ref == f"sha256:{source.building_hash}#"
            for citation in building_map.sources
        )
    ):
        raise _source_mismatch()

    entity_ids = scope.permitted_entity_ids.intersection(
        entity.entity_id for entity in building_map.entities
    )
    matches: tuple[NearbyMatch | BuildingLinkMatch, ...] | None = None
    if request.target_entity_id in entity_ids:
        try:
            raw = (
                sources.read_scene(source)
                if isinstance(request, NearbyQuery)
                else sources.read_relations(source)
            )
            if hash_bytes(raw) != scope.extension_hash:
                raise _source_mismatch()
            document = strict_json_loads(raw)
            if isinstance(request, NearbyQuery):
                scene = BuildingScene.model_validate(document)
                _check_source(source, scene)
                matches = _nearby(request, scene, entity_ids & scope.permitted_geometry_ids)
            else:
                relations = BuildingRelations.model_validate(document)
                _check_source(source, relations)
                matches = _links(request, relations, entity_ids, scope.permitted_link_ids)
        except OSError:
            raise _source_unavailable() from None
        except (InvalidJsonError, ValidationError):
            raise _source_mismatch() from None

    status = BuildingQueryStatus.MATCHES_CHECKED
    if not scope.scope_complete:
        status = BuildingQueryStatus.INCOMPLETE
    elif matches is None:
        status = BuildingQueryStatus.MISSING_TARGET
    return BuildingQueryResult(source, building_map.data_as_of, status, matches or ())
