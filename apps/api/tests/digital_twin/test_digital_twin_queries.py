"""Synthetic correctness fixtures for the internal DT graph query core."""

from copy import deepcopy
from typing import cast

import pytest
from pydantic import Field, StrictBool, ValidationError
from test_saved_digital_twin_map import _document, _entities, _entity, _relation, _relations

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.map_check_codes import (
    AMBIGUOUS_LOCATION,
    DEPTH_INSUFFICIENT,
    DT_IDENTITY_MISMATCH,
    DT_PERMISSION_DENIED,
    INVALID_DT_QUERY,
    MAP_PARTIAL_RESULT,
    MISSING_ATTRIBUTE,
    MISSING_LOCATION,
    MISSING_TARGET,
    SCOPE_INCOMPLETE,
    UNKNOWN_ATTRIBUTE,
    UNTRUSTED_DT_PERMISSION,
)
from incident_platform.digital_twin import DigitalTwinMap, MapValidationError, parse_dt_map
from incident_platform.digital_twin.map_model import ENTITY_ROOM, ENTITY_SENSOR, RELATION_DEPENDS_ON
from incident_platform.digital_twin.query import (
    GraphQueryError,
    build_permitted_graph,
    get_map_identity,
    search_graph,
    select_graph,
)
from incident_platform.digital_twin.query_filters import (
    select_entities_by_kind,
    select_relations_by_kind,
)
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    MapAgeLimit,
    ResolvedLocation,
    SourceAge,
)
from incident_platform.digital_twin.result_status import (
    LOCATION_AMBIGUOUS,
    LOCATION_NOT_REQUESTED,
    LOCATION_RESOLVED,
    LOCATION_UNRESOLVED,
)


class SyntheticScopeProvider:
    """Test-only composition adapter, never operational grant/policy data."""

    def __init__(self, scope: GraphScope | None) -> None:
        self.scope = scope

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self.scope


def _query(building_map: DigitalTwinMap, **overrides: object) -> GraphQuery:
    fields: dict[str, object] = {
        "query_id": "synthetic-query",
        "map_ref": get_map_identity(building_map),
        "kind": "location",
        "target_entity_id": "asset-1",
        "relation_types": ["located_in", "contains"],
        "selected_attribute_ids": [],
        "max_depth": 10,
        "max_nodes": 100,
        "as_of": "2026-10-24T03:00:00Z",
        "map_age_limit": {
            "policy_id": "test_map_age_limit",
            "max_age_ms": 1000,
        },
    }
    fields.update(overrides)
    return GraphQuery.model_validate(fields)


def _scope(building_map: DigitalTwinMap, query: GraphQuery, **overrides: object) -> GraphScope:
    fields: dict[str, object] = {
        "allowed_query": query,
        "permitted_entity_ids": [e.entity_id for e in building_map.entities],
        "permitted_relation_ids": [r.relation_id for r in building_map.relations],
        "permitted_relation_types": ["located_in", "contains", "depends_on", "connected_to"],
        "permitted_attribute_ids": ["sample", "another", "secret"],
        "scope_complete": True,
    }
    fields.update(overrides)
    return GraphScope.model_validate(fields)


def _run(building_map: DigitalTwinMap, query: GraphQuery, **scope_overrides: object) -> GraphSelection:
    return select_graph(
        building_map,
        query,
        scope_provider=SyntheticScopeProvider(_scope(building_map, query, **scope_overrides)),
    )


def _codes(result: GraphSelection) -> set[str]:
    return {issue.code for issue in result.issues}


def _ids(result: GraphSelection) -> tuple[str, ...]:
    return tuple(entity.entity_id for entity in result.entities)


def test_location_selects_target_and_full_ancestry_with_source_identity() -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    result = _run(building_map, query)
    assert _ids(result) == ("asset-1", "room-1", "area-1", "building-1")
    assert isinstance(result.location, ResolvedLocation)
    assert result.location.entity_id == "room-1"
    assert result.resolution_status == "resolved"
    assert result.issues == ()
    assert result.map_data_as_of == building_map.data_as_of
    assert result.query.map_ref == get_map_identity(building_map)
    assert building_map.entities[0].attributes == {}


def test_search_can_keep_an_equipment_kind_after_crossing_other_nodes() -> None:
    document = _document()
    _relations(document).append(_relation("sensor_dependency", "depends_on", "device-1", "sensor-1"))
    building_map = parse_dt_map(document)
    query = _query(building_map, kind="dependencies", relation_types=["depends_on"])
    scope = _scope(building_map, query)

    graph = build_permitted_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    found = search_graph(graph)
    assert _ids(found) == ("asset-1", "device-1", "sensor-1")
    assert [entity.entity_id for entity in select_entities_by_kind(found, {ENTITY_SENSOR})] == ["sensor-1"]

    saved_result = _run(building_map, query)
    assert saved_result == found
    assert len(select_relations_by_kind(saved_result, {RELATION_DEPENDS_ON})) == 2
    assert select_entities_by_kind(saved_result, {ENTITY_ROOM}) == ()

    denied = scope.model_copy(update={"permitted_entity_ids": ("device-1", "sensor-1")})
    with pytest.raises(GraphQueryError) as blocked:
        build_permitted_graph(building_map, query, scope_provider=SyntheticScopeProvider(denied))
    assert [issue.code for issue in blocked.value.violations] == [DT_PERMISSION_DENIED]


@pytest.mark.parametrize(
    "kind,target,types,depth,expected",
    [
        ("parents", "room-1", ["contains"], 0, ("room-1",)),
        ("parents", "room-1", ["contains"], 1, ("room-1", "area-1")),
        ("parents", "room-1", ["contains"], 2, ("room-1", "area-1", "building-1")),
        ("dependencies", "asset-1", ["depends_on"], 0, ("asset-1",)),
        ("dependencies", "asset-1", ["depends_on"], 1, ("asset-1", "device-1")),
        ("dependencies", "sensor-1", ["depends_on"], 4, ("sensor-1",)),
        ("relations", "device-1", ["connected_to"], 1, ("device-1", "sensor-1")),
        ("relations", "sensor-1", ["connected_to"], 1, ("sensor-1", "device-1")),
        ("relations", "room-1", ["located_in"], 1, ("room-1", "asset-1")),
    ],
)
def test_query_modes_and_scoped_depth(
    kind: str, target: str, types: list[str], depth: int, expected: tuple[str, ...]
) -> None:
    building_map = parse_dt_map(_document())
    result = _run(
        building_map,
        _query(building_map, kind=kind, target_entity_id=target, relation_types=types, max_depth=depth),
    )
    assert _ids(result) == expected
    assert result.resolution_status == "resolved"
    assert result.location.status == LOCATION_NOT_REQUESTED
    assert not _codes(result)


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_location_on_location_entity_requires_complete_visible_ancestry(depth: int) -> None:
    building_map = parse_dt_map(_document())
    result = _run(building_map, _query(building_map, target_entity_id="room-1", max_depth=depth))
    if depth < 2:
        assert _codes(result) == {DEPTH_INSUFFICIENT}
        assert result.location.status == LOCATION_UNRESOLVED
    else:
        assert result.location.status == LOCATION_RESOLVED
    root = _run(building_map, _query(building_map, target_entity_id="building-1", max_depth=0))
    assert root.location.status == LOCATION_RESOLVED


@pytest.mark.parametrize(
    "depth,nodes,codes",
    [
        (1, 100, {DEPTH_INSUFFICIENT}),
        (10, 1, {"PARTIAL_RESULT"}),
        (1, 2, {DEPTH_INSUFFICIENT}),
        (10, 3, {"PARTIAL_RESULT"}),
    ],
)
def test_incomplete_location_prefix_never_claims_resolution(
    depth: int, nodes: int, codes: set[str]
) -> None:
    building_map = parse_dt_map(_document())
    result = _run(building_map, _query(building_map, max_depth=depth, max_nodes=nodes))
    assert _codes(result) == codes
    assert result.location.status == LOCATION_UNRESOLVED
    assert result.resolution_status == "unresolved"
    assert len(result.entities) <= nodes


def test_multiple_chain_candidates_choose_most_specific_not_first_authored() -> None:
    document = _document()
    _relations(document).append(_relation("candidate-area", "located_in", "asset-1", "area-1"))
    building_map = parse_dt_map(document)
    result = _run(building_map, _query(building_map))
    assert isinstance(result.location, ResolvedLocation)
    assert result.location.entity_id == "room-1"
    cut = _run(building_map, _query(building_map, max_depth=1))
    assert cut.location.status == LOCATION_UNRESOLVED
    assert DEPTH_INSUFFICIENT in _codes(cut)


def _ambiguous_document() -> dict[str, object]:
    document = _document()
    _entities(document).append(_entity("room-2", "room"))
    _relations(document).append(_relation("candidate-2", "located_in", "asset-1", "room-2"))
    return document


def test_ambiguous_location_keeps_all_matches() -> None:
    building_map = parse_dt_map(_ambiguous_document())
    result = _run(building_map, _query(building_map))
    assert result.resolution_status == "ambiguous"
    assert result.location.status == LOCATION_AMBIGUOUS
    issue = next(d for d in result.issues if d.code == AMBIGUOUS_LOCATION)
    assert issue.candidate_entity_ids == ("room-1", "room-2")
    for overrides in ({"max_nodes": 2}, {"max_depth": 1}):
        partial = _run(building_map, _query(building_map, **overrides))
        assert partial.location.status == LOCATION_UNRESOLVED
        assert AMBIGUOUS_LOCATION not in _codes(partial)


def test_missing_target_and_missing_location_are_explicit_and_distinct() -> None:
    building_map = parse_dt_map(_document())
    missing_query = _query(building_map, target_entity_id="absent", selected_attribute_ids=["sample"])
    result = _run(building_map, missing_query, permitted_entity_ids=["absent"])
    assert _codes(result) == {MISSING_TARGET}
    assert result.entities == ()
    assert result.relations == ()
    assert result.location.status == LOCATION_UNRESOLVED
    missing_location = _run(building_map, _query(building_map, target_entity_id="sensor-1"))
    assert _codes(missing_location) == {MISSING_LOCATION}


@pytest.mark.parametrize(
    "as_of,age,status,codes",
    [
        ("2026-10-24T03:00:00Z", "0.000", "within_age_limit", set()),
        ("2026-10-24T03:00:00.000001Z", "0.001", "within_age_limit", set()),
        ("2026-10-24T03:00:01Z", "1000.000", "within_age_limit", set()),
        ("2026-10-24T03:00:01.000001Z", "1000.001", "stale", {"STALE_SOURCE"}),
        ("2026-10-24T02:59:59.999999Z", "-0.001", "future", {"SOURCE_FROM_FUTURE"}),
        ("2026-10-23T03:00:00Z", "-86400000.000", "future", {"SOURCE_FROM_FUTURE"}),
    ],
)
def test_source_age_uses_exact_microseconds_without_reading_the_clock(
    as_of: str, age: str, status: str, codes: set[str]
) -> None:
    building_map = parse_dt_map(_document())
    result = _run(building_map, _query(building_map, as_of=as_of))
    assert result.source_age.age_ms == age
    assert result.source_age.status == status
    assert _codes(result) == codes
    assert result.resolution_status == (
        "resolved" if status == "within_age_limit" else "stale" if status == "stale" else "unresolved"
    )
    assert result.location.status == LOCATION_RESOLVED


def test_map_search_keeps_each_source_and_location_issue_separate() -> None:
    building_map = parse_dt_map(_ambiguous_document())
    result = _run(
        building_map, _query(building_map, as_of="2026-10-24T03:00:02Z", selected_attribute_ids=["sample"])
    )
    assert {"STALE_SOURCE", AMBIGUOUS_LOCATION, MISSING_ATTRIBUTE}.issubset(_codes(result))
    assert result.resolution_status == "stale"
    missing = _run(
        building_map,
        _query(building_map, target_entity_id="sensor-1", as_of="2026-10-24T03:00:02Z"),
        scope_complete=False,
    )
    assert _codes(missing) == {"STALE_SOURCE", SCOPE_INCOMPLETE}
    assert missing.location.status == LOCATION_UNRESOLVED


def test_ambiguous_future_data_keeps_the_time_error() -> None:
    building_map = parse_dt_map(_ambiguous_document())
    result = _run(building_map, _query(building_map, as_of="2026-10-24T02:59:59.999999Z"))
    assert _codes(result) == {AMBIGUOUS_LOCATION, "SOURCE_FROM_FUTURE"}
    assert result.resolution_status == "ambiguous"


def test_requested_attributes_only_keep_known_unknown_and_missing() -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {
        "sample": {"status": "known", "value": False},
        "another": {"status": "unknown", "reason": "not supplied"},
        "secret": {"status": "known", "value": "HIDDEN"},
    }
    building_map = parse_dt_map(document)
    query = _query(
        building_map,
        kind="parents",
        target_entity_id="building-1",
        relation_types=["contains"],
        max_depth=0,
        selected_attribute_ids=["sample", "another"],
    )
    result = _run(building_map, query)
    assert set(result.entities[0].attributes) == {"sample", "another"}
    assert _codes(result) == {UNKNOWN_ATTRIBUTE}
    assert "HIDDEN" not in repr(result)
    assert "secret" in building_map.entities[0].attributes
    result = _run(
        building_map,
        query.model_copy(update={"selected_attribute_ids": ("sample", "another", "absent")}),
        permitted_attribute_ids=["sample", "another", "absent"],
    )
    assert _codes(result) == {UNKNOWN_ATTRIBUTE, MISSING_ATTRIBUTE}


def test_scope_is_checked_before_target_existence_or_kind_issues() -> None:
    building_map = parse_dt_map(_document())
    errors = []
    for target in ("room-1", "hidden-absent"):
        query = _query(
            building_map, target_entity_id=target, kind="dependencies", relation_types=["depends_on"]
        )
        with pytest.raises(GraphQueryError) as rejected:
            _run(building_map, query, permitted_entity_ids=["asset-1"])
        errors.append(rejected.value.to_dict())
    assert errors[0] == errors[1]
    assert DT_PERMISSION_DENIED in str(errors[0])


@pytest.mark.parametrize(
    "overrides",
    [
        {"permitted_relation_types": ["contains"]},
        {"permitted_attribute_ids": []},
    ],
)
def test_denied_relation_scope_or_attribute_never_traverses(overrides: dict[str, object]) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map, selected_attribute_ids=["sample"])
    with pytest.raises(GraphQueryError) as rejected:
        _run(building_map, query, **overrides)
    assert rejected.value.violations[0].code == DT_PERMISSION_DENIED


def test_incomplete_scope_does_not_inspect_hidden_alternatives_or_claim_resolution() -> None:
    building_map = parse_dt_map(_ambiguous_document())
    query = _query(building_map)
    result = _run(
        building_map,
        query,
        permitted_entity_ids=["asset-1", "room-1"],
        permitted_relation_ids=["asset-location"],
        scope_complete=False,
    )
    assert _ids(result) == ("asset-1", "room-1")
    assert _codes(result) == {SCOPE_INCOMPLETE}
    assert result.resolution_status == "unresolved"
    assert result.location.status == LOCATION_UNRESOLVED
    assert "room-2" not in repr(result)
    assert "building-1" not in repr(result)


def test_unavailable_provider_cannot_yield_facts() -> None:
    building_map = parse_dt_map(_document())
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, _query(building_map), scope_provider=SyntheticScopeProvider(None))
    assert rejected.value.violations[0].code == UNTRUSTED_DT_PERMISSION


@pytest.mark.parametrize(
    "changed",
    [
        {"query_id": "other"},
        {"max_depth": 9},
        {"max_nodes": 99},
        {"as_of": "2026-10-24T03:00:00.000001Z"},
        {"selected_attribute_ids": ["sample"]},
        {"target_entity_id": "sensor-1"},
        {
            "map_age_limit": {
                "policy_id": "different",
                "max_age_ms": 1000,
            }
        },
    ],
)
def test_query_access_covers_every_field_of_the_normalized_query(changed: dict[str, object]) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    provider = SyntheticScopeProvider(_scope(building_map, query))
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, _query(building_map, **changed), scope_provider=provider)
    assert rejected.value.violations[0].code == UNTRUSTED_DT_PERMISSION


def test_set_order_and_equivalent_times_keep_the_state_link() -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map, selected_attribute_ids=["sample", "another"])
    equivalent = _query(
        building_map,
        relation_types=["contains", "located_in"],
        selected_attribute_ids=["another", "sample"],
        as_of="2026-10-24T10:00:00+07:00",
    )
    assert query == equivalent
    result = select_graph(
        building_map, equivalent, scope_provider=SyntheticScopeProvider(_scope(building_map, query))
    )
    assert SCOPE_INCOMPLETE not in _codes(result)


@pytest.mark.parametrize(
    "changes",
    [
        {"map_id": "other"},
        {"map_revision": "different_locations"},
        {"value": "0" * 64},
    ],
)
def test_graph_query_recomputes_the_graph_identity_before_using_it(changes: dict[str, object]) -> None:
    building_map = parse_dt_map(_document())
    identity = get_map_identity(building_map).model_copy(update=changes)
    query = _query(building_map).model_copy(update={"map_ref": identity})
    with pytest.raises(GraphQueryError) as rejected:
        _run(building_map, query)
    assert rejected.value.violations[0].code == DT_IDENTITY_MISMATCH


@pytest.mark.parametrize(
    "kind,target,types,depth",
    [
        ("parents", "asset-1", ["contains"], 1),
        ("dependencies", "room-1", ["depends_on"], 1),
        ("location", "asset-1", ["located_in", "contains"], 0),
    ],
)
def test_known_incompatible_query_rejects(
    kind: str, target: str, types: list[str], depth: int
) -> None:
    building_map = parse_dt_map(_document())
    with pytest.raises(GraphQueryError) as rejected:
        _run(
            building_map,
            _query(
                building_map, kind=kind, target_entity_id=target, relation_types=types, max_depth=depth
            ),
        )
    assert rejected.value.violations[0].code == INVALID_DT_QUERY


@pytest.mark.parametrize(
    "changes",
    [
        {"max_nodes": 0},
        {"max_nodes": True},
        {"max_depth": -1},
        {"max_depth": 1.5},
        {"max_depth": 2**53},
        {"as_of": "2026-10-24T03:00:00"},
        {"relation_types": []},
        {"relation_types": ["contains", "contains"]},
        {"selected_attribute_ids": ["sample", "sample"]},
        {"extra": "forbidden"},
        {"kind": "parents", "relation_types": ["located_in"]},
        {"kind": "relations", "relation_types": ["depends_on"], "max_depth": 0},
        {"map_age_limit": {"policy_id": "test", "max_age_ms": None}},
    ],
)
def test_strict_query_fields_and_unsafe_copies_reject(changes: dict[str, object]) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    with pytest.raises(GraphQueryError):
        select_graph(
            building_map,
            query.model_copy(update=changes),
            scope_provider=SyntheticScopeProvider(_scope(building_map, query)),
        )


def test_graph_query_rejects_changed_permissions_and_graph_fields_before_lookup() -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    for changes in (
        {"scope_complete": "true"},
        {"extra": "forbidden"},
        {"permitted_entity_ids": ["asset-1", "asset-1"]},
    ):
        unsafe = _scope(building_map, query).model_copy(update=changes)
        with pytest.raises(GraphQueryError):
            select_graph(building_map, query, scope_provider=SyntheticScopeProvider(unsafe))
    invalid_map = building_map.model_copy(
        update={
            "relations": (building_map.relations[0].model_copy(update={"to_entity_id": "missing"}),)
        }
    )
    with pytest.raises(MapValidationError):
        select_graph(
            invalid_map, query, scope_provider=SyntheticScopeProvider(_scope(building_map, query))
        )
    with pytest.raises(ValidationError):
        SourceAge(status="future", age_ms="-0.000")
    assert SourceAge(status="future", age_ms="-0.001").age_ms == "-0.001"


def test_dependency_search_stops_at_the_node_limit_even_with_a_cycle() -> None:
    document = _document()
    document["relations"] = [
        _relation("a", "depends_on", "asset-1", "device-1"),
        _relation("b", "depends_on", "device-1", "sensor-1"),
        _relation("c", "depends_on", "sensor-1", "asset-1"),
    ]
    building_map = parse_dt_map(document)
    query = _query(
        building_map, kind="dependencies", relation_types=["depends_on"], max_depth=10, max_nodes=3
    )
    result = _run(building_map, query)
    assert _ids(result) == ("asset-1", "device-1", "sensor-1")
    assert len(result.relations) == 3
    assert result.resolution_status == "resolved"
    depth_limited = _run(building_map, query.model_copy(update={"max_depth": 1}))
    assert tuple(r.relation_id for r in depth_limited.relations) == ("a",)
    partial = _run(building_map, query.model_copy(update={"max_nodes": 2}))
    assert _codes(partial) == {"PARTIAL_RESULT"}
    assert len(partial.relations) == 1


def test_breadth_first_search_orders_links_by_id_and_hides_restricted_links() -> None:
    document = _document()
    document["relations"] = [
        _relation("z-edge", "depends_on", "asset-1", "sensor-1"),
        _relation("a-edge", "depends_on", "asset-1", "device-1"),
        _relation("b-edge", "connected_to", "asset-1", "device-1"),
    ]
    building_map = parse_dt_map(document)
    query = _query(
        building_map,
        kind="relations",
        relation_types=["depends_on", "connected_to"],
        max_depth=1,
        max_nodes=2,
    )
    expected = _run(building_map, query)
    assert _ids(expected) == ("asset-1", "device-1")
    assert tuple(r.relation_id for r in expected.relations) == ("a-edge", "b-edge")
    proof_json = expected.model_dump_json()
    assert select_entities_by_kind(expected, {ENTITY_SENSOR}) == ()
    assert _codes(expected) == {MAP_PARTIAL_RESULT}
    assert expected.model_dump_json() == proof_json
    _entities(document).reverse()
    _relations(document).reverse()
    shuffled = parse_dt_map(document)
    assert _run(shuffled, query) == expected
    hidden = _run(building_map, query, permitted_relation_ids=["z-edge"], scope_complete=False)
    assert _ids(hidden) == ("asset-1", "sensor-1")
    assert _codes(hidden) == {SCOPE_INCOMPLETE}


def test_breadth_first_search_stops_at_the_limit_in_a_large_cycle() -> None:
    document = _document()
    asset_ids = ("cycle_start", *(f"cycle_step_{index:04d}" for index in range(1, 1000)))
    document["entities"] = [_entity(asset_id, "asset") for asset_id in asset_ids]
    document["relations"] = [
        _relation(
            f"edge-{index}", "depends_on", asset_ids[index], asset_ids[(index + 1) % len(asset_ids)]
        )
        for index in range(1000)
    ]
    building_map = parse_dt_map(document)
    query = _query(
        building_map,
        kind="dependencies",
        target_entity_id=asset_ids[0],
        relation_types=["depends_on"],
        max_nodes=7,
        max_depth=999,
    )
    result = _run(building_map, query)
    assert _ids(result) == asset_ids[:7]
    assert len(result.relations) == 6
    assert _codes(result) == {"PARTIAL_RESULT"}


def test_source_query_and_returned_selection_are_immutable_detached_values() -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    original = deepcopy(query.model_dump())
    result = _run(building_map, query)
    assert query.model_dump() == original
    assert result.query is not query
    assert result.entities[0] is not building_map.entities[3]
    with pytest.raises(ValidationError):
        result.resolution_status = "stale"
    with pytest.raises(TypeError):
        result.entities[0].attributes["sample"] = building_map.entities[0].attributes.get("sample")
    assert cast(dict[str, object], result.query.model_dump())["query_id"] == "synthetic-query"


def test_forged_scope_extra_storage_is_rejected() -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query)
    object.__setattr__(scope, "__pydantic_extra__", {"trusted": True})
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


def test_ambiguity_prunes_only_proven_candidate_ancestors_with_complete_scope() -> None:
    document = _ambiguous_document()
    _relations(document).append(_relation("candidate-area", "located_in", "asset-1", "area-1"))
    building_map = parse_dt_map(document)
    query = _query(building_map)
    result = _run(building_map, query)
    issue = next(d for d in result.issues if d.code == AMBIGUOUS_LOCATION)
    assert issue.candidate_entity_ids == ("room-1", "room-2")
    assert "area-1" in _ids(result)
    assert {"candidate-area", "asset-location", "candidate-2"}.issubset(
        {relation.relation_id for relation in result.relations}
    )
    # Seeing the candidates without their complete ancestry is not proof of
    # incomparability, even when one authored candidate is also a visible parent.
    limited = _run(building_map, query.model_copy(update={"max_depth": 1}))
    assert _codes(limited) == {DEPTH_INSUFFICIENT}
    assert limited.location.status == LOCATION_UNRESOLVED
    incomplete = _run(building_map, query, scope_complete=False)
    assert _codes(incomplete) == {SCOPE_INCOMPLETE}
    assert incomplete.location.status == LOCATION_UNRESOLVED


@pytest.mark.parametrize(
    "position,field,replacement",
    [
        ("scope", "scope_complete", True),
        ("request", "max_nodes", 1),
        ("map_in_request", "value", "0" * 64),
        ("requested_map_age", "max_age_ms", 999999),
        ("scope-query", "max_nodes", 1),
        ("map_in_access_scope", "value", "0" * 64),
        ("allowed_map_age", "max_age_ms", 999999),
    ],
)
@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_colliding_metadata_never_overrides_declared_or_nested_fields(
    position: str,
    field: str,
    replacement: object,
    metadata: str,
) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query, scope_complete=False)
    target = {
        "scope": scope,
        "request": query,
        "map_in_request": query.map_ref,
        "requested_map_age": query.map_age_limit,
        "scope-query": scope.allowed_query,
        "map_in_access_scope": scope.allowed_query.map_ref,
        "allowed_map_age": scope.allowed_query.map_age_limit,
    }[position]
    original = getattr(target, field)
    object.__setattr__(target, metadata, {field: replacement})
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
    assert getattr(target, field) == original
    assert scope.scope_complete is False


@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
@pytest.mark.parametrize("payload", [[], False, 0, "malformed", {"_private_policy": True}])
def test_malformed_or_nonempty_model_stores_reject_without_raw_errors(
    metadata: str,
    payload: object,
) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query, scope_complete=False)
    object.__setattr__(scope, metadata, payload)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("payload", [[], frozenset(), None, False, {"unregistered"}, {1}])
def test_malformed_field_set_metadata_rejects(payload: object) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query)
    object.__setattr__(scope.allowed_query.map_age_limit, "__pydantic_fields_set__", payload)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize(
    "metadata", ["__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__"]
)
def test_missing_model_metadata_is_a_structured_rejection(metadata: str) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query)
    object.__delattr__(scope, metadata)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("field", ["__pydantic_extra__", "__pydantic_private__", "_unregistered"])
def test_metadata_inserted_as_an_actual_attribute_is_not_silently_removed(field: str) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query)
    vars(scope)[field] = {}
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


def test_source_subclass_declared_and_aliased_fields_are_not_discarded() -> None:
    class ExtendedScope(GraphScope):
        private_grant: StrictBool = Field(alias="grant")

    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = ExtendedScope.model_validate({**_scope(building_map, query).model_dump(), "grant": True})
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert any(violation.loc == ("private_grant",) for violation in rejected.value.violations)


def test_valid_source_alias_and_empty_metadata_keep_registered_values() -> None:
    class AliasedPolicy(MapAgeLimit):
        policy_id: StableId = Field(alias="policy_identifier")

    building_map = parse_dt_map(_document())
    query = _query(building_map)
    policy = AliasedPolicy.model_validate(
        {
            "policy_identifier": query.map_age_limit.policy_id,
            "max_age_ms": query.map_age_limit.max_age_ms,
        }
    )
    incoming = query.model_copy(update={"map_age_limit": policy})
    scope = _scope(building_map, query)
    object.__setattr__(scope, "__pydantic_extra__", {})
    object.__setattr__(scope, "__pydantic_private__", {})
    result = select_graph(building_map, incoming, scope_provider=SyntheticScopeProvider(scope))
    assert result.query == query
    assert result.resolution_status == "resolved"


def test_cyclic_extra_metadata_is_rejected_without_traversing_it() -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query, scope_complete=False)
    cyclic: dict[str, object] = {}
    cyclic["scope_complete"] = cyclic
    object.__setattr__(scope, "__pydantic_extra__", cyclic)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("storage", ["__pydantic_extra__", "__pydantic_private__", "__dict__"])
def test_custom_dictionary_metadata_cannot_execute_during_detachment(storage: str) -> None:
    class MalformedDictionary(dict[str, object]):
        def __bool__(self) -> bool:
            raise AssertionError("metadata methods must not execute")

    building_map = parse_dt_map(_document())
    query = _query(building_map)
    scope = _scope(building_map, query)
    payload = MalformedDictionary(vars(scope) if storage == "__dict__" else {})
    object.__setattr__(scope, storage, payload)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_saved_source_labels_cannot_make_old_data_current_or_change_its_id(
    metadata: str,
) -> None:
    building_map = parse_dt_map(_document())
    query = _query(building_map, as_of="2026-10-24T03:00:02Z")
    scope = _scope(building_map, query)
    original = _run(building_map, query)
    assert original.resolution_status == "stale"
    assert original.source_age.age_ms == "2000.000"
    source_time = building_map.data_as_of
    object.__setattr__(building_map, metadata, {"data_as_of": "2026-10-24T03:00:02.000000Z"})
    with pytest.raises(MapValidationError) as identity_error:
        get_map_identity(building_map)
    with pytest.raises(MapValidationError) as query_error:
        select_graph(building_map, query, scope_provider=SyntheticScopeProvider(scope))
    assert building_map.data_as_of == source_time
    for rejected in (identity_error, query_error):
        assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
