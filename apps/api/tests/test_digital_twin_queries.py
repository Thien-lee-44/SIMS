"""Synthetic correctness fixtures for the internal DT graph query core."""

from copy import deepcopy
from typing import cast

import pytest
from pydantic import Field, StrictBool, ValidationError
from test_digital_twin_snapshot import _document, _entities, _entity, _relation, _relations

from incident_platform.contracts.fields import StableId
from incident_platform.digital_twin import DtSnapshot, DtSnapshotValidationError, parse_dt_snapshot
from incident_platform.digital_twin.query import GraphQueryError, select_graph, snapshot_identity
from incident_platform.digital_twin.query_model import (
    Freshness,
    FreshnessPolicy,
    GraphQuery,
    GraphScope,
    GraphSelection,
    ResolvedLocation,
)


class SyntheticScopeProvider:
    """Test-only composition adapter, never operational grant/policy data."""

    def __init__(self, scope: GraphScope | None) -> None:
        self.scope = scope

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self.scope


def _query(snapshot: DtSnapshot, **overrides: object) -> GraphQuery:
    fields: dict[str, object] = {
        "query_id": "synthetic-query",
        "snapshot": snapshot_identity(snapshot),
        "kind": "location",
        "target_entity_id": "asset-1",
        "relation_types": ["located_in", "contains"],
        "selected_attribute_ids": [],
        "max_depth": 10,
        "max_nodes": 100,
        "as_of": "2026-10-24T03:00:00Z",
        "freshness_policy": {
            "policy_id": "synthetic-freshness",
            "policy_version": "r1",
            "max_age_ms": 1000,
        },
    }
    fields.update(overrides)
    return GraphQuery.model_validate(fields)


def _scope(snapshot: DtSnapshot, query: GraphQuery, **overrides: object) -> GraphScope:
    fields: dict[str, object] = {
        "bound_query": query,
        "permitted_entity_ids": [e.entity_id for e in snapshot.entities],
        "permitted_relation_ids": [r.relation_id for r in snapshot.relations],
        "permitted_relation_types": ["located_in", "contains", "depends_on", "connected_to"],
        "permitted_attribute_ids": ["sample", "another", "secret"],
        "scope_complete": True,
    }
    fields.update(overrides)
    return GraphScope.model_validate(fields)


def _run(snapshot: DtSnapshot, query: GraphQuery, **scope_overrides: object) -> GraphSelection:
    return select_graph(
        snapshot,
        query,
        scope_provider=SyntheticScopeProvider(_scope(snapshot, query, **scope_overrides)),
    )


def _codes(result: GraphSelection) -> set[str]:
    return {diagnostic.code for diagnostic in result.diagnostics}


def _ids(result: GraphSelection) -> tuple[str, ...]:
    return tuple(entity.entity_id for entity in result.entities)


def test_location_selects_target_and_full_ancestry_with_source_identity() -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    result = _run(snapshot, query)
    assert _ids(result) == ("asset-1", "room-1", "area-1", "building-1")
    assert isinstance(result.location, ResolvedLocation)
    assert result.location.entity_id == "room-1"
    assert result.resolution_status == "resolved"
    assert result.diagnostics == ()
    assert result.snapshot_data_as_of == snapshot.data_as_of
    assert result.query.snapshot == snapshot_identity(snapshot)
    assert snapshot.entities[0].attributes == {}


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
    snapshot = parse_dt_snapshot(_document())
    result = _run(
        snapshot,
        _query(snapshot, kind=kind, target_entity_id=target, relation_types=types, max_depth=depth),
    )
    assert _ids(result) == expected
    assert result.resolution_status == "resolved"
    assert result.location.status == "not_requested"
    assert not _codes(result)


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_location_on_location_entity_requires_complete_visible_ancestry(depth: int) -> None:
    snapshot = parse_dt_snapshot(_document())
    result = _run(snapshot, _query(snapshot, target_entity_id="room-1", max_depth=depth))
    if depth < 2:
        assert _codes(result) == {"DEPTH_INSUFFICIENT"}
        assert result.location.status == "unresolved"
    else:
        assert result.location.status == "resolved"
    root = _run(snapshot, _query(snapshot, target_entity_id="building-1", max_depth=0))
    assert root.location.status == "resolved"


@pytest.mark.parametrize(
    "depth,nodes,codes",
    [
        (1, 100, {"DEPTH_INSUFFICIENT"}),
        (10, 1, {"PARTIAL_RESULT"}),
        (1, 2, {"DEPTH_INSUFFICIENT"}),
        (10, 3, {"PARTIAL_RESULT"}),
    ],
)
def test_incomplete_location_prefix_never_claims_resolution(
    depth: int, nodes: int, codes: set[str]
) -> None:
    snapshot = parse_dt_snapshot(_document())
    result = _run(snapshot, _query(snapshot, max_depth=depth, max_nodes=nodes))
    assert _codes(result) == codes
    assert result.location.status == "unresolved"
    assert result.resolution_status == "unresolved"
    assert len(result.entities) <= nodes


def test_multiple_chain_candidates_choose_most_specific_not_first_authored() -> None:
    document = _document()
    _relations(document).append(_relation("candidate-area", "located_in", "asset-1", "area-1"))
    snapshot = parse_dt_snapshot(document)
    result = _run(snapshot, _query(snapshot))
    assert isinstance(result.location, ResolvedLocation)
    assert result.location.entity_id == "room-1"
    cut = _run(snapshot, _query(snapshot, max_depth=1))
    assert cut.location.status == "unresolved"
    assert "DEPTH_INSUFFICIENT" in _codes(cut)


def _ambiguous_document() -> dict[str, object]:
    document = _document()
    _entities(document).append(_entity("room-2", "room"))
    _relations(document).append(_relation("candidate-2", "located_in", "asset-1", "room-2"))
    return document


def test_ambiguous_complete_location_retains_all_candidates() -> None:
    snapshot = parse_dt_snapshot(_ambiguous_document())
    result = _run(snapshot, _query(snapshot))
    assert result.resolution_status == "ambiguous"
    assert result.location.status == "ambiguous"
    diagnostic = next(d for d in result.diagnostics if d.code == "AMBIGUOUS_LOCATION")
    assert diagnostic.candidate_entity_ids == ("room-1", "room-2")
    for overrides in ({"max_nodes": 2}, {"max_depth": 1}):
        partial = _run(snapshot, _query(snapshot, **overrides))
        assert partial.location.status == "unresolved"
        assert "AMBIGUOUS_LOCATION" not in _codes(partial)


def test_missing_target_and_missing_location_are_explicit_and_distinct() -> None:
    snapshot = parse_dt_snapshot(_document())
    missing_query = _query(snapshot, target_entity_id="absent", selected_attribute_ids=["sample"])
    result = _run(snapshot, missing_query, permitted_entity_ids=["absent"])
    assert _codes(result) == {"MISSING_TARGET"}
    assert result.entities == ()
    assert result.relations == ()
    assert result.location.status == "unresolved"
    missing_location = _run(snapshot, _query(snapshot, target_entity_id="sensor-1"))
    assert _codes(missing_location) == {"MISSING_LOCATION"}


@pytest.mark.parametrize(
    "as_of,age,status,codes",
    [
        ("2026-10-24T03:00:00Z", "0.000", "fresh", set()),
        ("2026-10-24T03:00:00.000001Z", "0.001", "fresh", set()),
        ("2026-10-24T03:00:01Z", "1000.000", "fresh", set()),
        ("2026-10-24T03:00:01.000001Z", "1000.001", "stale", {"STALE_SOURCE"}),
        ("2026-10-24T02:59:59.999999Z", "-0.001", "future", {"SOURCE_FROM_FUTURE"}),
        ("2026-10-23T03:00:00Z", "-86400000.000", "future", {"SOURCE_FROM_FUTURE"}),
    ],
)
def test_exact_microsecond_freshness_without_float_or_clock(
    as_of: str, age: str, status: str, codes: set[str]
) -> None:
    snapshot = parse_dt_snapshot(_document())
    result = _run(snapshot, _query(snapshot, as_of=as_of))
    assert result.freshness.age_ms == age
    assert result.freshness.status == status
    assert _codes(result) == codes
    assert result.resolution_status == (
        "resolved" if status == "fresh" else "stale" if status == "stale" else "unresolved"
    )
    assert result.location.status == "resolved"


def test_stale_ambiguous_missing_and_incomplete_diagnostics_are_independent() -> None:
    snapshot = parse_dt_snapshot(_ambiguous_document())
    result = _run(
        snapshot, _query(snapshot, as_of="2026-10-24T03:00:02Z", selected_attribute_ids=["sample"])
    )
    assert {"STALE_SOURCE", "AMBIGUOUS_LOCATION", "MISSING_ATTRIBUTE"}.issubset(_codes(result))
    assert result.resolution_status == "stale"
    missing = _run(
        snapshot,
        _query(snapshot, target_entity_id="sensor-1", as_of="2026-10-24T03:00:02Z"),
        scope_complete=False,
    )
    assert _codes(missing) == {"STALE_SOURCE", "SCOPE_INCOMPLETE"}
    assert missing.location.status == "unresolved"


def test_future_ambiguous_precedence_preserves_future_diagnostic() -> None:
    snapshot = parse_dt_snapshot(_ambiguous_document())
    result = _run(snapshot, _query(snapshot, as_of="2026-10-24T02:59:59.999999Z"))
    assert _codes(result) == {"AMBIGUOUS_LOCATION", "SOURCE_FROM_FUTURE"}
    assert result.resolution_status == "ambiguous"


def test_requested_attributes_only_preserve_known_unknown_and_missing() -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {
        "sample": {"status": "known", "value": False},
        "another": {"status": "unknown", "reason": "not supplied"},
        "secret": {"status": "known", "value": "HIDDEN"},
    }
    snapshot = parse_dt_snapshot(document)
    query = _query(
        snapshot,
        kind="parents",
        target_entity_id="building-1",
        relation_types=["contains"],
        max_depth=0,
        selected_attribute_ids=["sample", "another"],
    )
    result = _run(snapshot, query)
    assert set(result.entities[0].attributes) == {"sample", "another"}
    assert _codes(result) == {"UNKNOWN_ATTRIBUTE"}
    assert "HIDDEN" not in repr(result)
    assert "secret" in snapshot.entities[0].attributes
    result = _run(
        snapshot,
        query.model_copy(update={"selected_attribute_ids": ("sample", "another", "absent")}),
        permitted_attribute_ids=["sample", "another", "absent"],
    )
    assert _codes(result) == {"UNKNOWN_ATTRIBUTE", "MISSING_ATTRIBUTE"}


def test_scope_is_checked_before_target_existence_or_kind_diagnostics() -> None:
    snapshot = parse_dt_snapshot(_document())
    errors = []
    for target in ("room-1", "hidden-absent"):
        query = _query(
            snapshot, target_entity_id=target, kind="dependencies", relation_types=["depends_on"]
        )
        with pytest.raises(GraphQueryError) as rejected:
            _run(snapshot, query, permitted_entity_ids=["asset-1"])
        errors.append(rejected.value.to_dict())
    assert errors[0] == errors[1]
    assert "DT_PERMISSION_DENIED" in str(errors[0])


@pytest.mark.parametrize(
    "overrides",
    [
        {"permitted_relation_types": ["contains"]},
        {"permitted_attribute_ids": []},
    ],
)
def test_denied_relation_scope_or_attribute_never_traverses(overrides: dict[str, object]) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot, selected_attribute_ids=["sample"])
    with pytest.raises(GraphQueryError) as rejected:
        _run(snapshot, query, **overrides)
    assert rejected.value.violations[0].code == "DT_PERMISSION_DENIED"


def test_incomplete_scope_does_not_inspect_hidden_alternatives_or_claim_resolution() -> None:
    snapshot = parse_dt_snapshot(_ambiguous_document())
    query = _query(snapshot)
    result = _run(
        snapshot,
        query,
        permitted_entity_ids=["asset-1", "room-1"],
        permitted_relation_ids=["asset-location"],
        scope_complete=False,
    )
    assert _ids(result) == ("asset-1", "room-1")
    assert _codes(result) == {"SCOPE_INCOMPLETE"}
    assert result.resolution_status == "unresolved"
    assert result.location.status == "unresolved"
    assert "room-2" not in repr(result)
    assert "building-1" not in repr(result)


def test_unavailable_provider_cannot_yield_facts() -> None:
    snapshot = parse_dt_snapshot(_document())
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, _query(snapshot), scope_provider=SyntheticScopeProvider(None))
    assert rejected.value.violations[0].code == "UNTRUSTED_DT_PERMISSION"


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
            "freshness_policy": {
                "policy_id": "different",
                "policy_version": "r1",
                "max_age_ms": 1000,
            }
        },
    ],
)
def test_entire_normalized_query_is_bound_to_scope(changed: dict[str, object]) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    provider = SyntheticScopeProvider(_scope(snapshot, query))
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, _query(snapshot, **changed), scope_provider=provider)
    assert rejected.value.violations[0].code == "UNTRUSTED_DT_PERMISSION"


def test_equivalent_set_order_and_timezone_do_not_change_normalized_binding() -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot, selected_attribute_ids=["sample", "another"])
    equivalent = _query(
        snapshot,
        relation_types=["contains", "located_in"],
        selected_attribute_ids=["another", "sample"],
        as_of="2026-10-24T10:00:00+07:00",
    )
    assert query == equivalent
    result = select_graph(
        snapshot, equivalent, scope_provider=SyntheticScopeProvider(_scope(snapshot, query))
    )
    assert "SCOPE_INCOMPLETE" not in _codes(result)


@pytest.mark.parametrize(
    "changes",
    [
        {"dt_snapshot_id": "other"},
        {"dt_snapshot_version": "r2"},
        {"value": "0" * 64},
    ],
)
def test_exact_snapshot_identity_is_recomputed(changes: dict[str, object]) -> None:
    snapshot = parse_dt_snapshot(_document())
    identity = snapshot_identity(snapshot).model_copy(update=changes)
    query = _query(snapshot).model_copy(update={"snapshot": identity})
    with pytest.raises(GraphQueryError) as rejected:
        _run(snapshot, query)
    assert rejected.value.violations[0].code == "DT_IDENTITY_MISMATCH"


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
    snapshot = parse_dt_snapshot(_document())
    with pytest.raises(GraphQueryError) as rejected:
        _run(
            snapshot,
            _query(
                snapshot, kind=kind, target_entity_id=target, relation_types=types, max_depth=depth
            ),
        )
    assert rejected.value.violations[0].code == "INVALID_DT_QUERY"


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
        {"freshness_policy": {"policy_id": "test", "policy_version": "r1", "max_age_ms": None}},
    ],
)
def test_strict_query_fields_and_unsafe_copies_reject(changes: dict[str, object]) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    with pytest.raises(GraphQueryError):
        select_graph(
            snapshot,
            query.model_copy(update=changes),
            scope_provider=SyntheticScopeProvider(_scope(snapshot, query)),
        )


def test_unsafe_scope_and_snapshot_mutations_reject_before_computation() -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    for changes in (
        {"scope_complete": "true"},
        {"extra": "forbidden"},
        {"permitted_entity_ids": ["asset-1", "asset-1"]},
    ):
        unsafe = _scope(snapshot, query).model_copy(update=changes)
        with pytest.raises(GraphQueryError):
            select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(unsafe))
    unsafe_snapshot = snapshot.model_copy(
        update={
            "relations": (snapshot.relations[0].model_copy(update={"to_entity_id": "missing"}),)
        }
    )
    with pytest.raises(DtSnapshotValidationError):
        select_graph(
            unsafe_snapshot, query, scope_provider=SyntheticScopeProvider(_scope(snapshot, query))
        )
    with pytest.raises(ValidationError):
        Freshness(status="future", age_ms="-0.000")
    assert Freshness(status="future", age_ms="-0.001").age_ms == "-0.001"


def test_dependency_cycle_termination_relations_scope_and_exact_node_bound() -> None:
    document = _document()
    document["relations"] = [
        _relation("a", "depends_on", "asset-1", "device-1"),
        _relation("b", "depends_on", "device-1", "sensor-1"),
        _relation("c", "depends_on", "sensor-1", "asset-1"),
    ]
    snapshot = parse_dt_snapshot(document)
    query = _query(
        snapshot, kind="dependencies", relation_types=["depends_on"], max_depth=10, max_nodes=3
    )
    result = _run(snapshot, query)
    assert _ids(result) == ("asset-1", "device-1", "sensor-1")
    assert len(result.relations) == 3
    assert result.resolution_status == "resolved"
    bounded = _run(snapshot, query.model_copy(update={"max_depth": 1}))
    assert tuple(r.relation_id for r in bounded.relations) == ("a",)
    partial = _run(snapshot, query.model_copy(update={"max_nodes": 2}))
    assert _codes(partial) == {"PARTIAL_RESULT"}
    assert len(partial.relations) == 1


def test_breadth_first_order_relation_ties_and_hidden_edges_are_deterministic() -> None:
    document = _document()
    document["relations"] = [
        _relation("z-edge", "depends_on", "asset-1", "sensor-1"),
        _relation("a-edge", "depends_on", "asset-1", "device-1"),
        _relation("b-edge", "connected_to", "asset-1", "device-1"),
    ]
    snapshot = parse_dt_snapshot(document)
    query = _query(
        snapshot,
        kind="relations",
        relation_types=["depends_on", "connected_to"],
        max_depth=1,
        max_nodes=2,
    )
    expected = _run(snapshot, query)
    assert _ids(expected) == ("asset-1", "device-1")
    assert tuple(r.relation_id for r in expected.relations) == ("a-edge", "b-edge")
    assert _codes(expected) == {"PARTIAL_RESULT"}
    _entities(document).reverse()
    _relations(document).reverse()
    shuffled = parse_dt_snapshot(document)
    assert _run(shuffled, query) == expected
    hidden = _run(snapshot, query, permitted_relation_ids=["z-edge"], scope_complete=False)
    assert _ids(hidden) == ("asset-1", "sensor-1")
    assert _codes(hidden) == {"SCOPE_INCOMPLETE"}


def test_large_cyclic_dependency_graph_obeys_breadth_first_bound() -> None:
    document = _document()
    document["entities"] = [_entity(f"asset-{index:04d}", "asset") for index in range(1000)]
    document["relations"] = [
        _relation(
            f"edge-{index}", "depends_on", f"asset-{index:04d}", f"asset-{(index + 1) % 1000:04d}"
        )
        for index in range(1000)
    ]
    snapshot = parse_dt_snapshot(document)
    query = _query(
        snapshot,
        kind="dependencies",
        target_entity_id="asset-0000",
        relation_types=["depends_on"],
        max_nodes=7,
        max_depth=999,
    )
    result = _run(snapshot, query)
    assert _ids(result) == tuple(f"asset-{index:04d}" for index in range(7))
    assert len(result.relations) == 6
    assert _codes(result) == {"PARTIAL_RESULT"}


def test_source_query_and_returned_selection_are_immutable_detached_values() -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    original = deepcopy(query.model_dump())
    result = _run(snapshot, query)
    assert query.model_dump() == original
    assert result.query is not query
    assert result.entities[0] is not snapshot.entities[3]
    with pytest.raises(ValidationError):
        result.resolution_status = "stale"
    with pytest.raises(TypeError):
        result.entities[0].attributes["sample"] = snapshot.entities[0].attributes.get("sample")
    assert cast(dict[str, object], result.query.model_dump())["query_id"] == "synthetic-query"


def test_forged_scope_extra_storage_is_rejected() -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query)
    object.__setattr__(scope, "__pydantic_extra__", {"trusted": True})
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


def test_ambiguity_prunes_only_proven_candidate_ancestors_with_complete_scope() -> None:
    document = _ambiguous_document()
    _relations(document).append(_relation("candidate-area", "located_in", "asset-1", "area-1"))
    snapshot = parse_dt_snapshot(document)
    query = _query(snapshot)
    result = _run(snapshot, query)
    diagnostic = next(d for d in result.diagnostics if d.code == "AMBIGUOUS_LOCATION")
    assert diagnostic.candidate_entity_ids == ("room-1", "room-2")
    assert "area-1" in _ids(result)
    assert {"candidate-area", "asset-location", "candidate-2"}.issubset(
        {relation.relation_id for relation in result.relations}
    )
    # Seeing the candidates without their complete ancestry is not proof of
    # incomparability, even when one authored candidate is also a visible parent.
    limited = _run(snapshot, query.model_copy(update={"max_depth": 1}))
    assert _codes(limited) == {"DEPTH_INSUFFICIENT"}
    assert limited.location.status == "unresolved"
    incomplete = _run(snapshot, query, scope_complete=False)
    assert _codes(incomplete) == {"SCOPE_INCOMPLETE"}
    assert incomplete.location.status == "unresolved"


@pytest.mark.parametrize(
    "position,field,replacement",
    [
        ("scope", "scope_complete", True),
        ("request", "max_nodes", 1),
        ("request-snapshot", "value", "0" * 64),
        ("request-freshness", "max_age_ms", 999999),
        ("scope-query", "max_nodes", 1),
        ("scope-snapshot", "value", "0" * 64),
        ("scope-freshness", "max_age_ms", 999999),
    ],
)
@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_colliding_metadata_never_overrides_declared_or_nested_fields(
    position: str,
    field: str,
    replacement: object,
    metadata: str,
) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query, scope_complete=False)
    target = {
        "scope": scope,
        "request": query,
        "request-snapshot": query.snapshot,
        "request-freshness": query.freshness_policy,
        "scope-query": scope.bound_query,
        "scope-snapshot": scope.bound_query.snapshot,
        "scope-freshness": scope.bound_query.freshness_policy,
    }[position]
    original = getattr(target, field)
    object.__setattr__(target, metadata, {field: replacement})
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
    assert getattr(target, field) == original
    assert scope.scope_complete is False


@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
@pytest.mark.parametrize("payload", [[], False, 0, "malformed", {"_private_policy": True}])
def test_malformed_or_nonempty_model_stores_reject_without_raw_errors(
    metadata: str,
    payload: object,
) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query, scope_complete=False)
    object.__setattr__(scope, metadata, payload)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("payload", [[], frozenset(), None, False, {"unregistered"}, {1}])
def test_malformed_field_set_metadata_rejects(payload: object) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query)
    object.__setattr__(scope.bound_query.freshness_policy, "__pydantic_fields_set__", payload)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize(
    "metadata", ["__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__"]
)
def test_missing_model_metadata_is_a_structured_rejection(metadata: str) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query)
    object.__delattr__(scope, metadata)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("field", ["__pydantic_extra__", "__pydantic_private__", "_unregistered"])
def test_metadata_inserted_as_an_actual_attribute_is_not_silently_removed(field: str) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query)
    vars(scope)[field] = {}
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


def test_source_subclass_declared_and_aliased_fields_are_not_discarded() -> None:
    class ExtendedScope(GraphScope):
        private_grant: StrictBool = Field(alias="grant")

    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = ExtendedScope.model_validate({**_scope(snapshot, query).model_dump(), "grant": True})
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert any(violation.loc == ("private_grant",) for violation in rejected.value.violations)


def test_valid_source_alias_and_empty_metadata_preserve_registered_values() -> None:
    class AliasedPolicy(FreshnessPolicy):
        policy_id: StableId = Field(alias="policy_identifier")

    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    policy = AliasedPolicy.model_validate(
        {
            "policy_identifier": query.freshness_policy.policy_id,
            "policy_version": query.freshness_policy.policy_version,
            "max_age_ms": query.freshness_policy.max_age_ms,
        }
    )
    incoming = query.model_copy(update={"freshness_policy": policy})
    scope = _scope(snapshot, query)
    object.__setattr__(scope, "__pydantic_extra__", {})
    object.__setattr__(scope, "__pydantic_private__", {})
    result = select_graph(snapshot, incoming, scope_provider=SyntheticScopeProvider(scope))
    assert result.query == query
    assert result.resolution_status == "resolved"


def test_cyclic_extra_metadata_is_rejected_without_traversing_it() -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query, scope_complete=False)
    cyclic: dict[str, object] = {}
    cyclic["scope_complete"] = cyclic
    object.__setattr__(scope, "__pydantic_extra__", cyclic)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("storage", ["__pydantic_extra__", "__pydantic_private__", "__dict__"])
def test_custom_dictionary_metadata_cannot_execute_during_detachment(storage: str) -> None:
    class MalformedDictionary(dict[str, object]):
        def __bool__(self) -> bool:
            raise AssertionError("metadata methods must not execute")

    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot)
    scope = _scope(snapshot, query)
    payload = MalformedDictionary(vars(scope) if storage == "__dict__" else {})
    object.__setattr__(scope, storage, payload)
    with pytest.raises(GraphQueryError) as rejected:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_retained_source_metadata_cannot_refresh_stale_data_or_create_new_identity(
    metadata: str,
) -> None:
    snapshot = parse_dt_snapshot(_document())
    query = _query(snapshot, as_of="2026-10-24T03:00:02Z")
    scope = _scope(snapshot, query)
    original = _run(snapshot, query)
    assert original.resolution_status == "stale"
    assert original.freshness.age_ms == "2000.000"
    source_time = snapshot.data_as_of
    object.__setattr__(snapshot, metadata, {"data_as_of": "2026-10-24T03:00:02.000000Z"})
    with pytest.raises(DtSnapshotValidationError) as identity_error:
        snapshot_identity(snapshot)
    with pytest.raises(DtSnapshotValidationError) as query_error:
        select_graph(snapshot, query, scope_provider=SyntheticScopeProvider(scope))
    assert snapshot.data_as_of == source_time
    for rejected in (identity_error, query_error):
        assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
