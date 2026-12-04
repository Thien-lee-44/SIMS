"""Check the Digital Twin map fields and saved bytes."""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
from typing import cast

import pytest
import rfc8785
from pydantic import BaseModel, Field, StrictBool, ValidationError

from incident_platform.contracts.errors import (
    BLANK_TEXT,
    INVALID_JSON_VALUE,
    INVALID_UNICODE,
    NOT_AN_OBJECT,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.map_check_codes import (
    CONTAINMENT_CYCLE,
    DUPLICATE_RELATION_ASSERTION,
    INVALID_DT_RELATION,
    MULTIPLE_CONTAINMENT_PARENTS,
)
from incident_platform.contracts.reply_check_codes import (
    DUPLICATE_COMPONENT_ID,
    INVALID_DT_REFERENCE,
)
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    INVALID_JSON,
    JSON_TOO_DEEP,
    NON_FINITE_NUMBER,
    UNSAFE_INTEGER,
    InvalidJsonError,
)
from incident_platform.digital_twin import (
    DigitalTwinMap,
    Entity,
    KnownAttribute,
    MapValidationError,
    Relation,
    SourceCitation,
    dt_map_hash_bytes,
    dump_dt_map,
    hash_dt_map,
    load_dt_map_json,
    parse_dt_map,
)


def _sources() -> list[dict[str, object]]:
    return [{"source_id": "synthetic-source", "source_revision": "sample_source_notes", "record_ref": "test-only"}]


def _entity(identity: str, kind: str) -> dict[str, object]:
    return {
        "entity_id": identity,
        "kind": kind,
        "label": f"Synthetic {identity}",
        "attributes": {},
        "sources": _sources(),
    }


def _relation(identity: str, kind: str, source: str, target: str) -> dict[str, object]:
    return {
        "relation_id": identity,
        "kind": kind,
        "from_entity_id": source,
        "to_entity_id": target,
        "sources": _sources(),
    }


def _document() -> dict[str, object]:
    return {
        "schema_id": "building_map",
        "map_id": "synthetic-dt",
        "map_revision": "sample_locations",
        "data_as_of": "2026-10-24T10:00:00+07:00",
        "sources": _sources(),
        "entities": [
            _entity("building-1", "building"),
            _entity("area-1", "area"),
            _entity("room-1", "room"),
            _entity("asset-1", "asset"),
            _entity("device-1", "device"),
            _entity("sensor-1", "sensor"),
        ],
        "relations": [
            _relation("contains-area", "contains", "building-1", "area-1"),
            _relation("contains-room", "contains", "area-1", "room-1"),
            _relation("asset-location", "located_in", "asset-1", "room-1"),
            _relation("dependency", "depends_on", "asset-1", "device-1"),
            _relation("connection", "connected_to", "device-1", "sensor-1"),
        ],
    }


def _entities(document: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], document["entities"])


def _relations(document: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], document["relations"])


def _codes(document: object) -> set[str]:
    with pytest.raises(MapValidationError) as rejected:
        parse_dt_map(document)
    serialized = rejected.value.to_dict()
    assert serialized["schema_id"] == "building_map"
    assert serialized["violations"]
    return {violation.code for violation in rejected.value.violations}


def test_exact_round_trip_normalizes_declared_time_only() -> None:
    document = _document()
    _entities(document)[0]["label"] = "  e\u0301  "
    building_map = load_dt_map_json(json.dumps(document).encode())
    assert building_map.data_as_of == "2026-10-24T03:00:00.000000Z"
    assert building_map.entities[0].label == "  e\u0301  "
    expected = deepcopy(document)
    expected["data_as_of"] = building_map.data_as_of
    assert dump_dt_map(building_map) == expected
    assert load_dt_map_json(json.dumps(dump_dt_map(building_map))) == building_map


@pytest.mark.parametrize("value", [True, False, 0, -12, 1.25, -0.0, 2**53 - 1, "  text  "])
def test_known_scalar_keeps_exact_domain_type(value: object) -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {"sample": {"status": "known", "value": value}}
    building_map = parse_dt_map(document)
    attribute = building_map.entities[0].attributes["sample"]
    assert isinstance(attribute, KnownAttribute)
    assert attribute.value == value
    assert type(attribute.value) is type(value)


def test_unknown_absent_and_known_false_are_different() -> None:
    document = _document()
    identities = []
    for attributes in (
        {},
        {"sample": {"status": "unknown", "reason": "source unavailable"}},
        {"sample": {"status": "known", "value": False}},
    ):
        _entities(document)[0]["attributes"] = attributes
        identities.append(hash_dt_map(parse_dt_map(document)).value)
    assert len(set(identities)) == 3


@pytest.mark.parametrize(
    "value,code",
    [
        (None, INVALID_JSON_VALUE),
        ([], INVALID_JSON_VALUE),
        ({}, INVALID_JSON_VALUE),
        (float("nan"), NON_FINITE_NUMBER),
        (float("inf"), NON_FINITE_NUMBER),
        (2**53, UNSAFE_INTEGER),
        (1e20, UNSAFE_INTEGER),
        (" ", BLANK_TEXT),
        ("\ud800", INVALID_UNICODE),
    ],
)
def test_invalid_known_values_reject(value: object, code: str) -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {"sample": {"status": "known", "value": value}}
    assert code in _codes(document)


@pytest.mark.parametrize(
    "attribute",
    [
        {"status": "known"},
        {"status": "known", "value": True, "reason": "extra"},
        {"status": "unknown"},
        {"status": "unknown", "reason": " "},
        {"status": "unknown", "reason": "test", "value": False},
        {"status": "other", "reason": "test"},
        None,
    ],
)
def test_attribute_variants_have_exact_shape(attribute: object) -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {"sample": attribute}
    assert _codes(document)


@pytest.mark.parametrize(
    "field,value",
    [
        ("map_id", " bad"),
        ("map_revision", None),
        ("data_as_of", "2026-10-24T03:00:00"),
        ("data_as_of", "2026-10-24T03:00:00.0000001Z"),
        ("data_as_of", "2026-10-24T03:00:00-00:00"),
        ("sources", []),
        ("sources", None),
        ("entities", None),
        ("relations", None),
        ("extra", "ignored?"),
    ],
)
def test_graph_reader_rejects_invalid_fields_and_times(field: str, value: object) -> None:
    document = _document()
    document[field] = value
    assert _codes(document)


@pytest.mark.parametrize(
    "field",
    [
        "map_id",
        "map_revision",
        "data_as_of",
        "sources",
        "entities",
        "relations",
    ],
)
def test_every_source_field_is_required(field: str) -> None:
    document = _document()
    del document[field]
    assert "missing" in _codes(document)


@pytest.mark.parametrize(
    "field,value",
    [
        ("entity_id", "bad/id"),
        ("kind", "campus"),
        ("label", " "),
        ("attributes", {"bad/key": {"status": "known", "value": True}}),
        ("sources", []),
        ("extra", "forbidden"),
    ],
)
def test_graph_reader_rejects_entities_with_invalid_fields(field: str, value: object) -> None:
    document = _document()
    _entities(document)[0][field] = value
    assert _codes(document)


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_id", "bad/id"),
        ("source_revision", None),
        ("record_ref", " "),
        ("record_ref", "\ud800"),
        ("extra", "forbidden"),
    ],
)
def test_graph_reader_rejects_source_details_with_invalid_fields(field: str, value: object) -> None:
    document = _document()
    citation = cast(list[dict[str, object]], document["sources"])[0]
    citation[field] = value
    assert _codes(document)


@pytest.mark.parametrize(
    "change,code",
    [
        ({"schema_id": "dt_context"}, "literal_error"),
        ({"schema_id": None}, "literal_error"),
        ({"schema_version": "unexpected_format"}, "extra_forbidden"),
    ],
)
def test_map_reader_checks_kind_and_current_fields(change: dict[str, object], code: str) -> None:
    document = _document()
    document.update(change)
    assert _codes(document) == {code}


def test_required_fields_and_nonobject_get_clear_errors() -> None:
    assert "missing" in _codes({"schema_id": "building_map"})
    assert _codes([]) == {NOT_AN_OBJECT}


@pytest.mark.parametrize(
    "raw,code",
    [
        ('{"schema_version":"unexpected_format","schema_version":"unexpected_format"}', DUPLICATE_JSON_KEY),
        ('{"value":NaN}', NON_FINITE_NUMBER),
        ('{"value":9007199254740992}', UNSAFE_INTEGER),
        ('{"value":1e20}', UNSAFE_INTEGER),
        ('{"value":"\\ud800"}', INVALID_UNICODE),
        (b"\xff", INVALID_JSON),
        ("\ufeff{}", INVALID_JSON),
        ("[" * 65 + "0" + "]" * 65, JSON_TOO_DEEP),
        ("{", INVALID_JSON),
    ],
)
def test_strict_json_reader_rejects_invalid_input(raw: str | bytes, code: str) -> None:
    with pytest.raises(InvalidJsonError) as rejected:
        load_dt_map_json(raw)
    assert rejected.value.code == code


@pytest.mark.parametrize("namespace", ["entities", "relations"])
def test_duplicate_ids_reject_even_with_unequal_payloads(namespace: str) -> None:
    document = _document()
    values = cast(list[dict[str, object]], document[namespace])
    duplicate = deepcopy(values[0])
    if namespace == "entities":
        duplicate["label"] = "different label"
    else:
        duplicate["to_entity_id"] = "room-1"
    values.append(duplicate)
    assert DUPLICATE_COMPONENT_ID in _codes(document)


def test_entity_and_relation_ids_use_distinct_namespaces() -> None:
    document = _document()
    _relations(document)[0]["relation_id"] = "building-1"
    assert parse_dt_map(document).relations[0].relation_id == "building-1"


@pytest.mark.parametrize("endpoint", ["from_entity_id", "to_entity_id"])
def test_unresolved_reference_is_rejected_not_repaired(endpoint: str) -> None:
    document = _document()
    _relations(document)[0][endpoint] = "missing"
    assert INVALID_DT_REFERENCE in _codes(document)


@pytest.mark.parametrize("kind", ["contains", "located_in", "depends_on", "connected_to"])
def test_self_loops_reject_for_every_kind(kind: str) -> None:
    document = _document()
    document["relations"] = [_relation("self", kind, "asset-1", "asset-1")]
    assert INVALID_DT_RELATION in _codes(document)


@pytest.mark.parametrize(
    "kind,source,target",
    [
        ("contains", "building-1", "area-1"),
        ("contains", "building-1", "room-1"),
        ("contains", "area-1", "room-1"),
        ("located_in", "asset-1", "building-1"),
        ("located_in", "device-1", "area-1"),
        ("located_in", "sensor-1", "room-1"),
        ("depends_on", "sensor-1", "asset-1"),
        ("connected_to", "asset-1", "sensor-1"),
    ],
)
def test_graph_reader_accepts_relations_between_allowed_entity_types(kind: str, source: str, target: str) -> None:
    document = _document()
    document["relations"] = [_relation("valid", kind, source, target)]
    assert len(parse_dt_map(document).relations) == 1


@pytest.mark.parametrize(
    "kind,source,target",
    [
        ("contains", "room-1", "area-1"),
        ("contains", "area-1", "building-1"),
        ("contains", "building-1", "device-1"),
        ("located_in", "room-1", "asset-1"),
        ("located_in", "asset-1", "sensor-1"),
        ("depends_on", "room-1", "asset-1"),
        ("depends_on", "asset-1", "room-1"),
        ("connected_to", "building-1", "device-1"),
    ],
)
def test_graph_reader_rejects_relations_between_disallowed_entity_types(kind: str, source: str, target: str) -> None:
    document = _document()
    document["relations"] = [_relation("invalid", kind, source, target)]
    assert INVALID_DT_RELATION in _codes(document)


def test_multiple_containment_parents_reject() -> None:
    document = _document()
    _relations(document).append(_relation("another-parent", "contains", "building-1", "room-1"))
    assert MULTIPLE_CONTAINMENT_PARENTS in _codes(document)


def test_graph_rejects_containment_cycles_and_keeps_dependency_cycles() -> None:
    document = _document()
    _entities(document).append(_entity("area-2", "area"))
    document["relations"] = [
        _relation("a", "contains", "area-1", "area-2"),
        _relation("b", "contains", "area-2", "area-1"),
    ]
    assert CONTAINMENT_CYCLE in _codes(document)
    document["relations"] = [
        _relation("a", "depends_on", "asset-1", "device-1"),
        _relation("b", "depends_on", "device-1", "asset-1"),
    ]
    assert len(parse_dt_map(document).relations) == 2


def test_deep_containment_is_iterative_and_accepts_disconnected_roots() -> None:
    document = _document()
    document["entities"] = [_entity(f"area-{index}", "area") for index in range(1500)]
    document["relations"] = [
        _relation(f"edge-{index}", "contains", f"area-{index - 1}", f"area-{index}")
        for index in range(1, 1500)
    ]
    assert len(parse_dt_map(document).entities) == 1500
    document["relations"] = []
    assert len(parse_dt_map(document).entities) == 1500


def test_ambiguous_location_keeps_all_matches_without_choosing() -> None:
    document = _document()
    _relations(document).append(_relation("candidate-2", "located_in", "asset-1", "area-1"))
    building_map = parse_dt_map(document)
    assert sum(relation.kind == "located_in" for relation in building_map.relations) == 2


def test_connected_endpoint_order_uses_jcs_bytes_and_is_not_repaired() -> None:
    document = _document()
    document["entities"] = [_entity("asset-Z", "asset"), _entity("asset-a", "asset")]
    document["relations"] = [_relation("edge", "connected_to", "asset-a", "asset-Z")]
    assert INVALID_DT_RELATION in _codes(document)
    assert _relations(document)[0]["from_entity_id"] == "asset-a"
    document["relations"] = [_relation("edge", "connected_to", "asset-Z", "asset-a")]
    assert parse_dt_map(document).relations[0].from_entity_id == "asset-Z"


@pytest.mark.parametrize("reversed_endpoint", [False, True])
def test_duplicate_assertions_ignore_relation_id_and_normalize_undirected_pair(
    reversed_endpoint: bool,
) -> None:
    document = _document()
    _relations(document).append(
        _relation(
            "another-ID",
            "connected_to",
            "sensor-1" if reversed_endpoint else "device-1",
            "device-1" if reversed_endpoint else "sensor-1",
        )
    )
    assert DUPLICATE_RELATION_ASSERTION in _codes(document)


def test_same_endpoints_different_relation_kinds_remain_distinct() -> None:
    document = _document()
    document["relations"] = [
        _relation("edge-1", "connected_to", "asset-1", "device-1"),
        _relation("edge-2", "depends_on", "asset-1", "device-1"),
    ]
    assert len(parse_dt_map(document).relations) == 2


def test_loaded_graph_and_its_values_are_read_only_and_separate_from_the_input() -> None:
    document = _document()
    attributes = {"sample": {"status": "known", "value": True}}
    _entities(document)[0]["attributes"] = attributes
    building_map = parse_dt_map(document)
    original = hash_dt_map(building_map)
    attributes["sample"]["value"] = False
    _entities(document)[0]["label"] = "changed externally"
    cast(list[dict[str, object]], document["sources"])[0]["record_ref"] = "changed"
    assert hash_dt_map(building_map) == original
    with pytest.raises(TypeError):
        building_map.entities[0].attributes["another"] = KnownAttribute(status="known", value=False)
    with pytest.raises(ValidationError):
        building_map.entities[0].label = "change"
    with pytest.raises(ValidationError):
        building_map.sources[0].record_ref = "change"
    with pytest.raises(FrozenInstanceError):
        original.value = "invalid"
    exported = dump_dt_map(building_map)
    cast(list[dict[str, object]], exported["entities"])[0]["label"] = "export mutated"
    assert hash_dt_map(building_map) == original


@pytest.mark.parametrize(
    "attack",
    [
        "missing-root",
        "root-extra",
        "root-wrong-kind",
        "nested-extra",
        "invalid-attribute",
        "missing-sources",
        "invalid-relation",
        "mutated-citation",
        "mutated-attribute",
    ],
)
def test_dump_and_hash_revalidate_unchecked_model_operations(attack: str) -> None:
    building_map = parse_dt_map(_document())
    if attack == "missing-root":
        building_map = DigitalTwinMap.model_construct(schema_id="building_map")
    elif attack == "root-extra":
        building_map = building_map.model_copy(update={"unregistered": True})
    elif attack == "root-wrong-kind":
        building_map = building_map.model_copy(update={"schema_id": "dt_context"})
    elif attack == "nested-extra":
        entity = building_map.entities[0].model_copy(update={"unregistered": True})
        building_map = building_map.model_copy(update={"entities": (entity, *building_map.entities[1:])})
    elif attack == "invalid-attribute":
        entity = building_map.entities[0].model_copy(
            update={
                "attributes": {
                    "sample": KnownAttribute.model_construct(status="known", value=None)
                },
            }
        )
        building_map = building_map.model_copy(update={"entities": (entity, *building_map.entities[1:])})
    elif attack == "missing-sources":
        entity = Entity.model_construct(entity_id="bad", kind="asset", label="test", attributes={})
        building_map = building_map.model_copy(update={"entities": (entity,)})
    elif attack == "invalid-relation":
        relation = Relation.model_construct(
            relation_id="bad",
            kind="contains",
            from_entity_id="missing",
            to_entity_id="room-1",
            sources=building_map.sources,
        )
        building_map = building_map.model_copy(update={"relations": (relation,)})
    elif attack == "mutated-citation":
        object.__setattr__(building_map.sources[0], "record_ref", None)
    else:
        attribute = KnownAttribute.model_construct(status="known", value=float("nan"))
        entity = building_map.entities[0].model_copy(update={"attributes": {"sample": attribute}})
        building_map = building_map.model_copy(update={"entities": (entity, *building_map.entities[1:])})
    for operation in (dump_dt_map, dt_map_hash_bytes, hash_dt_map):
        with pytest.raises(MapValidationError):
            operation(building_map)


def test_already_validated_models_are_revalidated_and_detached() -> None:
    building_map = parse_dt_map(_document())
    validated = DigitalTwinMap.model_validate(building_map)
    assert validated == building_map
    assert validated is not building_map
    assert validated.entities[0] is not building_map.entities[0]
    assert validated.sources[0] is not building_map.sources[0]


def test_only_declared_sets_and_object_keys_are_order_invariant() -> None:
    document = _document()
    building_map = parse_dt_map(document)
    _entities(document).reverse()
    _relations(document).reverse()
    document = dict(reversed(list(document.items())))
    assert hash_dt_map(parse_dt_map(document)) == hash_dt_map(building_map)
    normalized = dump_dt_map(building_map)
    for field in ("entities", "relations"):
        normalized[field] = sorted(normalized[field], key=rfc8785.dumps)
    expected = rfc8785.dumps(normalized)
    assert dt_map_hash_bytes(building_map) == expected
    digest = hash_dt_map(building_map)
    assert digest.value == sha256(expected).hexdigest()
    assert digest.hash_algorithm == "sha-256"
    assert digest.json_format == "rfc8785"
    assert digest.hash_fields == "building_map"
    assert not expected.endswith(b"\n")


@pytest.mark.parametrize("scope", ["map_ref", "entity", "relation"])
def test_sources_sequences_are_not_sorted(scope: str) -> None:
    document = _document()
    target = (
        document
        if scope == "map_ref"
        else (_entities(document)[0] if scope == "entity" else _relations(document)[0])
    )
    sources = cast(list[dict[str, object]], target["sources"])
    sources.append({"source_id": "another", "source_revision": "other_source_notes", "record_ref": "test"})
    original = hash_dt_map(parse_dt_map(document))
    sources.reverse()
    assert hash_dt_map(parse_dt_map(document)) != original


@pytest.mark.parametrize(
    "field,value",
    [
        ("map_id", "another-dt"),
        ("map_revision", "different_locations"),
        ("data_as_of", "2026-10-24T03:00:00.000001Z"),
    ],
)
def test_full_source_identity_changes_are_semantic(field: str, value: object) -> None:
    document = _document()
    original = hash_dt_map(parse_dt_map(document))
    document[field] = value
    assert hash_dt_map(parse_dt_map(document)) != original


def test_source_label_attributes_sources_and_relation_direction_affect_hash() -> None:
    original = _document()
    initial = hash_dt_map(parse_dt_map(original))
    for modification in ("label", "attribute", "sources", "direction"):
        document = deepcopy(original)
        if modification == "label":
            _entities(document)[0]["label"] = "Changed label"
        elif modification == "attribute":
            _entities(document)[0]["attributes"] = {"new": {"status": "known", "value": 1}}
        elif modification == "sources":
            cast(list[dict[str, object]], _relations(document)[0]["sources"])[0][
                "record_ref"
            ] = "different_locations"
        else:
            _relations(document)[3]["from_entity_id"] = "device-1"
            _relations(document)[3]["to_entity_id"] = "asset-1"
        assert hash_dt_map(parse_dt_map(document)) != initial


def test_equivalent_times_and_numbers_keep_the_same_empty_graph_hash() -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {"sample": {"status": "known", "value": 1}}
    initial = hash_dt_map(parse_dt_map(document))
    document["data_as_of"] = "2026-10-24T03:00:00.000000Z"
    _entities(document)[0]["attributes"] = {"sample": {"status": "known", "value": 1.0}}
    assert hash_dt_map(parse_dt_map(document)) == initial
    document["entities"], document["relations"] = [], []
    assert len(parse_dt_map(document).entities) == 0


def test_source_citation_has_no_implicit_fields_or_authority() -> None:
    citation = SourceCitation.model_validate(_sources()[0])
    assert set(citation.model_dump()) == {"source_id", "source_revision", "record_ref"}


def test_forged_pydantic_extra_attributes_are_rejected_at_export() -> None:
    building_map = parse_dt_map(_document())
    object.__setattr__(building_map.entities[0], "__pydantic_extra__", {"extra": "forbidden"})
    with pytest.raises(MapValidationError) as rejected:
        dump_dt_map(building_map)
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize(
    "position,field,replacement",
    [
        ("map_ref", "data_as_of", "2026-10-24T03:00:02.000000Z"),
        ("entity", "label", "forged source label"),
        ("relation", "to_entity_id", "area-1"),
        ("map_source", "record_ref", "forged source proof"),
        ("entity-sources", "source_revision", "wrong_source_notes"),
        ("relation-sources", "source_id", "forged-source"),
        ("known-attribute", "value", False),
        ("unknown-attribute", "reason", "forged known reason"),
    ],
)
@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_export_reader_and_writer_reject_conflicting_source_metadata(
    position: str,
    field: str,
    replacement: object,
    metadata: str,
) -> None:
    building_map = _source_with_attributes()
    target = _source_component(building_map, position)
    original = getattr(target, field)
    object.__setattr__(target, metadata, {field: replacement})
    for operation in (dump_dt_map, dt_map_hash_bytes, hash_dt_map):
        with pytest.raises(MapValidationError) as rejected:
            operation(building_map)
        assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
    assert getattr(target, field) == original


def _source_with_attributes() -> DigitalTwinMap:
    document = _document()
    _entities(document)[0]["attributes"] = {
        "known": {"status": "known", "value": True},
        "unknown": {"status": "unknown", "reason": "source unavailable"},
    }
    return parse_dt_map(document)


def _source_component(building_map: DigitalTwinMap, position: str) -> BaseModel:
    return {
        "map_ref": building_map,
        "entity": building_map.entities[0],
        "relation": building_map.relations[0],
        "map_source": building_map.sources[0],
        "entity-sources": building_map.entities[0].sources[0],
        "relation-sources": building_map.relations[0].sources[0],
        "known-attribute": building_map.entities[0].attributes["known"],
        "unknown-attribute": building_map.entities[0].attributes["unknown"],
    }[position]


@pytest.mark.parametrize("position", ["map_ref", "map_source", "known-attribute"])
@pytest.mark.parametrize(
    "metadata,payload",
    [
        ("__pydantic_extra__", []),
        ("__pydantic_extra__", False),
        ("__pydantic_extra__", 0),
        ("__pydantic_extra__", "malformed"),
        ("__pydantic_private__", []),
        ("__pydantic_private__", False),
        ("__pydantic_private__", 0),
        ("__pydantic_private__", "malformed"),
        ("__pydantic_fields_set__", []),
        ("__pydantic_fields_set__", frozenset()),
        ("__pydantic_fields_set__", None),
        ("__pydantic_fields_set__", {"unregistered"}),
        ("__pydantic_fields_set__", {1}),
    ],
)
def test_source_and_nested_malformed_metadata_produce_structured_rejections(
    position: str,
    metadata: str,
    payload: object,
) -> None:
    building_map = _source_with_attributes()
    object.__setattr__(_source_component(building_map, position), metadata, payload)
    for operation in (dump_dt_map, hash_dt_map):
        with pytest.raises(MapValidationError) as rejected:
            operation(building_map)
        assert rejected.value.to_dict()["schema_id"] == "building_map"
        assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("position", ["map_ref", "entity-sources", "unknown-attribute"])
@pytest.mark.parametrize(
    "metadata", ["__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__"]
)
def test_source_missing_metadata_is_rejected_without_attribute_errors(
    position: str,
    metadata: str,
) -> None:
    building_map = _source_with_attributes()
    object.__delattr__(_source_component(building_map, position), metadata)
    with pytest.raises(MapValidationError) as rejected:
        dump_dt_map(building_map)
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("position", ["entity", "map_source", "known-attribute"])
def test_nested_model_metadata_cannot_bypass_the_mapping_reader(position: str) -> None:
    building_map = _source_with_attributes()
    object.__setattr__(
        _source_component(building_map, position), "__pydantic_private__", {"_trust": True}
    )
    with pytest.raises(MapValidationError) as rejected:
        parse_dt_map(dict(vars(building_map)))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


def test_reader_rejects_fields_added_by_a_subclass() -> None:
    class MapWithExtraFields(DigitalTwinMap):
        grant_claim: StrictBool = Field(alias="authored_grant")

    building_map = MapWithExtraFields.model_validate({**_document(), "authored_grant": True})
    for operation in (dump_dt_map, hash_dt_map):
        with pytest.raises(MapValidationError) as rejected:
            operation(building_map)
        assert any(violation.loc == ("grant_claim",) for violation in rejected.value.violations)


def test_source_alias_and_empty_metadata_keep_the_same_graph_hash() -> None:
    class AliasedEntity(Entity):
        entity_id: StableId = Field(alias="source_entity_id")

    building_map = _source_with_attributes()
    original = dt_map_hash_bytes(building_map)
    fields = building_map.entities[0].model_dump()
    fields["source_entity_id"] = fields.pop("entity_id")
    aliased = AliasedEntity.model_validate(fields)
    object.__setattr__(aliased, "__pydantic_extra__", {})
    object.__setattr__(aliased, "__pydantic_private__", {})
    incoming = building_map.model_copy(update={"entities": (aliased, *building_map.entities[1:])})
    assert dt_map_hash_bytes(incoming) == original
    assert hash_dt_map(incoming) == hash_dt_map(building_map)


@pytest.mark.parametrize(
    "variant,digest,length",
    [
        ("basic", "00d738d797106ec9f449e1b822ddfc07aeecbec75d18fa883ac182cdeaee23d5", 2498),
        ("values", "f174884621b7f1e181d05c84774b33be47bf8e69847fc63e419e10681c1bef91", 2681),
    ],
)
def test_map_hash_matches_the_expected_json_bytes(
    variant: str,
    digest: str,
    length: int,
) -> None:
    # The two hashes cover the current map fields and unchanged JSON encoding rules.
    document = _document()
    if variant == "values":
        _entities(document)[0]["attributes"] = {
            "known": {"status": "known", "value": False},
            "unknown": {"status": "unknown", "reason": "source unavailable"},
            "number": {"status": "known", "value": -0.0},
            "text": {"status": "known", "value": "  e\u0301  "},
        }
    building_map = parse_dt_map(document)
    expected_bytes = dt_map_hash_bytes(building_map)
    assert len(expected_bytes) == length
    assert sha256(expected_bytes).hexdigest() == digest
    assert hash_dt_map(building_map).value == digest


def test_cyclic_source_metadata_is_rejected_without_traversal() -> None:
    building_map = _source_with_attributes()
    cyclic: dict[str, object] = {}
    cyclic["data_as_of"] = cyclic
    object.__setattr__(building_map, "__pydantic_extra__", cyclic)
    with pytest.raises(MapValidationError) as rejected:
        dt_map_hash_bytes(building_map)
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
