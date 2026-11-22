"""Synthetic, non-operational source fixtures for ADR 0013 / DT contract §2, §7."""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
from typing import cast

import pytest
import rfc8785
from pydantic import BaseModel, Field, StrictBool, ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.digital_twin import (
    DtSnapshot,
    DtSnapshotValidationError,
    Entity,
    KnownAttribute,
    Relation,
    SourceCitation,
    canonical_dt_snapshot_bytes,
    dump_dt_snapshot,
    hash_dt_snapshot,
    load_dt_snapshot_json,
    parse_dt_snapshot,
)


def _provenance() -> list[dict[str, object]]:
    return [{"source_id": "synthetic-source", "source_revision": "r1", "record_ref": "test-only"}]


def _entity(identity: str, kind: str) -> dict[str, object]:
    return {
        "entity_id": identity,
        "kind": kind,
        "label": f"Synthetic {identity}",
        "attributes": {},
        "provenance": _provenance(),
    }


def _relation(identity: str, kind: str, source: str, target: str) -> dict[str, object]:
    return {
        "relation_id": identity,
        "kind": kind,
        "from_entity_id": source,
        "to_entity_id": target,
        "provenance": _provenance(),
    }


def _document() -> dict[str, object]:
    return {
        "schema_id": "dt_snapshot",
        "schema_version": "1.0.0",
        "dt_snapshot_id": "synthetic-dt",
        "dt_snapshot_version": "r1",
        "data_as_of": "2026-10-24T10:00:00+07:00",
        "provenance": _provenance(),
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
    with pytest.raises(DtSnapshotValidationError) as rejected:
        parse_dt_snapshot(document)
    serialized = rejected.value.to_dict()
    assert serialized["schema_id"] == "dt_snapshot"
    assert serialized["violations"]
    return {violation.code for violation in rejected.value.violations}


def test_exact_round_trip_normalizes_declared_time_only() -> None:
    document = _document()
    _entities(document)[0]["label"] = "  e\u0301  "
    snapshot = load_dt_snapshot_json(json.dumps(document).encode())
    assert snapshot.data_as_of == "2026-10-24T03:00:00.000000Z"
    assert snapshot.entities[0].label == "  e\u0301  "
    expected = deepcopy(document)
    expected["data_as_of"] = snapshot.data_as_of
    assert dump_dt_snapshot(snapshot) == expected
    assert load_dt_snapshot_json(json.dumps(dump_dt_snapshot(snapshot))) == snapshot


@pytest.mark.parametrize("value", [True, False, 0, -12, 1.25, -0.0, 2**53 - 1, "  text  "])
def test_known_scalar_preserves_exact_domain_type(value: object) -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {"sample": {"status": "known", "value": value}}
    snapshot = parse_dt_snapshot(document)
    attribute = snapshot.entities[0].attributes["sample"]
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
        identities.append(hash_dt_snapshot(parse_dt_snapshot(document)).value)
    assert len(set(identities)) == 3


@pytest.mark.parametrize(
    "value,code",
    [
        (None, "INVALID_JSON_VALUE"),
        ([], "INVALID_JSON_VALUE"),
        ({}, "INVALID_JSON_VALUE"),
        (float("nan"), "NON_FINITE_NUMBER"),
        (float("inf"), "NON_FINITE_NUMBER"),
        (2**53, "UNSAFE_INTEGER"),
        (1e20, "UNSAFE_INTEGER"),
        (" ", "BLANK_TEXT"),
        ("\ud800", "INVALID_UNICODE"),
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
        ("dt_snapshot_id", " bad"),
        ("dt_snapshot_version", None),
        ("data_as_of", "2026-10-24T03:00:00"),
        ("data_as_of", "2026-10-24T03:00:00.0000001Z"),
        ("data_as_of", "2026-10-24T03:00:00-00:00"),
        ("provenance", []),
        ("provenance", None),
        ("entities", None),
        ("relations", None),
        ("extra", "ignored?"),
    ],
)
def test_snapshot_shape_and_time_negatives(field: str, value: object) -> None:
    document = _document()
    document[field] = value
    assert _codes(document)


@pytest.mark.parametrize(
    "field",
    [
        "dt_snapshot_id",
        "dt_snapshot_version",
        "data_as_of",
        "provenance",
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
        ("provenance", []),
        ("extra", "forbidden"),
    ],
)
def test_entity_shape_negatives(field: str, value: object) -> None:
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
def test_provenance_shape_negatives(field: str, value: object) -> None:
    document = _document()
    citation = cast(list[dict[str, object]], document["provenance"])[0]
    citation[field] = value
    assert _codes(document)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_id", "dt_context"),
        ("schema_id", None),
        ("schema_version", "1.1.0"),
        ("schema_version", "01.0.0"),
        ("schema_version", 1),
    ],
)
def test_envelope_is_checked_before_graph(field: str, value: object) -> None:
    document = {"schema_id": "dt_snapshot", "schema_version": "1.0.0", field: value}
    with pytest.raises(EnvelopeError) as rejected:
        parse_dt_snapshot(document)
    assert rejected.value.to_dict()["code"] in {
        "UNKNOWN_SCHEMA_ID",
        "INVALID_SCHEMA_VERSION",
        "UNSUPPORTED_SCHEMA_VERSION",
    }
    if value == "1.1.0":
        assert rejected.value.to_dict()["received_schema_version"] == value
        assert rejected.value.to_dict()["supported_schema_versions"] == ["1.0.0"]


def test_missing_version_and_nonobject_are_structured_rejections() -> None:
    with pytest.raises(EnvelopeError) as rejected:
        parse_dt_snapshot({"schema_id": "dt_snapshot"})
    assert rejected.value.code == "MISSING_SCHEMA_VERSION"
    assert _codes([]) == {"NOT_AN_OBJECT"}


@pytest.mark.parametrize(
    "raw,code",
    [
        ('{"schema_version":"1.0.0","schema_version":"1.0.0"}', "DUPLICATE_JSON_KEY"),
        ('{"value":NaN}', "NON_FINITE_NUMBER"),
        ('{"value":9007199254740992}', "UNSAFE_INTEGER"),
        ('{"value":1e20}', "UNSAFE_INTEGER"),
        ('{"value":"\\ud800"}', "INVALID_UNICODE"),
        (b"\xff", "INVALID_JSON"),
        ("\ufeff{}", "INVALID_JSON"),
        ("[" * 65 + "0" + "]" * 65, "JSON_TOO_DEEP"),
        ("{", "INVALID_JSON"),
    ],
)
def test_strict_json_reader_rejects_invalid_input(raw: str | bytes, code: str) -> None:
    with pytest.raises(InvalidJsonError) as rejected:
        load_dt_snapshot_json(raw)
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
    assert "DUPLICATE_COMPONENT_ID" in _codes(document)


def test_entity_and_relation_ids_use_distinct_namespaces() -> None:
    document = _document()
    _relations(document)[0]["relation_id"] = "building-1"
    assert parse_dt_snapshot(document).relations[0].relation_id == "building-1"


@pytest.mark.parametrize("endpoint", ["from_entity_id", "to_entity_id"])
def test_unresolved_reference_is_rejected_not_repaired(endpoint: str) -> None:
    document = _document()
    _relations(document)[0][endpoint] = "missing"
    assert "INVALID_DT_REFERENCE" in _codes(document)


@pytest.mark.parametrize("kind", ["contains", "located_in", "depends_on", "connected_to"])
def test_self_loops_reject_for_every_kind(kind: str) -> None:
    document = _document()
    document["relations"] = [_relation("self", kind, "asset-1", "asset-1")]
    assert "INVALID_DT_RELATION" in _codes(document)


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
def test_allowed_endpoint_types(kind: str, source: str, target: str) -> None:
    document = _document()
    document["relations"] = [_relation("valid", kind, source, target)]
    assert len(parse_dt_snapshot(document).relations) == 1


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
def test_forbidden_endpoint_types(kind: str, source: str, target: str) -> None:
    document = _document()
    document["relations"] = [_relation("invalid", kind, source, target)]
    assert "INVALID_DT_RELATION" in _codes(document)


def test_multiple_containment_parents_reject() -> None:
    document = _document()
    _relations(document).append(_relation("another-parent", "contains", "building-1", "room-1"))
    assert "MULTIPLE_CONTAINMENT_PARENTS" in _codes(document)


def test_containment_cycle_rejects_but_dependency_cycle_is_retained() -> None:
    document = _document()
    _entities(document).append(_entity("area-2", "area"))
    document["relations"] = [
        _relation("a", "contains", "area-1", "area-2"),
        _relation("b", "contains", "area-2", "area-1"),
    ]
    assert "CONTAINMENT_CYCLE" in _codes(document)
    document["relations"] = [
        _relation("a", "depends_on", "asset-1", "device-1"),
        _relation("b", "depends_on", "device-1", "asset-1"),
    ]
    assert len(parse_dt_snapshot(document).relations) == 2


def test_deep_containment_is_iterative_and_accepts_disconnected_roots() -> None:
    document = _document()
    document["entities"] = [_entity(f"area-{index}", "area") for index in range(1500)]
    document["relations"] = [
        _relation(f"edge-{index}", "contains", f"area-{index - 1}", f"area-{index}")
        for index in range(1, 1500)
    ]
    assert len(parse_dt_snapshot(document).entities) == 1500
    document["relations"] = []
    assert len(parse_dt_snapshot(document).entities) == 1500


def test_multiple_location_candidates_are_retained_without_selection() -> None:
    document = _document()
    _relations(document).append(_relation("candidate-2", "located_in", "asset-1", "area-1"))
    snapshot = parse_dt_snapshot(document)
    assert sum(relation.kind == "located_in" for relation in snapshot.relations) == 2


def test_connected_endpoint_order_uses_jcs_bytes_and_is_not_repaired() -> None:
    document = _document()
    document["entities"] = [_entity("asset-Z", "asset"), _entity("asset-a", "asset")]
    document["relations"] = [_relation("edge", "connected_to", "asset-a", "asset-Z")]
    assert "INVALID_DT_RELATION" in _codes(document)
    assert _relations(document)[0]["from_entity_id"] == "asset-a"
    document["relations"] = [_relation("edge", "connected_to", "asset-Z", "asset-a")]
    assert parse_dt_snapshot(document).relations[0].from_entity_id == "asset-Z"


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
    assert "DUPLICATE_RELATION_ASSERTION" in _codes(document)


def test_same_endpoints_different_relation_kinds_remain_distinct() -> None:
    document = _document()
    document["relations"] = [
        _relation("edge-1", "connected_to", "asset-1", "device-1"),
        _relation("edge-2", "depends_on", "asset-1", "device-1"),
    ]
    assert len(parse_dt_snapshot(document).relations) == 2


def test_snapshot_and_all_nested_values_are_detached_and_immutable() -> None:
    document = _document()
    attributes = {"sample": {"status": "known", "value": True}}
    _entities(document)[0]["attributes"] = attributes
    snapshot = parse_dt_snapshot(document)
    original = hash_dt_snapshot(snapshot)
    attributes["sample"]["value"] = False
    _entities(document)[0]["label"] = "changed externally"
    cast(list[dict[str, object]], document["provenance"])[0]["record_ref"] = "changed"
    assert hash_dt_snapshot(snapshot) == original
    with pytest.raises(TypeError):
        snapshot.entities[0].attributes["another"] = KnownAttribute(status="known", value=False)
    with pytest.raises(ValidationError):
        snapshot.entities[0].label = "change"
    with pytest.raises(ValidationError):
        snapshot.provenance[0].record_ref = "change"
    with pytest.raises(FrozenInstanceError):
        original.value = "invalid"
    exported = dump_dt_snapshot(snapshot)
    cast(list[dict[str, object]], exported["entities"])[0]["label"] = "export mutated"
    assert hash_dt_snapshot(snapshot) == original


@pytest.mark.parametrize(
    "attack",
    [
        "missing-root",
        "root-extra",
        "root-wrong-version",
        "nested-extra",
        "invalid-attribute",
        "missing-provenance",
        "invalid-relation",
        "mutated-citation",
        "mutated-attribute",
    ],
)
def test_dump_and_hash_revalidate_unchecked_model_operations(attack: str) -> None:
    snapshot = parse_dt_snapshot(_document())
    if attack == "missing-root":
        snapshot = DtSnapshot.model_construct(schema_id="dt_snapshot", schema_version="1.0.0")
    elif attack == "root-extra":
        snapshot = snapshot.model_copy(update={"unregistered": True})
    elif attack == "root-wrong-version":
        snapshot = snapshot.model_copy(update={"schema_version": "1.1.0"})
    elif attack == "nested-extra":
        entity = snapshot.entities[0].model_copy(update={"unregistered": True})
        snapshot = snapshot.model_copy(update={"entities": (entity, *snapshot.entities[1:])})
    elif attack == "invalid-attribute":
        entity = snapshot.entities[0].model_copy(
            update={
                "attributes": {
                    "sample": KnownAttribute.model_construct(status="known", value=None)
                },
            }
        )
        snapshot = snapshot.model_copy(update={"entities": (entity, *snapshot.entities[1:])})
    elif attack == "missing-provenance":
        entity = Entity.model_construct(entity_id="bad", kind="asset", label="test", attributes={})
        snapshot = snapshot.model_copy(update={"entities": (entity,)})
    elif attack == "invalid-relation":
        relation = Relation.model_construct(
            relation_id="bad",
            kind="contains",
            from_entity_id="missing",
            to_entity_id="room-1",
            provenance=snapshot.provenance,
        )
        snapshot = snapshot.model_copy(update={"relations": (relation,)})
    elif attack == "mutated-citation":
        object.__setattr__(snapshot.provenance[0], "record_ref", None)
    else:
        attribute = KnownAttribute.model_construct(status="known", value=float("nan"))
        entity = snapshot.entities[0].model_copy(update={"attributes": {"sample": attribute}})
        snapshot = snapshot.model_copy(update={"entities": (entity, *snapshot.entities[1:])})
    for operation in (dump_dt_snapshot, canonical_dt_snapshot_bytes, hash_dt_snapshot):
        with pytest.raises(DtSnapshotValidationError):
            operation(snapshot)


def test_already_validated_models_are_revalidated_and_detached() -> None:
    snapshot = parse_dt_snapshot(_document())
    validated = DtSnapshot.model_validate(snapshot)
    assert validated == snapshot
    assert validated is not snapshot
    assert validated.entities[0] is not snapshot.entities[0]
    assert validated.provenance[0] is not snapshot.provenance[0]


def test_only_declared_sets_and_object_keys_are_order_invariant() -> None:
    document = _document()
    snapshot = parse_dt_snapshot(document)
    _entities(document).reverse()
    _relations(document).reverse()
    document = dict(reversed(list(document.items())))
    assert hash_dt_snapshot(parse_dt_snapshot(document)) == hash_dt_snapshot(snapshot)
    normalized = dump_dt_snapshot(snapshot)
    for field in ("entities", "relations"):
        normalized[field] = sorted(normalized[field], key=rfc8785.dumps)
    expected = rfc8785.dumps(normalized)
    assert canonical_dt_snapshot_bytes(snapshot) == expected
    digest = hash_dt_snapshot(snapshot)
    assert digest.value == sha256(expected).hexdigest()
    assert digest.hash_algorithm == "sha-256"
    assert digest.canonicalization_id == "plan04-jcs-rfc8785-v1"
    assert digest.projection_id == "dt-snapshot-document-r1"
    assert not expected.endswith(b"\n")


@pytest.mark.parametrize("scope", ["snapshot", "entity", "relation"])
def test_provenance_sequences_are_not_sorted(scope: str) -> None:
    document = _document()
    target = (
        document
        if scope == "snapshot"
        else (_entities(document)[0] if scope == "entity" else _relations(document)[0])
    )
    provenance = cast(list[dict[str, object]], target["provenance"])
    provenance.append({"source_id": "another", "source_revision": "r2", "record_ref": "test"})
    original = hash_dt_snapshot(parse_dt_snapshot(document))
    provenance.reverse()
    assert hash_dt_snapshot(parse_dt_snapshot(document)) != original


@pytest.mark.parametrize(
    "field,value",
    [
        ("dt_snapshot_id", "another-dt"),
        ("dt_snapshot_version", "r2"),
        ("data_as_of", "2026-10-24T03:00:00.000001Z"),
    ],
)
def test_full_source_identity_changes_are_semantic(field: str, value: object) -> None:
    document = _document()
    original = hash_dt_snapshot(parse_dt_snapshot(document))
    document[field] = value
    assert hash_dt_snapshot(parse_dt_snapshot(document)) != original


def test_source_label_attributes_provenance_and_relation_direction_affect_hash() -> None:
    original = _document()
    initial = hash_dt_snapshot(parse_dt_snapshot(original))
    for modification in ("label", "attribute", "provenance", "direction"):
        document = deepcopy(original)
        if modification == "label":
            _entities(document)[0]["label"] = "Changed label"
        elif modification == "attribute":
            _entities(document)[0]["attributes"] = {"new": {"status": "known", "value": 1}}
        elif modification == "provenance":
            cast(list[dict[str, object]], _relations(document)[0]["provenance"])[0][
                "record_ref"
            ] = "r2"
        else:
            _relations(document)[3]["from_entity_id"] = "device-1"
            _relations(document)[3]["to_entity_id"] = "asset-1"
        assert hash_dt_snapshot(parse_dt_snapshot(document)) != initial


def test_equivalent_times_numbers_and_empty_graph_have_canonical_identity() -> None:
    document = _document()
    _entities(document)[0]["attributes"] = {"sample": {"status": "known", "value": 1}}
    initial = hash_dt_snapshot(parse_dt_snapshot(document))
    document["data_as_of"] = "2026-10-24T03:00:00.000000Z"
    _entities(document)[0]["attributes"] = {"sample": {"status": "known", "value": 1.0}}
    assert hash_dt_snapshot(parse_dt_snapshot(document)) == initial
    document["entities"], document["relations"] = [], []
    assert len(parse_dt_snapshot(document).entities) == 0


def test_source_citation_has_no_implicit_fields_or_authority() -> None:
    citation = SourceCitation.model_validate(_provenance()[0])
    assert set(citation.model_dump()) == {"source_id", "source_revision", "record_ref"}


def test_forged_pydantic_extra_attributes_are_rejected_at_export() -> None:
    snapshot = parse_dt_snapshot(_document())
    object.__setattr__(snapshot.entities[0], "__pydantic_extra__", {"extra": "forbidden"})
    with pytest.raises(DtSnapshotValidationError) as rejected:
        dump_dt_snapshot(snapshot)
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize(
    "position,field,replacement",
    [
        ("snapshot", "data_as_of", "2026-10-24T03:00:02.000000Z"),
        ("entity", "label", "forged source label"),
        ("relation", "to_entity_id", "area-1"),
        ("snapshot-provenance", "record_ref", "forged source proof"),
        ("entity-provenance", "source_revision", "forged-r2"),
        ("relation-provenance", "source_id", "forged-source"),
        ("known-attribute", "value", False),
        ("unknown-attribute", "reason", "forged known reason"),
    ],
)
@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_source_metadata_collisions_reject_at_every_export_boundary(
    position: str,
    field: str,
    replacement: object,
    metadata: str,
) -> None:
    snapshot = _source_with_attributes()
    target = _source_component(snapshot, position)
    original = getattr(target, field)
    object.__setattr__(target, metadata, {field: replacement})
    for operation in (dump_dt_snapshot, canonical_dt_snapshot_bytes, hash_dt_snapshot):
        with pytest.raises(DtSnapshotValidationError) as rejected:
            operation(snapshot)
        assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
    assert getattr(target, field) == original


def _source_with_attributes() -> DtSnapshot:
    document = _document()
    _entities(document)[0]["attributes"] = {
        "known": {"status": "known", "value": True},
        "unknown": {"status": "unknown", "reason": "source unavailable"},
    }
    return parse_dt_snapshot(document)


def _source_component(snapshot: DtSnapshot, position: str) -> BaseModel:
    return {
        "snapshot": snapshot,
        "entity": snapshot.entities[0],
        "relation": snapshot.relations[0],
        "snapshot-provenance": snapshot.provenance[0],
        "entity-provenance": snapshot.entities[0].provenance[0],
        "relation-provenance": snapshot.relations[0].provenance[0],
        "known-attribute": snapshot.entities[0].attributes["known"],
        "unknown-attribute": snapshot.entities[0].attributes["unknown"],
    }[position]


@pytest.mark.parametrize("position", ["snapshot", "snapshot-provenance", "known-attribute"])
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
    snapshot = _source_with_attributes()
    object.__setattr__(_source_component(snapshot, position), metadata, payload)
    for operation in (dump_dt_snapshot, hash_dt_snapshot):
        with pytest.raises(DtSnapshotValidationError) as rejected:
            operation(snapshot)
        assert rejected.value.to_dict()["schema_id"] == "dt_snapshot"
        assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("position", ["snapshot", "entity-provenance", "unknown-attribute"])
@pytest.mark.parametrize(
    "metadata", ["__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__"]
)
def test_source_missing_metadata_is_rejected_without_attribute_errors(
    position: str,
    metadata: str,
) -> None:
    snapshot = _source_with_attributes()
    object.__delattr__(_source_component(snapshot, position), metadata)
    with pytest.raises(DtSnapshotValidationError) as rejected:
        dump_dt_snapshot(snapshot)
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


@pytest.mark.parametrize("position", ["entity", "snapshot-provenance", "known-attribute"])
def test_nested_model_metadata_cannot_bypass_the_mapping_reader(position: str) -> None:
    snapshot = _source_with_attributes()
    object.__setattr__(
        _source_component(snapshot, position), "__pydantic_private__", {"_trust": True}
    )
    with pytest.raises(DtSnapshotValidationError) as rejected:
        parse_dt_snapshot(dict(vars(snapshot)))
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}


def test_source_subclass_declared_fields_are_preserved_for_exact_rejection() -> None:
    class ExtendedSnapshot(DtSnapshot):
        grant_claim: StrictBool = Field(alias="authored_grant")

    snapshot = ExtendedSnapshot.model_validate({**_document(), "authored_grant": True})
    for operation in (dump_dt_snapshot, hash_dt_snapshot):
        with pytest.raises(DtSnapshotValidationError) as rejected:
            operation(snapshot)
        assert any(violation.loc == ("grant_claim",) for violation in rejected.value.violations)


def test_valid_source_alias_and_empty_metadata_keep_original_canonical_identity() -> None:
    class AliasedEntity(Entity):
        entity_id: StableId = Field(alias="source_entity_id")

    snapshot = _source_with_attributes()
    original = canonical_dt_snapshot_bytes(snapshot)
    fields = snapshot.entities[0].model_dump()
    fields["source_entity_id"] = fields.pop("entity_id")
    aliased = AliasedEntity.model_validate(fields)
    object.__setattr__(aliased, "__pydantic_extra__", {})
    object.__setattr__(aliased, "__pydantic_private__", {})
    incoming = snapshot.model_copy(update={"entities": (aliased, *snapshot.entities[1:])})
    assert canonical_dt_snapshot_bytes(incoming) == original
    assert hash_dt_snapshot(incoming) == hash_dt_snapshot(snapshot)


@pytest.mark.parametrize(
    "variant,digest,length",
    [
        ("basic", "28fd578fcd77e24208db861f737262b12dc54c2b2033352ff2780ca1849b1473", 2355),
        ("values", "e4e30d38d5a796c926ea7bc333583c82010def7233eef141594880ee9afc5741", 2538),
    ],
)
def test_valid_canonical_vectors_match_pr151_pre_repair_source_bytes(
    variant: str,
    digest: str,
    length: int,
) -> None:
    # Captured from the valid 81cfe999 source implementation before this fix;
    # only unsafe model metadata handling changes, never published wire/hash meaning.
    document = _document()
    if variant == "values":
        _entities(document)[0]["attributes"] = {
            "known": {"status": "known", "value": False},
            "unknown": {"status": "unknown", "reason": "source unavailable"},
            "number": {"status": "known", "value": -0.0},
            "text": {"status": "known", "value": "  e\u0301  "},
        }
    snapshot = parse_dt_snapshot(document)
    canonical = canonical_dt_snapshot_bytes(snapshot)
    assert len(canonical) == length
    assert sha256(canonical).hexdigest() == digest
    assert hash_dt_snapshot(snapshot).value == digest


def test_cyclic_source_metadata_is_rejected_without_traversal() -> None:
    snapshot = _source_with_attributes()
    cyclic: dict[str, object] = {}
    cyclic["data_as_of"] = cyclic
    object.__setattr__(snapshot, "__pydantic_extra__", cyclic)
    with pytest.raises(DtSnapshotValidationError) as rejected:
        canonical_dt_snapshot_bytes(snapshot)
    assert "extra_forbidden" in {violation.code for violation in rejected.value.violations}
