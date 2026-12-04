"""Exact source-contract tests, not applicability or operational SOP acceptance."""

import copy
import json
from collections.abc import Callable

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError
from sop_definition_test_data import (
    Doc,
    minimal_sop_document,
    synthetic_requirement_ref,
    synthetic_sop_document,
)

from incident_platform.contracts.errors import (
    DUPLICATE_SET_ELEMENT,
    INVALID_JSON_VALUE,
    NOT_AN_OBJECT,
)
from incident_platform.contracts.procedure_check_codes import (
    INVALID_REQUIREMENT_REFERENCE,
    INVALID_SOURCE_SPEC,
)
from incident_platform.contracts.reply_check_codes import (
    DUPLICATE_COMPONENT_ID,
    INVALID_SOP_REFERENCE,
)
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    JSON_TOO_DEEP,
    InvalidJsonError,
)
from incident_platform.sop import (
    CompoundPredicate,
    EqualsPredicate,
    EvidenceFieldSourceSpec,
    LiteralPredicate,
    RequirementRef,
    SopDefinition,
    SopRequirement,
    SopValidationError,
    dump_sop_definition,
    hash_sop_definition,
    load_sop_definition_json,
    parse_requirement_ref,
    parse_sop_definition,
    resolve_requirement_ref,
    sop_definition_json_bytes,
)
from incident_platform.sop.evaluation_sources import SOP_TRUTH_FALSE, SOP_TRUTH_TRUE


def violation_pairs(error: SopValidationError) -> set[tuple[str, tuple[str | int, ...]]]:
    return {(item.code, item.loc) for item in error.violations}


def test_wire_round_trip_keeps_authored_source_without_filling_values() -> None:
    document = synthetic_sop_document()
    definition = load_sop_definition_json(json.dumps(document).encode())
    assert dump_sop_definition(definition) == document
    assert parse_sop_definition(definition) == definition
    assert definition.steps[0].requirements[0].mandatory is False
    assert definition.steps[0].requirements[2].kind == "authority"


@pytest.mark.parametrize("family", ["fire_smoke", "equipment_utility"])
def test_supported_family_is_only_a_source_classification(family: str) -> None:
    document = minimal_sop_document()
    document["incident_family"] = family
    definition = parse_sop_definition(document)
    assert definition.incident_family == family
    assert definition.steps[0].requirements == ()
    assert not hasattr(definition, "applicability_result")


def test_procedure_needs_its_record_kind() -> None:
    document = minimal_sop_document()
    del document["schema_id"]
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert ("missing", ("schema_id",)) in violation_pairs(rejected.value)


def test_procedure_reader_rejects_the_old_format() -> None:
    document = minimal_sop_document()
    document["schema_version"] = "unexpected_format"
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert ("extra_forbidden", ("schema_version",)) in violation_pairs(rejected.value)


@pytest.mark.parametrize("family", ["sop_evaluation", "incident_state", "SopDefinition", None])
def test_wrong_schema_family_is_rejected(family: object) -> None:
    document = minimal_sop_document()
    document["schema_id"] = family
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert ("literal_error", ("schema_id",)) in violation_pairs(rejected.value)


@pytest.mark.parametrize("document", [[], None, "{}", 1, False])
def test_non_object_source_is_structured(document: object) -> None:
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert rejected.value.to_dict()["schema_id"] == "sop_definition"
    assert violation_pairs(rejected.value) == {(NOT_AN_OBJECT, ())}


@pytest.mark.parametrize("field", ["sop_id", "step_set", "title", "description", "steps"])
@pytest.mark.parametrize("remove", [False, True])
def test_missing_and_null_required_fields_never_gain_defaults(field: str, remove: bool) -> None:
    document = minimal_sop_document()
    if remove:
        del document[field]
    else:
        document[field] = None
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


@pytest.mark.parametrize(
    "change",
    [
        lambda doc: doc.update({"unexpected": True}),
        lambda doc: doc["steps"][0].update({"authority_granted": True}),
        lambda doc: doc["steps"][0]["applicability"].update({"code": "print('unsafe')"}),
        lambda doc: doc["sources"][0].update({"signature_verified": True}),
    ],
)
def test_unknown_fields_cannot_smuggle_policy_or_code(change: Callable[[Doc], object]) -> None:
    document = minimal_sop_document()
    change(document)
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert any(item.code == "extra_forbidden" for item in rejected.value.violations)


@pytest.mark.parametrize("field", ["steps", "sources"])
def test_source_has_nonempty_ordered_steps_and_sources(field: str) -> None:
    document = minimal_sop_document()
    document[field] = []
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


@pytest.mark.parametrize(
    "value",
    ["", " ", "line\uD800", 1, False],
)
def test_text_is_nonblank_scalar_unicode_without_coercion(value: object) -> None:
    document = minimal_sop_document()
    document["description"] = value
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


def test_procedure_json_rejects_duplicate_keys_and_excess_depth() -> None:
    with pytest.raises(InvalidJsonError, match=DUPLICATE_JSON_KEY):
        load_sop_definition_json('{"schema_id":"sop_definition","schema_id":"sop_definition"}')
    document = minimal_sop_document()
    node: Doc = {"op": "literal", "value": True}
    for _ in range(70):
        node = {"op": "not", "operand": node}
    document["steps"][0]["applicability"] = node
    with pytest.raises(InvalidJsonError, match=JSON_TOO_DEEP):
        load_sop_definition_json(json.dumps(document))


def test_direct_python_cycle_is_rejected_before_pydantic_recursion() -> None:
    document = minimal_sop_document()
    node: Doc = {"op": "not"}
    node["operand"] = node
    document["steps"][0]["applicability"] = node
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert rejected.value.violations[0].code == INVALID_JSON_VALUE


@pytest.mark.parametrize(
    "predicate",
    [
        {"op": "all", "operands": []},
        {"op": "any", "operands": []},
        {"op": "literal", "value": 1},
        {"op": "literal"},
        {"op": "not"},
        {"op": "python", "value": "True"},
        {"op": "literal", "value": None},
    ],
)
def test_finite_ast_has_no_implicit_truth_or_executable_escape(predicate: Doc) -> None:
    document = minimal_sop_document()
    document["steps"][0]["applicability"] = predicate
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


@pytest.mark.parametrize("value", [1, 0, SOP_TRUTH_TRUE, None])
def test_requirement_mandatory_is_a_strict_boolean(value: object) -> None:
    document = synthetic_sop_document()
    document["steps"][0]["requirements"][0]["mandatory"] = value
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


@pytest.mark.parametrize(
    ("value", "path"),
    [
        (1, ("expected",)),
        (SOP_TRUTH_FALSE, ("expected",)),
        (True, ("requirement_id",)),
    ],
)
def test_boolean_predicate_rejects_number_string_and_bad_identity(
    value: object, path: tuple[str, ...]
) -> None:
    document = synthetic_sop_document()
    document["steps"][0]["applicability"]["operands"][0][path[0]] = value
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


@pytest.mark.parametrize("expected", ["gamma", True, 1, None])
def test_enum_expected_must_be_declared_and_typed(expected: object) -> None:
    document = synthetic_sop_document()
    document["steps"][0]["applicability"] = {
        "op": "equals", "requirement_id": "req-enum", "expected": expected
    }
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


def test_dangling_predicate_references_collect_both_real_paths() -> None:
    document = synthetic_sop_document()
    document["steps"][0]["applicability"] = {
        "op": "equals", "requirement_id": "missing-a", "expected": True
    }
    document["steps"][0]["transitions"][0]["condition"] = {
        "op": "not",
        "operand": {"op": "equals", "requirement_id": "missing-b", "expected": True},
    }
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    pairs = violation_pairs(rejected.value)
    assert (
        INVALID_REQUIREMENT_REFERENCE,
        ("steps", 0, "applicability", "requirement_id"),
    ) in pairs
    assert (
        INVALID_REQUIREMENT_REFERENCE,
        ("steps", 0, "transitions", 0, "condition", "operand", "requirement_id"),
    ) in pairs


def test_requirement_in_another_step_does_not_satisfy_reference() -> None:
    document = synthetic_sop_document()
    document["steps"][1]["applicability"] = {
        "op": "equals", "requirement_id": "req-boolean", "expected": False
    }
    with pytest.raises(SopValidationError, match="validation violation"):
        parse_sop_definition(document)


@pytest.mark.parametrize(
    ("collection", "identity"),
    [
        ("requirements", "requirement_id"),
        ("action_templates", "action_template_id"),
        ("transitions", "transition_id"),
    ],
)
def test_reused_component_id_with_changed_data_is_rejected(
    collection: str, identity: str
) -> None:
    document = synthetic_sop_document()
    items = document["steps"][0][collection]
    duplicate = copy.deepcopy(items[0])
    duplicate["description" if collection == "action_templates" else identity] = items[0][identity]
    if collection == "requirements":
        duplicate["question"] = "A different question under an invalid repeated ID."
    if collection == "transitions":
        duplicate["condition"] = {"op": "literal", "value": False}
    items.append(duplicate)
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert any(item.code == DUPLICATE_COMPONENT_ID for item in rejected.value.violations)


def test_duplicate_step_identity_and_dangling_target_are_structured() -> None:
    document = minimal_sop_document()
    document["steps"].append(copy.deepcopy(document["steps"][0]))
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert (DUPLICATE_COMPONENT_ID, ("steps", 1, "step_id")) in violation_pairs(rejected.value)

    document = synthetic_sop_document()
    document["steps"][1]["transitions"][0]["target_step_id"] = "missing-step"
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert (
        INVALID_SOP_REFERENCE,
        ("steps", 1, "transitions", 0, "target_step_id"),
    ) in violation_pairs(rejected.value)


def test_step_cycles_and_self_transitions_are_data_without_execution() -> None:
    definition = parse_sop_definition(synthetic_sop_document())
    assert definition.steps[0].transitions[1].target_step_id == "step-a"
    assert definition.steps[1].transitions[0].target_step_id == "step-a"


@pytest.mark.parametrize(
    ("requirement_index", "source"),
    [
        (0, {"kind": "dt_attribute", "entity_id": "synthetic", "attribute_id": "flag"}),
        (1, {"kind": "operator_grant", "authority_id": "synthetic"}),
        (2, {"kind": "evidence_field", "source_id": "synthetic",
             "payload_path": ["flag"], "value_encoding": "scalar"}),
    ],
)
def test_requirement_kind_cannot_borrow_another_source_authority(
    requirement_index: int, source: Doc
) -> None:
    document = synthetic_sop_document()
    document["steps"][0]["requirements"][requirement_index]["source_specs"] = [source]
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert any(item.code == INVALID_SOURCE_SPEC for item in rejected.value.violations)


@pytest.mark.parametrize(
    ("field", "value"),
    [("mandatory", False), ("value_type", {"kind": "enum", "allowed_values": ["granted"]})],
)
def test_authority_declaration_is_mandatory_boolean(field: str, value: object) -> None:
    document = synthetic_sop_document()
    document["steps"][0]["requirements"][2][field] = value
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert any(item.code == INVALID_SOURCE_SPEC for item in rejected.value.violations)


@pytest.mark.parametrize("path", [[], [True], [-1], [2**53], [1.0], [None], [" "]])
def test_source_path_is_nonempty_exact_keys_and_safe_indices(path: object) -> None:
    document = synthetic_sop_document()
    document["steps"][0]["requirements"][0]["source_specs"][0]["payload_path"] = path
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


def test_duplicate_source_encodings_cannot_reinterpret_the_same_field() -> None:
    document = synthetic_sop_document()
    sources = document["steps"][0]["requirements"][0]["source_specs"]
    sources[1] = {**sources[0], "value_encoding": "tagged_fact"}
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert any(item.code == INVALID_SOURCE_SPEC for item in rejected.value.violations)


@pytest.mark.parametrize("field", ["source_specs", "candidate_source_or_tool_ids", "allowed_values"])
def test_all_declared_set_members_reject_duplicates(field: str) -> None:
    document = synthetic_sop_document()
    requirement = document["steps"][0]["requirements"][0 if field != "allowed_values" else 1]
    target = requirement["value_type"] if field == "allowed_values" else requirement
    target[field].append(copy.deepcopy(target[field][0]))
    with pytest.raises(SopValidationError) as rejected:
        parse_sop_definition(document)
    assert any(item.code == DUPLICATE_SET_ELEMENT for item in rejected.value.violations)


@pytest.mark.parametrize("field", ["source_specs", "allowed_values"])
def test_required_source_and_enum_sets_cannot_be_empty(field: str) -> None:
    document = synthetic_sop_document()
    requirement = document["steps"][0]["requirements"][0 if field == "source_specs" else 1]
    target = requirement if field == "source_specs" else requirement["value_type"]
    target[field] = []
    with pytest.raises(SopValidationError):
        parse_sop_definition(document)


def test_sop_models_are_read_only_and_export_copies_nested_data() -> None:
    document = synthetic_sop_document()
    definition = parse_sop_definition(document)
    document["steps"][0]["requirements"][0]["source_specs"][0]["payload_path"][0] = "changed"
    assert isinstance(definition.steps[0].applicability, CompoundPredicate)
    source = definition.steps[0].requirements[0].source_specs[0]
    assert isinstance(source, EvidenceFieldSourceSpec)
    assert source.payload_path == ("samples", 0, "flag")
    with pytest.raises(ValidationError):
        definition.title = "changed"
    with pytest.raises(ValidationError):
        source.value_encoding = "tagged_fact"
    exported = dump_sop_definition(definition)
    exported["steps"][0]["description"] = "Changed detached dictionary."
    assert definition.steps[0].description != "Changed detached dictionary."


def test_pure_requirement_resolution_checks_source_step_and_version() -> None:
    definition = parse_sop_definition(synthetic_sop_document())
    reference = parse_requirement_ref(synthetic_requirement_ref())
    resolved = resolve_requirement_ref(definition, reference)
    assert resolved.requirement_id == "req-boolean"
    assert resolved.mandatory is False
    assert isinstance(resolved, SopRequirement)
    assert isinstance(reference, RequirementRef)
    for field, value in [
        ("sop_id", "other"), ("step_set", "alternate_steps"),
        ("step_id", "step-b"), ("requirement_id", "missing"),
    ]:
        with pytest.raises(SopValidationError) as rejected:
            resolve_requirement_ref(definition, {**synthetic_requirement_ref(), field: value})
        assert rejected.value.violations[0].code == INVALID_REQUIREMENT_REFERENCE


@pytest.mark.parametrize("reference", [None, {}, {"kind": "other"}])
def test_malformed_requirement_reference_is_not_a_declaration(reference: object) -> None:
    with pytest.raises(SopValidationError):
        parse_requirement_ref(reference)


def test_reference_lookup_uses_fields_instead_of_description_text() -> None:
    document = synthetic_sop_document()
    document["steps"][0]["requirements"][0]["required_by"] = "arbitrary-id-that-is-not-a-registry"
    definition = parse_sop_definition(document)
    assert resolve_requirement_ref(definition, synthetic_requirement_ref()).requirement_id == (
        "req-boolean"
    )


@pytest.mark.parametrize("operation", [dump_sop_definition, hash_sop_definition])
def test_writer_and_hash_reject_unchecked_nested_predicate(
    operation: Callable[[SopDefinition], object],
) -> None:
    definition = parse_sop_definition(synthetic_sop_document())
    step = definition.steps[0]
    bad = step.model_copy(
        update={"applicability": EqualsPredicate.model_construct(
            op="equals", requirement_id="req-boolean", expected=1
        )}
    )
    forged = definition.model_copy(update={"steps": (bad, definition.steps[1])})
    with pytest.raises(SopValidationError):
        operation(forged)


def test_writer_rechecks_record_fields_after_unsafe_model_edits() -> None:
    definition = parse_sop_definition(minimal_sop_document())
    with pytest.raises(SopValidationError):
        dump_sop_definition(definition.model_copy(update={"schema_version": "unexpected_format"}))
    incomplete = SopDefinition.model_construct(**{
        key: value for key, value in definition.model_dump().items() if key != "title"
    })
    with pytest.raises(SopValidationError):
        dump_sop_definition(incomplete)


def test_unchecked_reference_is_revalidated_before_lookup() -> None:
    definition = parse_sop_definition(synthetic_sop_document())
    forged = RequirementRef.model_construct(**{**synthetic_requirement_ref(), "kind": "other"})
    with pytest.raises(SopValidationError):
        resolve_requirement_ref(definition, forged)


def test_each_sop_step_can_use_the_same_requirement_id() -> None:
    document = synthetic_sop_document()
    same_id = copy.deepcopy(document["steps"][0]["requirements"][0])
    same_id["question"] = "A different declaration in another synthetic step."
    document["steps"][1]["requirements"] = [same_id]
    definition = parse_sop_definition(document)
    first = resolve_requirement_ref(definition, synthetic_requirement_ref())
    second = resolve_requirement_ref(
        definition, synthetic_requirement_ref(step_id="step-b")
    )
    assert first.requirement_id == second.requirement_id
    assert first.question != second.question


def test_numeric_index_and_numeric_object_key_are_distinct_source_paths() -> None:
    document = synthetic_sop_document()
    sources = document["steps"][0]["requirements"][0]["source_specs"]
    sources[1] = {
        **sources[0],
        "payload_path": ["samples", "0", "flag"],
        "value_encoding": "tagged_fact",
    }
    definition = parse_sop_definition(document)
    assert len(definition.steps[0].requirements[0].source_specs) == 2


def test_unknown_enum_text_stays_the_same_as_an_authored_literal() -> None:
    document = synthetic_sop_document()
    requirement = document["steps"][0]["requirements"][1]
    requirement["value_type"]["allowed_values"].append("unknown")
    document["steps"][0]["applicability"] = {
        "op": "equals", "requirement_id": "req-enum", "expected": "unknown"
    }
    assert dump_sop_definition(parse_sop_definition(document)) == document


def test_maximum_path_index_keeps_its_exact_value() -> None:
    document = synthetic_sop_document()
    document["steps"][0]["requirements"][0]["source_specs"][0]["payload_path"] = [2**53 - 1]
    assert dump_sop_definition(parse_sop_definition(document)) == document


def test_unchecked_cyclic_model_data_has_structured_rejections() -> None:
    cycle: Doc = {}
    cycle["cycle"] = cycle
    definition = parse_sop_definition(minimal_sop_document())
    with pytest.raises(SopValidationError):
        dump_sop_definition(definition.model_copy(update={"steps": cycle}))
    reference = RequirementRef.model_construct(
        **{**synthetic_requirement_ref(), "sop_id": cycle}
    )
    with pytest.raises(SopValidationError):
        parse_requirement_ref(reference)


_EXTRA_VALUE = "DO-NOT-EXPOSE-SOURCE-EXTRA-VALUE"


@pytest.mark.parametrize(
    "operation",
    [
        parse_sop_definition,
        dump_sop_definition,
        sop_definition_json_bytes,
        hash_sop_definition,
        lambda definition: resolve_requirement_ref(definition, synthetic_requirement_ref()),
    ],
    ids=["parse", "dump", "json_bytes", "hash", "resolve"],
)
def test_model_copy_extra_rejected_before_source_serialization(
    operation: Callable[[SopDefinition], object],
) -> None:
    definition = parse_sop_definition(synthetic_sop_document())
    forged = definition.model_copy(update={"authority_override": _EXTRA_VALUE})
    with pytest.raises(SopValidationError) as rejected:
        operation(forged)
    assert ("extra_forbidden", ("authority_override",)) in violation_pairs(rejected.value)
    assert _EXTRA_VALUE not in str(rejected.value.to_dict())


def _inject_extra_at_model_path(
    value: object, path: tuple[str | int, ...]
) -> object:
    if not path:
        assert isinstance(value, BaseModel)
        return value.model_copy(update={"unregistered_policy": _EXTRA_VALUE})
    field, remaining = path[0], path[1:]
    if isinstance(field, int):
        assert isinstance(value, tuple)
        copied = list(value)
        copied[field] = _inject_extra_at_model_path(copied[field], remaining)
        return tuple(copied)
    assert isinstance(value, BaseModel)
    return value.model_copy(
        update={field: _inject_extra_at_model_path(getattr(value, field), remaining)}
    )


@pytest.mark.parametrize(
    "path",
    [
        ("sources", 0),
        ("steps", 0),
        ("steps", 0, "requirements", 0),
        ("steps", 0, "requirements", 0, "value_type"),
        ("steps", 0, "requirements", 0, "source_specs", 0),
        ("steps", 0, "applicability", "operands", 0),
        ("steps", 0, "action_templates", 0),
        ("steps", 0, "transitions", 0),
        ("steps", 0, "transitions", 0, "condition"),
    ],
)
def test_nested_model_extra_is_not_lost_at_an_enclosing_base_model(
    path: tuple[str | int, ...],
) -> None:
    forged = _inject_extra_at_model_path(
        parse_sop_definition(synthetic_sop_document()), path
    )
    assert isinstance(forged, SopDefinition)
    with pytest.raises(SopValidationError) as rejected:
        dump_sop_definition(forged)
    assert ("extra_forbidden", path + ("unregistered_policy",)) in violation_pairs(rejected.value)
    assert _EXTRA_VALUE not in str(rejected.value.to_dict())


@pytest.mark.parametrize("operation", ["parse", "resolve"])
def test_requirement_model_copy_extra_rejected_before_identity_lookup(operation: str) -> None:
    reference = parse_requirement_ref(synthetic_requirement_ref()).model_copy(
        update={"trusted": _EXTRA_VALUE}
    )
    with pytest.raises(SopValidationError) as rejected:
        if operation == "parse":
            parse_requirement_ref(reference)
        else:
            resolve_requirement_ref(
                parse_sop_definition(synthetic_sop_document()), reference
            )
    assert ("extra_forbidden", ("trusted",)) in violation_pairs(rejected.value)
    assert _EXTRA_VALUE not in str(rejected.value.to_dict())


class _PermissiveRequirement(SopRequirement):
    model_config = ConfigDict(extra="allow", frozen=True)


class _ExtendedLiteral(LiteralPredicate):
    unregistered_policy: str


@pytest.mark.parametrize("cyclic_extra", [False, True])
def test_constructed_permissive_nested_extras_cannot_disappear(cyclic_extra: bool) -> None:
    definition = parse_sop_definition(synthetic_sop_document())
    step = definition.steps[0]
    extra: object = _EXTRA_VALUE
    if cyclic_extra:
        cycle: Doc = {}
        cycle["cycle"] = cycle
        extra = cycle
    requirement = _PermissiveRequirement.model_construct(
        **{**step.requirements[0].model_dump(mode="python"), "unregistered_policy": extra}
    )
    forged_step = step.model_copy(
        update={"requirements": (requirement, *step.requirements[1:])}
    )
    forged = definition.model_copy(update={"steps": (forged_step, definition.steps[1])})
    with pytest.raises(SopValidationError) as rejected:
        dump_sop_definition(forged)
    assert (
        "extra_forbidden",
        ("steps", 0, "requirements", 0, "unregistered_policy"),
    ) in violation_pairs(rejected.value)


def test_subclass_declared_extra_fields_are_not_hidden_by_base_serialization() -> None:
    definition = parse_sop_definition(minimal_sop_document())
    extended = _ExtendedLiteral(op="literal", value=True, unregistered_policy=_EXTRA_VALUE)
    forged = definition.model_copy(
        update={"steps": (definition.steps[0].model_copy(update={"applicability": extended}),)}
    )
    with pytest.raises(SopValidationError) as rejected:
        dump_sop_definition(forged)
    assert any(item.code == "extra_forbidden" for item in rejected.value.violations)
    assert _EXTRA_VALUE not in str(rejected.value.to_dict())


def test_sop_reference_rejects_extra_fields_before_copying() -> None:
    reference = RequirementRef.model_construct(**synthetic_requirement_ref())
    reference.__dict__["trusted"] = _EXTRA_VALUE
    with pytest.raises(SopValidationError) as rejected:
        parse_requirement_ref(reference)
    assert ("extra_forbidden", ("trusted",)) in violation_pairs(rejected.value)


def test_shared_noncyclic_model_aliases_remain_valid_ordered_sources() -> None:
    definition = parse_sop_definition(minimal_sop_document())
    citation = definition.sources[0]
    aliased = definition.model_copy(update={"sources": (citation, citation)})
    assert dump_sop_definition(aliased)["sources"] == [
        citation.model_dump(mode="json"), citation.model_dump(mode="json")
    ]


@pytest.mark.parametrize(
    ("metadata_name", "metadata", "expected_code"),
    [
        ("__pydantic_extra__", "invalid metadata", INVALID_JSON_VALUE),
        ("__pydantic_extra__", {1: _EXTRA_VALUE}, INVALID_JSON_VALUE),
        ("__pydantic_extra__", {"sop_id": _EXTRA_VALUE}, "extra_forbidden"),
        ("__pydantic_private__", {"_trusted": _EXTRA_VALUE}, "extra_forbidden"),
    ],
)
def test_corrupted_model_metadata_cannot_override_or_hide_identity(
    metadata_name: str, metadata: object, expected_code: str
) -> None:
    reference = parse_requirement_ref(synthetic_requirement_ref())
    object.__setattr__(reference, metadata_name, metadata)
    with pytest.raises(SopValidationError) as rejected:
        parse_requirement_ref(reference)
    assert any(item.code == expected_code for item in rejected.value.violations)
    assert _EXTRA_VALUE not in str(rejected.value.to_dict())


def test_invalid_source_mapping_keys_are_structured_without_value_disclosure() -> None:
    reference = RequirementRef.model_construct(
        **{**synthetic_requirement_ref(), "sop_id": {1: _EXTRA_VALUE}}
    )
    with pytest.raises(SopValidationError) as rejected:
        parse_requirement_ref(reference)
    assert rejected.value.violations[0].code == INVALID_JSON_VALUE
    assert _EXTRA_VALUE not in str(rejected.value.to_dict())

    reference = parse_requirement_ref(synthetic_requirement_ref())
    reference.__dict__[1] = _EXTRA_VALUE
    with pytest.raises(SopValidationError) as rejected:
        parse_requirement_ref(reference)
    assert rejected.value.violations[0].code == INVALID_JSON_VALUE
    assert _EXTRA_VALUE not in str(rejected.value.to_dict())


def test_source_depth_limit_applies_before_type_checks() -> None:
    nested: object = "leaf"
    for _ in range(70):
        nested = {"nested": nested}
    reference = RequirementRef.model_construct(
        **{**synthetic_requirement_ref(), "sop_id": nested}
    )
    with pytest.raises(SopValidationError) as rejected:
        parse_requirement_ref(reference)
    assert rejected.value.violations[0].code == INVALID_JSON_VALUE


def test_permissive_nested_model_with_no_extra_data_keeps_valid_source_bytes() -> None:
    document = synthetic_sop_document()
    definition = parse_sop_definition(document)
    step = definition.steps[0]
    requirement = _PermissiveRequirement.model_construct(
        **step.requirements[0].model_dump(mode="python")
    )
    forged_step = step.model_copy(
        update={"requirements": (requirement, *step.requirements[1:])}
    )
    equivalent = definition.model_copy(update={"steps": (forged_step, definition.steps[1])})
    assert dump_sop_definition(equivalent) == document
    assert hash_sop_definition(equivalent) == hash_sop_definition(definition)
