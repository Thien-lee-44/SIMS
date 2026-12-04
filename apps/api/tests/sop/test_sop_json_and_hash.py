"""Source artifact identity invariants; no operational dataset or evaluator results."""

import copy
from dataclasses import FrozenInstanceError
from hashlib import sha256

import pytest
from sop_definition_test_data import minimal_sop_document, synthetic_sop_document

from incident_platform.contracts.artifact_references import (
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    SOP_DEFINITION_HASH_FIELDS_ID,
)
from incident_platform.sop import (
    dump_sop_definition,
    hash_sop_definition,
    parse_sop_definition,
    sop_definition_json_bytes,
)


def test_small_sop_matches_expected_json_bytes_and_hash_details() -> None:
    definition = parse_sop_definition(minimal_sop_document())
    expected = (
        b'{"description":"Synthetic.","incident_family":"equipment_utility",'
        b'"schema_id":"sop_definition",'
        b'"sop_id":"synthetic-minimal",'
        b'"sources":[{"record_ref":"test:source","source_id":"test","source_revision":"sample_source_notes"}],'
        b'"step_set":"basic_steps",'
        b'"steps":[{"action_templates":[],"applicability":{"op":"literal","value":true},'
        b'"description":"Synthetic.","requirements":[],"step_id":"step","transitions":[]}],'
        b'"title":"Non-operational"}'
    )
    assert sop_definition_json_bytes(definition) == expected
    identity = hash_sop_definition(definition)
    assert identity.value == sha256(expected).hexdigest()
    assert identity.hash_algorithm == SHA256_ALGORITHM == "sha-256"
    assert identity.json_format == JSON_FORMAT_RFC8785 == "rfc8785"
    assert identity.hash_fields == SOP_DEFINITION_HASH_FIELDS_ID == "procedure_definition"
    with pytest.raises(FrozenInstanceError):
        identity.value = "0" * 64


def test_semantic_set_reordering_and_object_key_order_do_not_change_hash() -> None:
    document = synthetic_sop_document()
    baseline = hash_sop_definition(parse_sop_definition(document))
    permuted = copy.deepcopy(document)
    step = permuted["steps"][0]
    for field in ["requirements", "action_templates", "transitions"]:
        step[field].reverse()
    for requirement in step["requirements"]:
        requirement["source_specs"].reverse()
        requirement["candidate_source_or_tool_ids"].reverse()
        if requirement["value_type"]["kind"] == "enum":
            requirement["value_type"]["allowed_values"].reverse()
    permuted = dict(reversed(list(permuted.items())))
    assert hash_sop_definition(parse_sop_definition(permuted)) == baseline


@pytest.mark.parametrize(
    "sequence",
    ["steps", "sources", "operands", "payload_path"],
)
def test_approved_sequence_order_is_semantic(sequence: str) -> None:
    document = synthetic_sop_document()
    baseline = hash_sop_definition(parse_sop_definition(document))
    if sequence in ("steps", "sources"):
        document[sequence].reverse()
    elif sequence == "operands":
        document["steps"][0]["applicability"]["operands"].reverse()
    else:
        document["steps"][0]["requirements"][0]["source_specs"][0]["payload_path"].reverse()
    assert hash_sop_definition(parse_sop_definition(document)) != baseline


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("sop_id", "synthetic-other"),
        ("step_set", "alternate_steps"),
        ("title", "A changed source title."),
        ("description", "A changed source description."),
        ("incident_family", "equipment_utility"),
    ],
)
def test_full_document_metadata_is_not_silently_excluded(field: str, replacement: str) -> None:
    document = synthetic_sop_document()
    baseline = hash_sop_definition(parse_sop_definition(document))
    document[field] = replacement
    assert hash_sop_definition(parse_sop_definition(document)) != baseline


def test_nested_content_changes_and_duplicate_sources_remain_semantic() -> None:
    document = synthetic_sop_document()
    baseline = hash_sop_definition(parse_sop_definition(document))
    document["steps"][0]["requirements"][0]["mandatory"] = True
    assert hash_sop_definition(parse_sop_definition(document)) != baseline
    document = synthetic_sop_document()
    document["sources"].append(copy.deepcopy(document["sources"][0]))
    assert hash_sop_definition(parse_sop_definition(document)) != baseline


def test_sop_hash_input_keeps_unicode_and_spaces() -> None:
    document = minimal_sop_document()
    document["title"] = " caf\u00e9 \u2028"
    definition = parse_sop_definition(document)
    assert '"title":" caf\u00e9 \u2028"'.encode() in sop_definition_json_bytes(definition)
    document["title"] = " cafe\u0301 \u2028"
    assert hash_sop_definition(parse_sop_definition(document)) != hash_sop_definition(definition)
    assert dump_sop_definition(definition)["title"] == " caf\u00e9 \u2028"


def test_normalization_does_not_mutate_model_or_authored_export() -> None:
    document = synthetic_sop_document()
    definition = parse_sop_definition(document)
    before = dump_sop_definition(definition)
    hash_sop_definition(definition)
    assert dump_sop_definition(definition) == before == document
