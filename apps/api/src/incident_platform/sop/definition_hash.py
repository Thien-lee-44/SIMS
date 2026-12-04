"""Full-document SOP JCS identity with approved collection semantics."""

from dataclasses import dataclass

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import JsonEncodingError, write_stable_json
from incident_platform.contracts.artifact_references import (
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    SOP_DEFINITION_HASH_FIELDS_ID,
)
from incident_platform.contracts.errors import JSON_ENCODING_FAILED, ContractViolation
from incident_platform.sop.definition_io import SopValidationError, dump_sop_definition
from incident_platform.sop.definition_model import SopDefinition

# Exact schema paths keep authored steps, AST operands, paths and sources
# ordered; no field-name heuristic can turn an unrelated sequence into a set.
_SEMANTIC_SET_PATHS = frozenset(
    {
        ("steps", "*", "requirements"),
        ("steps", "*", "requirements", "*", "value_type", "allowed_values"),
        ("steps", "*", "requirements", "*", "source_specs"),
        ("steps", "*", "requirements", "*", "candidate_source_or_tool_ids"),
        ("steps", "*", "action_templates"),
        ("steps", "*", "transitions"),
    }
)


@dataclass(frozen=True)
class SopDefinitionHash:
    value: str
    hash_algorithm: str = SHA256_ALGORITHM
    json_format: str = JSON_FORMAT_RFC8785
    hash_fields: str = SOP_DEFINITION_HASH_FIELDS_ID


def sop_definition_json_bytes(definition: SopDefinition) -> bytes:
    """Validate before hashing all fields, with no self-digest or metadata exclusions."""
    normalized = _normalize_document(dump_sop_definition(definition))
    try:
        return write_stable_json(normalized)
    except JsonEncodingError as exc:
        raise SopValidationError(
            (
                ContractViolation(
                    JSON_ENCODING_FAILED, (), "Could not write the checked SOP as stable JSON."
                ),
            )
        ) from exc


def hash_sop_definition(definition: SopDefinition) -> SopDefinitionHash:
    return SopDefinitionHash(value=hash_bytes(sop_definition_json_bytes(definition)))


def _normalize_document(
    value: JsonValue, pattern_path: tuple[str, ...] = ()
) -> JsonValue:
    if isinstance(value, dict):
        return {
            key: _normalize_document(child, pattern_path + (key,))
            for key, child in value.items()
        }
    if isinstance(value, list):
        normalized = [
            _normalize_document(child, pattern_path + ("*",)) for child in value
        ]
        if pattern_path in _SEMANTIC_SET_PATHS:
            normalized.sort(key=write_stable_json)
        return normalized
    return value
