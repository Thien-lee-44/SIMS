"""Full-document SOP JCS identity with approved collection semantics."""

from dataclasses import dataclass
from hashlib import sha256

import rfc8785
from pydantic import JsonValue

from incident_platform.contracts.errors import ContractViolation
from incident_platform.sop.loader import SopValidationError, dump_sop_definition
from incident_platform.sop.model import SopDefinition

SOP_HASH_ALGORITHM = "sha-256"
SOP_CANONICALIZATION_ID = "plan04-jcs-rfc8785-v1"
SOP_DEFINITION_PROJECTION_ID = "sop-definition-document-r1"

# Exact schema paths keep authored steps, AST operands, paths and provenance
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
    hash_algorithm: str = SOP_HASH_ALGORITHM
    canonicalization_id: str = SOP_CANONICALIZATION_ID
    projection_id: str = SOP_DEFINITION_PROJECTION_ID


def canonical_sop_definition_bytes(definition: SopDefinition) -> bytes:
    """Validate before hashing all fields, with no self-digest or metadata exclusions."""
    normalized = _normalize_document(dump_sop_definition(definition))
    try:
        return rfc8785.dumps(normalized)
    except rfc8785.CanonicalizationError as exc:
        raise SopValidationError(
            (
                ContractViolation(
                    "CANONICALIZATION_FAILED", (), "validated SOP source cannot be canonicalized"
                ),
            )
        ) from exc


def hash_sop_definition(definition: SopDefinition) -> SopDefinitionHash:
    return SopDefinitionHash(value=sha256(canonical_sop_definition_bytes(definition)).hexdigest())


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
            normalized.sort(key=rfc8785.dumps)
        return normalized
    return value
