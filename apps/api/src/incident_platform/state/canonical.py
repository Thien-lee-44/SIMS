"""RFC 8785 canonical IncidentState serialization and identity hashes."""

from dataclasses import dataclass
from hashlib import sha256

import rfc8785
from pydantic import JsonValue

from incident_platform.contracts.errors import ContractViolation
from incident_platform.state.loader import IncidentStateValidationError, dump_incident_state
from incident_platform.state.model import IncidentState

STATE_HASH_ALGORITHM = "sha-256"
STATE_CANONICALIZATION_ID = "plan04-jcs-rfc8785-v1"

# Semantic collection paths are declared explicitly. ``*`` denotes one member of
# the containing array; matching by key name would accidentally reorder a future
# sequence that happens to reuse a current set field name.
_SEMANTIC_SET_PATHS = frozenset(
    {
        ("hypotheses",),
        ("hypotheses", "*", "evidence_refs"),
        ("evidence_refs",),
        ("conflicts",),
        ("conflicts", "*", "propositions"),
        ("conflicts", "*", "evidence_refs"),
        ("mandatory_missing_information",),
        ("mandatory_missing_information", "*", "candidate_source_or_tool_ids"),
        ("sop_applicability",),
        ("digital_twin_context_refs",),
        ("digital_twin_context_refs", "*", "entity_ids"),
        ("digital_twin_context_refs", "*", "relation_ids"),
        ("current_plan", "*", "evidence_refs"),
        ("current_plan", "*", "sop_refs"),
        ("current_plan", "*", "digital_twin_refs"),
        ("current_plan", "*", "digital_twin_refs", "*", "entity_ids"),
        ("current_plan", "*", "digital_twin_refs", "*", "relation_ids"),
        ("recommendation_verification", "evidence_refs"),
    }
)


@dataclass(frozen=True)
class IncidentStateHash:
    """A state identity paired with the protocol that produced it."""

    value: str
    hash_algorithm: str = STATE_HASH_ALGORITHM
    canonicalization_id: str = STATE_CANONICALIZATION_ID


def canonical_incident_state_bytes(state: IncidentState) -> bytes:
    """Return the complete state hash projection as RFC 8785/JCS UTF-8 bytes."""
    normalized = _normalize_for_state_hash(dump_incident_state(state))
    try:
        return rfc8785.dumps(normalized)
    except rfc8785.CanonicalizationError as exc:
        raise IncidentStateValidationError(
            (
                ContractViolation(
                    "CANONICALIZATION_FAILED",
                    (),
                    "validated IncidentState could not be serialized with RFC 8785",
                ),
            )
        ) from exc


def hash_incident_state(state: IncidentState) -> IncidentStateHash:
    """Hash the canonical full IncidentState projection with SHA-256."""
    canonical_bytes = canonical_incident_state_bytes(state)
    return IncidentStateHash(value=sha256(canonical_bytes).hexdigest())


def _normalize_for_state_hash(
    value: JsonValue,
    path: tuple[str | int, ...] = (),
    pattern_path: tuple[str, ...] = (),
) -> JsonValue:
    if isinstance(value, dict):
        return {
            key: _normalize_for_state_hash(
                nested_value,
                path + (key,),
                pattern_path + (key,),
            )
            for key, nested_value in value.items()
        }
    if isinstance(value, list):
        normalized = [
            _normalize_for_state_hash(
                item,
                path + (index,),
                pattern_path + ("*",),
            )
            for index, item in enumerate(value)
        ]
        if pattern_path in _SEMANTIC_SET_PATHS:
            encoded = [(rfc8785.dumps(item), item) for item in normalized]
            encoded.sort(key=lambda pair: pair[0])
            for index in range(1, len(encoded)):
                if encoded[index - 1][0] == encoded[index][0]:
                    raise IncidentStateValidationError(
                        (
                            ContractViolation(
                                "DUPLICATE_SET_ELEMENT",
                                path,
                                "semantic set contains duplicate canonical members",
                            ),
                        )
                    )
            return [item for _, item in encoded]
        return normalized
    return value
