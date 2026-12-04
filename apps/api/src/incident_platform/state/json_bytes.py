"""Write stable incident state JSON and calculate its hash."""

from dataclasses import dataclass

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import JsonEncodingError, write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.errors import (
    DUPLICATE_SET_ELEMENT,
    JSON_ENCODING_FAILED,
    ContractViolation,
)
from incident_platform.state.loader import IncidentStateValidationError, dump_incident_state
from incident_platform.state.model import IncidentState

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
    hash_algorithm: str = SHA256_ALGORITHM
    json_format: str = JSON_FORMAT_RFC8785


def incident_state_json_bytes(state: IncidentState) -> bytes:
    """Write the complete state as stable JSON so readers can check its hash."""
    normalized = _normalize_for_state_hash(dump_incident_state(state))
    try:
        return write_stable_json(normalized)
    except JsonEncodingError as exc:
        raise IncidentStateValidationError(
            (
                ContractViolation(
                    JSON_ENCODING_FAILED,
                    (),
                    "Could not write the checked incident state as stable JSON.",
                ),
            )
        ) from exc


def hash_incident_state(state: IncidentState) -> IncidentStateHash:
    state_bytes = incident_state_json_bytes(state)
    return IncidentStateHash(value=hash_bytes(state_bytes))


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
            encoded = [(write_stable_json(item), item) for item in normalized]
            encoded.sort(key=lambda pair: pair[0])
            for index in range(1, len(encoded)):
                if encoded[index - 1][0] == encoded[index][0]:
                    raise IncidentStateValidationError(
                        (
                            ContractViolation(
                                DUPLICATE_SET_ELEMENT,
                                path,
                                "Two items in this set have the same JSON bytes.",
                            ),
                        )
                    )
            return [item for _, item in encoded]
        return normalized
    return value
