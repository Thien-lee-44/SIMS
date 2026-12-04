"""Hash both the saved state and its save details."""

from dataclasses import dataclass
from typing import cast

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import JsonEncodingError, write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.errors import JSON_ENCODING_FAILED, ContractViolation
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.saved_state import (
    SavedIncidentState,
    SavedStateValidationError,
    dump_saved_state,
)

SAVED_STATE_HASH_FIELDS_ID = "saved_state_record"


@dataclass(frozen=True)
class SavedStateHash:
    value: str
    hash_algorithm: str = SHA256_ALGORITHM
    json_format: str = JSON_FORMAT_RFC8785
    hash_fields: str = SAVED_STATE_HASH_FIELDS_ID


def saved_state_hash_bytes(saved_state: SavedIncidentState) -> bytes:
    document = dump_saved_state(saved_state)
    # Use the same rules for list order as the state hash.
    document["state"] = cast(
        JsonValue,
        strict_json_loads(incident_state_json_bytes(parse_incident_state(document["state"]))),
    )
    try:
        return write_stable_json(document)
    except JsonEncodingError as exc:
        raise SavedStateValidationError(
            (
                ContractViolation(
                    JSON_ENCODING_FAILED, (), "Could not write the saved state as stable JSON."
                ),
            )
        ) from exc


def hash_saved_state(saved_state: SavedIncidentState) -> SavedStateHash:
    """Check the saved file's identity. The history store proves it was committed."""
    return SavedStateHash(value=hash_bytes(saved_state_hash_bytes(saved_state)))
