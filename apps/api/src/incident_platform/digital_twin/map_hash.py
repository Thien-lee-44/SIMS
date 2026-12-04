"""Write the Digital Twin map as stable JSON and hash the bytes."""

from dataclasses import dataclass
from typing import cast

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import JsonEncodingError, write_stable_json
from incident_platform.contracts.artifact_references import (
    DT_MAP_HASH_FIELDS_ID,
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
)
from incident_platform.contracts.errors import JSON_ENCODING_FAILED, ContractViolation
from incident_platform.digital_twin.map_io import MapValidationError, _check_dt_map
from incident_platform.digital_twin.map_model import DigitalTwinMap


@dataclass(frozen=True)
class MapHash:
    value: str
    hash_algorithm: str = SHA256_ALGORITHM
    json_format: str = JSON_FORMAT_RFC8785
    hash_fields: str = DT_MAP_HASH_FIELDS_ID


def dt_map_hash_bytes(building_map: DigitalTwinMap) -> bytes:
    """Sort the entity and relation sets for hashing. Keep the order of source notes."""
    return _encode_checked_map(_check_dt_map(building_map))


def _encode_checked_map(source_map: DigitalTwinMap) -> bytes:
    document = cast(dict[str, JsonValue], source_map.model_dump(mode="json"))
    try:
        # The map check gives every entry a unique ID before sorting.
        for field in ("entities", "relations"):
            document[field] = sorted(cast(list[JsonValue], document[field]), key=write_stable_json)
        return write_stable_json(document)
    except JsonEncodingError as exc:
        raise MapValidationError(
            (
                ContractViolation(
                    JSON_ENCODING_FAILED,
                    (),
                    "Could not write the checked map as stable JSON.",
                ),
            )
        ) from exc


def hash_dt_map(building_map: DigitalTwinMap) -> MapHash:
    return _hash_checked_map(_check_dt_map(building_map))


def _hash_checked_map(source_map: DigitalTwinMap) -> MapHash:
    """Hash the checked map that the caller will use."""
    return MapHash(value=hash_bytes(_encode_checked_map(source_map)))
