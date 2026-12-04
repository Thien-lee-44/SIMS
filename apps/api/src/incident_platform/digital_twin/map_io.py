"""Read and write Digital Twin maps in the exact saved format."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue, ValidationError

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.map_model import (
    BUILDING_MAP_KIND,
    DigitalTwinMap,
)


class MapValidationError(ArtifactRejectedError):
    """Structured source rejection; missing data is never silently repaired."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} Digital Twin map error(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": BUILDING_MAP_KIND,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_dt_map(artifact: object) -> DigitalTwinMap:
    """Check the map kind and its graph fields."""
    if not isinstance(artifact, Mapping):
        raise MapValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    return _check_dt_map(artifact)


def load_dt_map_json(raw: str | bytes) -> DigitalTwinMap:
    """Read a map from UTF-8 JSON and check the key and depth rules."""
    return parse_dt_map(strict_json_loads(raw))


def dump_dt_map(building_map: DigitalTwinMap) -> dict[str, JsonValue]:
    """Check the original nested values before writing the building map as JSON."""
    return cast(dict[str, JsonValue], _check_dt_map(building_map).model_dump(mode="json"))


def _check_dt_map(value: object) -> DigitalTwinMap:
    try:
        return DigitalTwinMap.model_validate(value)
    except ValidationError as exc:
        raise MapValidationError(tuple(violations_from_pydantic(exc))) from exc
