"""Exact-version Digital Twin snapshot reader and revalidated JSON export."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue, ValidationError

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.model import (
    DT_SNAPSHOT_SCHEMA_ID,
    SUPPORTED_DT_SNAPSHOT_VERSIONS,
    DtSnapshot,
)


class DtSnapshotValidationError(ArtifactRejectedError):
    """Structured source rejection; missing data is never silently repaired."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} Digital Twin snapshot violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": DT_SNAPSHOT_SCHEMA_ID,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_dt_snapshot(artifact: object) -> DtSnapshot:
    """Resolve the exact source family/version before interpreting graph fields."""
    if not isinstance(artifact, Mapping):
        raise DtSnapshotValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(artifact, DT_SNAPSHOT_SCHEMA_ID, SUPPORTED_DT_SNAPSHOT_VERSIONS)
    return _validate(artifact)


def load_dt_snapshot_json(raw: str | bytes) -> DtSnapshot:
    """Untrusted UTF-8 boundary with duplicate-key and I-JSON/depth checks."""
    return parse_dt_snapshot(strict_json_loads(raw))


def dump_dt_snapshot(snapshot: DtSnapshot) -> dict[str, JsonValue]:
    """Revalidate detached nested values, including unchecked Pydantic models."""
    return cast(dict[str, JsonValue], _validate(snapshot).model_dump(mode="json"))


def _validate(value: object) -> DtSnapshot:
    try:
        return DtSnapshot.model_validate(value)
    except ValidationError as exc:
        raise DtSnapshotValidationError(tuple(violations_from_pydantic(exc))) from exc
