"""Version-gated EvidenceRecord reader and JSON-ready (not JCS/hash) export."""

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
from incident_platform.evidence.model import (
    EVIDENCE_SCHEMA_ID,
    EVIDENCE_SCHEMA_VERSION,
    SUPPORTED_EVIDENCE_SCHEMA_VERSIONS,
    AnyEvidenceRecord,
    EvidenceRecord,
    EvidenceRecordV2,
)


class EvidenceValidationError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} evidence validation violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": EVIDENCE_SCHEMA_ID,
            "violations": [v.to_dict() for v in self.violations],
        }


def parse_evidence(
    artifact: object, *, max_violations: int | None = None
) -> AnyEvidenceRecord:
    """Validate the entire record; return full diagnostics unless a caller bounds them."""
    if not isinstance(artifact, Mapping):
        raise EvidenceValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    version = check_envelope(artifact, EVIDENCE_SCHEMA_ID, SUPPORTED_EVIDENCE_SCHEMA_VERSIONS)
    try:
        if version == EVIDENCE_SCHEMA_VERSION:
            return EvidenceRecord.model_validate(artifact)
        return EvidenceRecordV2.model_validate(artifact)
    except ValidationError as exc:
        raise EvidenceValidationError(
            tuple(violations_from_pydantic(exc, max_violations=max_violations))
        ) from exc


def load_evidence_json(raw: str | bytes) -> AnyEvidenceRecord:
    """Use this boundary for untrusted JSON, including duplicate-key detection."""
    return parse_evidence(strict_json_loads(raw))


def dump_evidence(record: AnyEvidenceRecord) -> dict[str, JsonValue]:
    """Revalidate before exporting; Pydantic's model_copy/construct can bypass validation."""
    try:
        validated: AnyEvidenceRecord
        if isinstance(record, EvidenceRecord):
            validated = EvidenceRecord.model_validate(record)
        else:
            validated = EvidenceRecordV2.model_validate(record)
    except ValidationError as exc:
        raise EvidenceValidationError(tuple(violations_from_pydantic(exc))) from exc
    return cast(dict[str, JsonValue], validated.model_dump(mode="json", exclude_none=True))
