"""Read evidence in a supported format and export JSON data."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue, ValidationError

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.model import (
    AnyEvidenceRecord,
    EvidenceKind,
    EvidenceRecord,
    EvidenceWithSource,
)

_EVIDENCE_READERS: dict[str, type[EvidenceRecord] | type[EvidenceWithSource]] = {
    EvidenceKind.RECORD: EvidenceRecord,
    EvidenceKind.WITH_SOURCE: EvidenceWithSource,
}


class EvidenceValidationError(ArtifactRejectedError):
    def __init__(
        self, violations: tuple[ContractViolation, ...], kind: EvidenceKind = EvidenceKind.RECORD
    ) -> None:
        super().__init__(f"{len(violations)} evidence validation error(s)")
        self.violations = violations
        self.kind = kind

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": self.kind,
            "violations": [v.to_dict() for v in self.violations],
        }


def parse_evidence(
    artifact: object, *, max_violations: int | None = None
) -> AnyEvidenceRecord:
    """Check the whole record and report errors up to the requested limit."""
    if not isinstance(artifact, Mapping):
        raise EvidenceValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    kind = artifact.get("schema_id")
    if not isinstance(kind, str) or (reader := _EVIDENCE_READERS.get(kind)) is None:
        raise EnvelopeError(EnvelopeErrorCode.UNKNOWN_SCHEMA_ID, schema_id=kind)
    try:
        return reader.model_validate(artifact)
    except ValidationError as exc:
        raise EvidenceValidationError(
            tuple(violations_from_pydantic(exc, max_violations=max_violations)), EvidenceKind(kind)
        ) from exc


def load_evidence_json(raw: str | bytes) -> AnyEvidenceRecord:
    """Read untrusted JSON and reject duplicate keys."""
    return parse_evidence(strict_json_loads(raw))


def dump_evidence(record: AnyEvidenceRecord) -> dict[str, JsonValue]:
    """Revalidate before exporting; Pydantic's model_copy/construct can bypass validation."""
    kind = EvidenceKind.RECORD if isinstance(record, EvidenceRecord) else EvidenceKind.WITH_SOURCE
    try:
        validated: AnyEvidenceRecord
        if isinstance(record, EvidenceRecord):
            validated = EvidenceRecord.model_validate(record)
        else:
            validated = EvidenceWithSource.model_validate(record)
    except ValidationError as exc:
        raise EvidenceValidationError(tuple(violations_from_pydantic(exc)), kind) from exc
    return cast(dict[str, JsonValue], validated.model_dump(mode="json", exclude_none=True))
