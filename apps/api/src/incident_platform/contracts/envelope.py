"""Schema-version envelope reader (PLAN-04A, schema-versioning-conventions §2)."""

import re
from collections.abc import Mapping
from enum import StrEnum

from incident_platform.contracts.errors import ArtifactRejectedError

SCHEMA_ID_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
SCHEMA_VERSION_PATTERN = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


class EnvelopeErrorCode(StrEnum):
    MISSING_SCHEMA_VERSION = "MISSING_SCHEMA_VERSION"
    INVALID_SCHEMA_VERSION = "INVALID_SCHEMA_VERSION"
    UNKNOWN_SCHEMA_ID = "UNKNOWN_SCHEMA_ID"
    UNSUPPORTED_SCHEMA_VERSION = "UNSUPPORTED_SCHEMA_VERSION"


class EnvelopeError(ArtifactRejectedError):
    """Envelope rejection. Received values are reported as received, never fabricated."""

    def __init__(
        self,
        code: EnvelopeErrorCode,
        *,
        schema_id: object = None,
        received_schema_version: object = None,
        supported_schema_versions: tuple[str, ...] = (),
    ) -> None:
        super().__init__(code.value)
        self.code = code
        self.schema_id = schema_id
        self.received_schema_version = received_schema_version
        self.supported_schema_versions = supported_schema_versions

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"code": self.code.value, "schema_id": self.schema_id}
        if self.code is EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION:
            result["received_schema_version"] = self.received_schema_version
            result["supported_schema_versions"] = list(self.supported_schema_versions)
        return result


def check_envelope(
    artifact: Mapping[str, object],
    expected_schema_id: str,
    supported_versions: frozenset[str],
) -> str:
    """Verify envelope form, family and exact version support; return the version.

    A reader registers exactly one family here, so any other well-formed family is
    unknown to it. Matching MAJOR alone never grants support (§2.3).
    """
    if "schema_version" not in artifact:
        raise EnvelopeError(
            EnvelopeErrorCode.MISSING_SCHEMA_VERSION, schema_id=artifact.get("schema_id")
        )
    version = artifact["schema_version"]
    if not isinstance(version, str) or SCHEMA_VERSION_PATTERN.fullmatch(version) is None:
        raise EnvelopeError(
            EnvelopeErrorCode.INVALID_SCHEMA_VERSION, schema_id=artifact.get("schema_id")
        )
    schema_id = artifact.get("schema_id")
    if (
        not isinstance(schema_id, str)
        or SCHEMA_ID_PATTERN.fullmatch(schema_id) is None
        or schema_id != expected_schema_id
    ):
        raise EnvelopeError(EnvelopeErrorCode.UNKNOWN_SCHEMA_ID, schema_id=schema_id)
    if version not in supported_versions:
        raise EnvelopeError(
            EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION,
            schema_id=schema_id,
            received_schema_version=version,
            supported_schema_versions=tuple(sorted(supported_versions)),
        )
    return version
