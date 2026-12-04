"""Report an unrecognized record kind."""

import re
from enum import StrEnum

from incident_platform.contracts.errors import ArtifactRejectedError

SCHEMA_ID_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


class EnvelopeErrorCode(StrEnum):
    UNKNOWN_SCHEMA_ID = "UNKNOWN_SCHEMA_ID"


class EnvelopeError(ArtifactRejectedError):
    """The record kind does not match the selected reader."""

    def __init__(
        self,
        code: EnvelopeErrorCode,
        *,
        schema_id: object = None,
    ) -> None:
        super().__init__(code.value)
        self.code = code
        self.schema_id = schema_id

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code.value, "schema_id": self.schema_id}
