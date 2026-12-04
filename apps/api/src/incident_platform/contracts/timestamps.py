"""Write times in UTC and keep their exact precision."""

import re
from datetime import UTC, datetime
from typing import Annotated

from pydantic import BeforeValidator
from pydantic_core import PydanticCustomError

from incident_platform.contracts.errors import INVALID_TIMESTAMP

_RFC3339 = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt]"
    r"[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?"
    r"(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def normalize_timestamp(value: object) -> str:
    """Require a known time zone offset and precision of up to six decimal places."""
    if (
        not isinstance(value, str)
        or _RFC3339.fullmatch(value) is None
        # Evidence needs a known time. RFC 3339 uses -00:00 for an unknown offset.
        or value.endswith("-00:00")
    ):
        raise PydanticCustomError(
            INVALID_TIMESTAMP,
            "expected timezone-qualified RFC 3339 with at most six fractional digits",
        )
    try:
        instant = datetime.fromisoformat(value.upper()).astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise PydanticCustomError(
            INVALID_TIMESTAMP, "timestamp is not representable as a UTC datetime"
        ) from exc
    return instant.isoformat(timespec="microseconds").replace("+00:00", "Z")


UtcTimestamp = Annotated[str, BeforeValidator(normalize_timestamp)]
