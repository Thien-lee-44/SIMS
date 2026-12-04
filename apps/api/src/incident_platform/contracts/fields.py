"""Field types used by scenario and evidence records."""

from typing import Annotated, Literal

from pydantic import Field, StrictInt, StrictStr, StringConstraints
from pydantic_core import PydanticCustomError

from incident_platform.contracts.errors import DUPLICATE_SET_ELEMENT
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER

# Keep IDs as supplied.
MAX_STABLE_ID_LENGTH = 128
StableId = Annotated[
    StrictStr,
    StringConstraints(
        pattern=rf"^[A-Za-z0-9](?:[A-Za-z0-9._:-]{{0,{MAX_STABLE_ID_LENGTH - 2}}}[A-Za-z0-9])?$"
    ),
]
Modality = Literal["sensor", "image", "field_report"]
# Each accepted update advances this incident's state revision.
StateVersion = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]


def reject_duplicates[T](values: tuple[T, ...]) -> tuple[T, ...]:
    """Set-declared collections keep author order but reject duplicate elements."""
    if len(set(values)) != len(values):
        raise PydanticCustomError(DUPLICATE_SET_ELEMENT, "set contains duplicate elements")
    return values
