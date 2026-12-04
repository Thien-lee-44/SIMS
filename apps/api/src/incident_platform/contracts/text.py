"""Text fields for saved records.

Text is kept exactly as received: no trimming and no Unicode normalization.
"""

from typing import Annotated

from pydantic import AfterValidator, StrictStr
from pydantic_core import PydanticCustomError

from incident_platform.contracts.errors import BLANK_TEXT, INVALID_UNICODE
from incident_platform.contracts.strict_json import find_json_value_problem


def _require_unicode_scalars(value: str) -> str:
    # A lone surrogate has no UTF-8 encoding: it would pass here and then fail in a
    # trace or export instead of when the text is first checked.
    if find_json_value_problem(value) is not None:
        raise PydanticCustomError(INVALID_UNICODE, "text must contain only Unicode scalar values")
    return value


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise PydanticCustomError(BLANK_TEXT, "text must not be empty or whitespace-only")
    return value


Text = Annotated[StrictStr, AfterValidator(_require_unicode_scalars)]
NonBlankText = Annotated[Text, AfterValidator(_require_non_blank)]
