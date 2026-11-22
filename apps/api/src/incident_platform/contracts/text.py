"""Shared free-text field types for controlled artifacts (PLAN-04 §4.1).

Text is kept exactly as received: no trimming and no Unicode normalization (§4.2).
"""

from typing import Annotated

from pydantic import AfterValidator, StrictStr
from pydantic_core import PydanticCustomError

from incident_platform.contracts.strict_json import find_json_value_problem


def _require_unicode_scalars(value: str) -> str:
    # A lone surrogate has no UTF-8 encoding: it would pass here and then fail in a
    # trace or export instead of at the boundary (review of #84, item 4).
    if find_json_value_problem(value) is not None:
        raise PydanticCustomError("INVALID_UNICODE", "text must contain only Unicode scalar values")
    return value


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise PydanticCustomError("BLANK_TEXT", "text must not be empty or whitespace-only")
    return value


Text = Annotated[StrictStr, AfterValidator(_require_unicode_scalars)]
NonBlankText = Annotated[Text, AfterValidator(_require_non_blank)]
