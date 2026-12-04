"""Verdicts for checks of individual claims."""

from typing import Final, Literal

CLAIM_SUPPORTED: Final = "supported"
CLAIM_UNSUPPORTED: Final = "unsupported"
CLAIM_UNCERTAIN: Final = "uncertain"

ClaimVerdict = Literal["supported", "unsupported", "uncertain"]
