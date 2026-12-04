"""Source details and processing steps in evidence and scenarios."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StrictStr, StringConstraints

from incident_platform.contracts.fields import StableId

# φ_i's raw source reference: URI-like values fit, but whitespace and controls do not.
RawRef = Annotated[StrictStr, StringConstraints(pattern=r"^[\x21-\x7E]{1,512}$")]


class ProcessingStep(BaseModel):
    """One ordered transformation in an evidence processing steps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: StableId
    producer: StableId
