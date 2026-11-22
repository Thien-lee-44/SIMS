"""Shared raw-source and transformation-chain types for Evidence and Scenario."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StrictStr, StringConstraints

from incident_platform.contracts.fields import StableId

# φ_i's raw source reference: URI-like values fit, but whitespace and controls do not.
RawRef = Annotated[StrictStr, StringConstraints(pattern=r"^[\x21-\x7E]{1,512}$")]


class ProvenanceStep(BaseModel):
    """One ordered transformation in an evidence provenance chain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: StableId
    producer: StableId
