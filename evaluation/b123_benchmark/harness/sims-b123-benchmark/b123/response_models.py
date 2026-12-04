"""Keep the model response envelopes separate from native SIMS records."""

from __future__ import annotations

from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.persistence.roles.source_role_records import ObservedRoleResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, model_validator


class EvidenceConflictReview(BaseModel):
    """A benchmark annotation, never an authoritative IncidentState conflict."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    evidence_ids_a: tuple[StrictStr, ...] = Field(min_length=1)
    evidence_ids_b: tuple[StrictStr, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def disjoint_nonempty_sides(self) -> EvidenceConflictReview:
        a, b = self.evidence_ids_a, self.evidence_ids_b
        if any(not value.strip() for value in (*a, *b)):
            raise ValueError("Evidence identifiers cannot be blank")
        if len(set(a)) != len(a) or len(set(b)) != len(b) or set(a) & set(b):
            raise ValueError("Conflict sides must contain distinct and disjoint evidence IDs")
        return self


class EvidenceReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    conflicts: tuple[EvidenceConflictReview, ...]
    mandatory_information_missing: StrictBool


class BenchmarkDecision(BaseModel):
    """Common reporting envelope; output still crosses the native decision gate."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    output: ObservedStructuredOutput
    evidence_review: EvidenceReview


class PlanningResponse(BaseModel):
    """Use an object root while planning chooses proposals or a final decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    response: BenchmarkDecision | ObservedRoleResponse
