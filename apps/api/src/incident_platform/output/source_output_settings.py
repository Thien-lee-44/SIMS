"""Set which source reads and checks an output needs."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.inference.model import PositiveInt
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.output_with_source_findings import ObservedSopReference
from incident_platform.output.policy import (
    AssessorIdentity,
    ExecutionCounts,
    OutputValidationPolicy,
)
from incident_platform.output.reference_output import (
    CommonBasis,
    ContextReference,
    RawEvidenceScopeBasis,
)
from incident_platform.sop.location_models import RawCaseEvaluationRef


class ObservedAcceptancePolicy(FullRecord):
    schema_id: Literal["source_checked_output_policy"]
    policy: OutputValidationPolicy
    assessor: AssessorIdentity
    assessor_timeout_ms: PositiveInt
    handoff_decision_requested: NonBlankText


def observed_policy_version(value: ObservedAcceptancePolicy) -> str:
    checked = ObservedAcceptancePolicy.model_validate(value)
    return "sha256-" + hash_bytes(write_stable_json(checked.model_dump(mode="json")))


class ObservedOutputContext(FullRecord):
    schema_id: Literal["source_checked_output_context"]
    run_id: StableId
    incident_id: StableId
    basis: CommonBasis
    evidence_sources: EvidenceRefs
    sop_evaluations: Annotated[
        tuple[ObservedSopReference, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]
    dt_contexts: Annotated[tuple[ContextReference, ...], AfterValidator(reject_duplicates)]
    source_receipt_ids: Annotated[
        tuple[StableId, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]
    counts: ExecutionCounts
    bundle: ObservedAcceptancePolicy

    @model_validator(mode="after")
    def _scope(self) -> Self:
        raw = isinstance(self.basis, RawEvidenceScopeBasis)
        basis = self.basis if isinstance(self.basis, RawEvidenceScopeBasis) else self.basis.state
        if (self.run_id, self.incident_id) != (basis.run_id, basis.incident_id):
            raise ValueError("context differs from exact run/incident basis")
        if any(isinstance(ref, RawCaseEvaluationRef) != raw for ref in self.sop_evaluations):
            raise ValueError("SOP source family differs from context basis")
        if any(isinstance(ref, RawDtContextRef) != raw for ref in self.dt_contexts):
            raise ValueError("The Digital Twin source type does not match the inputs for this reply.")
        for refs, field in ((self.sop_evaluations, "evaluation_id"), (self.dt_contexts, "context_id")):
            if len({getattr(ref, field) for ref in refs}) != len(refs):
                raise ValueError("duplicate source identity")
        return self
