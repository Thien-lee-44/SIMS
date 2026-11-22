"""Exact output4 context and policy3, separate from native output3 readers."""

from hashlib import sha256
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import AfterValidator, Field, model_validator

from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.inference.model import PositiveInt
from incident_platform.output.common_model import BoundRawBasis, CommonBasis, ContextReference
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.full_validator import ExecutionCounts, OutputValidationPolicy
from incident_platform.output.observed_model import ObservedSopReference
from incident_platform.output.policy import AssessorIdentity
from incident_platform.sop.location_models import RawEvaluationRefV2


class ObservedAcceptancePolicy(FullRecord):
    schema_id: Literal["acceptance_policy_bundle"]
    schema_version: Literal["3.0.0"]
    validator_version: Literal["observed-output-validator-r1"]
    output_schema_version: Literal["4.0.0"]
    policy: OutputValidationPolicy
    assessor: AssessorIdentity
    assessor_timeout_ms: PositiveInt
    handoff_decision_requested: NonBlankText


def observed_policy_version(value: ObservedAcceptancePolicy) -> str:
    checked = ObservedAcceptancePolicy.model_validate(value)
    return "sha256-" + sha256(rfc8785.dumps(checked.model_dump(mode="json"))).hexdigest()


class ObservedOutputContext(FullRecord):
    schema_id: Literal["output_acceptance_context"]
    schema_version: Literal["2.0.0"]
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
        raw = isinstance(self.basis, BoundRawBasis)
        basis = self.basis if isinstance(self.basis, BoundRawBasis) else self.basis.state
        if (self.run_id, self.incident_id) != (basis.run_id, basis.incident_id):
            raise ValueError("context differs from exact run/incident basis")
        if any(isinstance(ref, RawEvaluationRefV2) != raw for ref in self.sop_evaluations):
            raise ValueError("SOP source family differs from context basis")
        if any(isinstance(ref, RawDtContextRef) != raw for ref in self.dt_contexts):
            raise ValueError("DT source family differs from context basis")
        for refs, field in ((self.sop_evaluations, "evaluation_id"), (self.dt_contexts, "context_id")):
            if len({getattr(ref, field) for ref in refs}) != len(refs):
                raise ValueError("duplicate source identity")
        return self
