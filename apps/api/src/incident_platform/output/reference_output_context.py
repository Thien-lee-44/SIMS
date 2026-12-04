"""Read the policy and source list used to check cited output."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import find_json_value_problem, strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.inference.model import PositiveInt
from incident_platform.output.full_io import parse_exact_output
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.policy import (
    AssessorIdentity,
    ExecutionCounts,
    OutputValidationPolicy,
)
from incident_platform.output.reference_output import (
    CommonBasis,
    CommonStructuredOutput,
    ContextReference,
    RawEvidenceScopeBasis,
    SopReference,
)
from incident_platform.sop.raw_evaluation import RawSopEvaluationRef


class CommonAcceptancePolicy(FullRecord):
    schema_id: Literal["output_context_policy"]
    policy: OutputValidationPolicy
    assessor: AssessorIdentity
    assessor_timeout_ms: PositiveInt
    handoff_decision_requested: NonBlankText


def parse_common_policy(value: object) -> CommonAcceptancePolicy:
    original = copy_source_values(value)
    if not isinstance(original, Mapping):
        raise TypeError("expected a policy object")
    if find_json_value_problem(original) is not None:
        raise ValueError("invalid JSON value in policy")
    return CommonAcceptancePolicy.model_validate(original)


def load_common_policy(raw: str | bytes) -> CommonAcceptancePolicy:
    return parse_common_policy(strict_json_loads(raw))


def common_policy_hash(value: CommonAcceptancePolicy) -> str:
    return (
        "sha256-"
        + hash_bytes(write_stable_json(parse_common_policy(value).model_dump(mode="json")))
    )


def parse_common_output(value: object) -> CommonStructuredOutput:
    if isinstance(value, str | bytes):
        value = strict_json_loads(value)
    return parse_exact_output(value, CommonStructuredOutput)


class CommonOutputContext(FullRecord):
    schema_id: Literal["output_context"]
    run_id: StableId
    incident_id: StableId
    basis: CommonBasis
    evidence_sources: EvidenceRefs
    sop_evaluations: Annotated[tuple[SopReference, ...], AfterValidator(reject_duplicates)]
    dt_contexts: Annotated[tuple[ContextReference, ...], AfterValidator(reject_duplicates)]
    counts: ExecutionCounts
    bundle: CommonAcceptancePolicy

    @model_validator(mode="after")
    def _scope(self) -> Self:
        raw = isinstance(self.basis, RawEvidenceScopeBasis)
        basis = self.basis if isinstance(self.basis, RawEvidenceScopeBasis) else self.basis.state
        if (self.run_id, self.incident_id) != (basis.run_id, basis.incident_id):
            raise ValueError("context basis differs from run/incident")
        if any(isinstance(ref, RawSopEvaluationRef) != raw for ref in self.sop_evaluations):
            raise ValueError("SOP source family differs from context basis")
        if any(isinstance(ref, RawDtContextRef) != raw for ref in self.dt_contexts):
            raise ValueError("The Digital Twin source type does not match the inputs for this reply.")
        for refs, field in (
            (self.sop_evaluations, "evaluation_id"),
            (self.dt_contexts, "context_id"),
        ):
            if len({getattr(ref, field) for ref in refs}) != len(refs):
                raise ValueError("duplicate source identity")
        return self
