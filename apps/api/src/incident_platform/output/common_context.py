"""Output3 application-selected context and exact policy2; values are not authority."""

from collections.abc import Mapping
from hashlib import sha256
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import AfterValidator, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import find_json_value_problem, strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.inference.model import PositiveInt
from incident_platform.output.common_model import (
    BoundRawBasis,
    CommonBasis,
    CommonStructuredOutput,
    ContextReference,
    SopReference,
)
from incident_platform.output.full_io import parse_exact_output
from incident_platform.output.full_model import EvidenceRefs, FullRecord
from incident_platform.output.full_validator import ExecutionCounts, OutputValidationPolicy
from incident_platform.output.policy import AssessorIdentity
from incident_platform.sop.raw_sources import RawSopEvaluationRef


class CommonAcceptancePolicy(FullRecord):
    schema_id: Literal["acceptance_policy_bundle"]
    schema_version: Literal["2.0.0"]
    validator_version: Literal["common-output-validator-r2"]
    output_schema_version: Literal["3.0.0"]
    policy: OutputValidationPolicy
    assessor: AssessorIdentity
    assessor_timeout_ms: PositiveInt
    handoff_decision_requested: NonBlankText


def parse_common_policy(value: object) -> CommonAcceptancePolicy:
    original = source_snapshot(value)
    if not isinstance(original, Mapping):
        raise TypeError("expected a policy object")
    check_envelope(original, "acceptance_policy_bundle", frozenset({"2.0.0"}))
    if find_json_value_problem(original) is not None:
        raise ValueError("invalid JSON value in policy")
    return CommonAcceptancePolicy.model_validate(original)


def load_common_policy(raw: str | bytes) -> CommonAcceptancePolicy:
    return parse_common_policy(strict_json_loads(raw))


def common_policy_version(value: CommonAcceptancePolicy) -> str:
    return (
        "sha256-"
        + sha256(rfc8785.dumps(parse_common_policy(value).model_dump(mode="json"))).hexdigest()
    )


def parse_common_output(value: object) -> CommonStructuredOutput:
    if isinstance(value, str | bytes):
        value = strict_json_loads(value)
    return parse_exact_output(value, CommonStructuredOutput, "3.0.0")


class CommonOutputContext(FullRecord):
    schema_id: Literal["output_acceptance_context"]
    schema_version: Literal["1.0.0"]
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
        raw = isinstance(self.basis, BoundRawBasis)
        basis = self.basis if isinstance(self.basis, BoundRawBasis) else self.basis.state
        if (self.run_id, self.incident_id) != (basis.run_id, basis.incident_id):
            raise ValueError("context basis differs from run/incident")
        if any(isinstance(ref, RawSopEvaluationRef) != raw for ref in self.sop_evaluations):
            raise ValueError("SOP source family differs from context basis")
        if any(isinstance(ref, RawDtContextRef) != raw for ref in self.dt_contexts):
            raise ValueError("DT source family differs from context basis")
        for refs, field in (
            (self.sop_evaluations, "evaluation_id"),
            (self.dt_contexts, "context_id"),
        ):
            if len({getattr(ref, field) for ref in refs}) != len(refs):
                raise ValueError("duplicate source identity")
        return self
