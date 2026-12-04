"""Save the check results for an output with source findings.

The reader opens saved observations. Check source access and approval separately.
"""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import StrictStr, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.acceptance_record import ObservedViolation
from incident_platform.output.full_model import FullRecord
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.output.reference_output import CommonBasis
from incident_platform.output.source_output_checks import (
    ObservedAcceptanceResult,
    ObservedClaimCheck,
    ObservedVerification,
)
from incident_platform.output.source_output_settings import ObservedOutputContext


class RecordedObservedVerification(FullRecord):
    claim_checks: tuple[ObservedClaimCheck, ...]
    violations: tuple[ObservedViolation, ...]


class RecordedObservedAcceptance(FullRecord):
    outcome: AcceptanceOutcome
    basis: CommonBasis
    output: ObservedStructuredOutput | None
    violations: tuple[ObservedViolation, ...]
    verification: RecordedObservedVerification | None
    operator_decision_requested: StrictStr | None

    def restored(self) -> ObservedAcceptanceResult:
        verification = self.verification
        return ObservedAcceptanceResult(
            self.outcome, self.basis, self.output, tuple(v.restored() for v in self.violations),
            None if verification is None else ObservedVerification(
                verification.claim_checks, tuple(v.restored() for v in verification.violations),
            ), self.operator_decision_requested,
        )


class ObservedAcceptanceRecord(FullRecord):
    schema_id: Literal["output_check_with_source_findings"]
    run_id: StableId
    incident_id: StableId
    context: ObservedOutputContext
    result: RecordedObservedAcceptance

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if (self.run_id, self.incident_id) != (self.context.run_id, self.context.incident_id):
            raise ValueError("observed acceptance context belongs to another attempt")
        if self.result.basis != self.context.basis:
            raise ValueError("observed result differs from its original basis")
        if self.result.output is not None and self.result.output.basis != self.context.basis:
            raise ValueError("observed output differs from its original basis")
        return self


def observed_acceptance_record(
    context: ObservedOutputContext, result: ObservedAcceptanceResult,
) -> ObservedAcceptanceRecord:
    verification = result.verification
    return ObservedAcceptanceRecord.model_validate({
        "schema_id": "output_check_with_source_findings",
        "run_id": context.run_id, "incident_id": context.incident_id, "context": context,
        "result": {
            "outcome": result.outcome, "basis": result.basis, "output": result.output,
            "violations": [v.to_dict() for v in result.violations],
            "verification": None if verification is None else {
                "claim_checks": verification.claim_checks,
                "violations": [v.to_dict() for v in verification.violations],
            }, "operator_decision_requested": result.operator_decision_requested,
        },
    })


def parse_observed_acceptance_record(value: object) -> ObservedAcceptanceRecord:
    document = copy_source_values(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected an artifact object")
    return ObservedAcceptanceRecord.model_validate(document)


def load_observed_acceptance_record(raw: str | bytes) -> ObservedAcceptanceRecord:
    return parse_observed_acceptance_record(strict_json_loads(raw))
