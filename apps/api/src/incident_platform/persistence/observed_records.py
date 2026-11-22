"""Exact immutable output_acceptance3 observations for policy3/output4.

Parsing records original observations, never fresh source or assessor authority.
"""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import StrictStr, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.acceptance_record import ObservedViolation
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.observed_acceptance import (
    ObservedAcceptanceResult,
    ObservedJudgment,
    ObservedVerification,
)
from incident_platform.output.observed_context import ObservedOutputContext
from incident_platform.output.common_model import CommonBasis
from incident_platform.output.observed_model import ObservedStructuredOutput
from incident_platform.output.full_model import FullRecord


class RecordedObservedVerification(FullRecord):
    judgments: tuple[ObservedJudgment, ...]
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
                verification.judgments, tuple(v.restored() for v in verification.violations),
            ), self.operator_decision_requested,
        )


class ObservedAcceptanceRecord(FullRecord):
    schema_id: Literal["output_acceptance"]
    schema_version: Literal["3.0.0"]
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
        "schema_id": "output_acceptance", "schema_version": "3.0.0",
        "run_id": context.run_id, "incident_id": context.incident_id, "context": context,
        "result": {
            "outcome": result.outcome, "basis": result.basis, "output": result.output,
            "violations": [v.to_dict() for v in result.violations],
            "verification": None if verification is None else {
                "judgments": verification.judgments,
                "violations": [v.to_dict() for v in verification.violations],
            }, "operator_decision_requested": result.operator_decision_requested,
        },
    })


def parse_observed_acceptance_record(value: object) -> ObservedAcceptanceRecord:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected an artifact object")
    check_envelope(document, "output_acceptance", frozenset({"3.0.0"}))
    return ObservedAcceptanceRecord.model_validate(document)


def load_observed_acceptance_record(raw: str | bytes) -> ObservedAcceptanceRecord:
    return parse_observed_acceptance_record(strict_json_loads(raw))
