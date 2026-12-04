"""Read and save the original acceptance result.

The archive checker reads the sources again before trusting the saved result.
"""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import StrictInt, StrictStr, ValidationError, model_validator

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.storage.run_records import ExperimentRecordError
from incident_platform.output.acceptance import AcceptanceOutcome, AcceptanceResult
from incident_platform.output.full_acceptance import FullAttemptAcceptance
from incident_platform.output.full_model import FullRecord, FullStructuredOutput, OutputBasis
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.output.verifier import ClaimCheck, ClaimVerificationResult


class ObservedViolation(FullRecord):
    code: StrictStr
    loc: tuple[StrictStr | StrictInt, ...]
    message: StrictStr

    def restored(self) -> ContractViolation:
        return ContractViolation(self.code, self.loc, self.message)


class ObservedVerification(FullRecord):
    claim_checks: tuple[ClaimCheck, ...]
    violations: tuple[ObservedViolation, ...]


class ObservedAcceptance(FullRecord):
    outcome: AcceptanceOutcome
    basis: OutputBasis
    output: FullStructuredOutput | None
    violations: tuple[ObservedViolation, ...]
    verification: ObservedVerification | None
    operator_decision_requested: StrictStr | None

    def restored(self) -> AcceptanceResult:
        verification = self.verification
        return AcceptanceResult(
            self.outcome, self.basis, self.output,
            tuple(v.restored() for v in self.violations),
            None if verification is None else ClaimVerificationResult(
                verification.claim_checks, tuple(v.restored() for v in verification.violations),
            ), self.operator_decision_requested,
        )


class OutputAcceptanceRecord(FullRecord):
    schema_id: Literal["state_output_check"]
    run_id: StableId
    incident_id: StableId
    bundle: AcceptancePolicyBundle
    context: FullOutputContext | None
    result: ObservedAcceptance | None

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if self.context is None:
            if self.result is not None:
                raise ValueError("The output check needs the context used to make it.")
            return self
        if (self.context.run_id, self.context.incident_id) != (self.run_id, self.incident_id):
            raise ValueError("The context belongs to a different run or incident.")
        if (
            self.context.policy != self.bundle.policy
            or self.context.handoff_decision_requested != self.bundle.handoff_decision_requested
        ):
            raise ValueError("The context does not match the saved output rules or handoff request.")
        if self.result is not None and self.result.basis != self.context.basis:
            raise ValueError("The output check uses different input data from the saved context.")
        return self

    def restored(self) -> FullAttemptAcceptance:
        return FullAttemptAcceptance(
            self.bundle, self.context, None if self.result is None else self.result.restored(),
        )


def acceptance_record(
    run_id: str, incident_id: str, observation: FullAttemptAcceptance,
) -> OutputAcceptanceRecord:
    result = observation.result
    verification = None if result is None else result.verification
    return OutputAcceptanceRecord.model_validate({
        "schema_id": "state_output_check",
        "run_id": run_id, "incident_id": incident_id, "bundle": observation.bundle,
        "context": observation.context,
        "result": None if result is None else {
            "outcome": result.outcome, "basis": result.basis, "output": result.output,
            "violations": [v.to_dict() for v in result.violations],
            "verification": None if verification is None else {
                "claim_checks": verification.claim_checks,
                "violations": [v.to_dict() for v in verification.violations],
            }, "operator_decision_requested": result.operator_decision_requested,
        },
    })


def load_acceptance_record(raw: str | bytes) -> OutputAcceptanceRecord:
    return parse_acceptance_record(strict_json_loads(raw))


def parse_acceptance_record(value: object) -> OutputAcceptanceRecord:
    try:
        document = copy_source_values(value)
    except SourceCopyError as exc:
        raise ExperimentRecordError("state_output_check", exc.violations) from exc
    if not isinstance(document, Mapping):
        raise ExperimentRecordError(
            "state_output_check", (ContractViolation(NOT_AN_OBJECT, (), "expected object"),),
        )
    try:
        return OutputAcceptanceRecord.model_validate(document)
    except ValidationError as exc:
        raise ExperimentRecordError(
            "state_output_check", tuple(violations_from_pydantic(exc)),
        ) from exc
