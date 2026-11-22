"""Immutable observed acceptance companion; retention is not fresh authority.

The archive verifier separately recomputes current acceptance using installed
sources and assessor. Parsing this record alone never authorizes an output.
"""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import StrictInt, StrictStr, ValidationError, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.full_acceptance import FullAttemptAcceptance
from incident_platform.experiments.records import ExperimentRecordError
from incident_platform.output.acceptance import AcceptanceOutcome, AcceptanceResult
from incident_platform.output.full_model import FullRecord, FullStructuredOutput, OutputBasis
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.output.verifier import ClaimJudgment, ClaimVerificationResult


class ObservedViolation(FullRecord):
    code: StrictStr
    loc: tuple[StrictStr | StrictInt, ...]
    message: StrictStr

    def restored(self) -> ContractViolation:
        return ContractViolation(self.code, self.loc, self.message)


class ObservedVerification(FullRecord):
    judgments: tuple[ClaimJudgment, ...]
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
                verification.judgments, tuple(v.restored() for v in verification.violations),
            ), self.operator_decision_requested,
        )


class OutputAcceptanceRecord(FullRecord):
    schema_id: Literal["output_acceptance"]
    schema_version: Literal["1.0.0"]
    run_id: StableId
    incident_id: StableId
    bundle: AcceptancePolicyBundle
    context: FullOutputContext | None
    result: ObservedAcceptance | None

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if self.context is None:
            if self.result is not None:
                raise ValueError("acceptance result requires its original context")
            return self
        if (self.context.run_id, self.context.incident_id) != (self.run_id, self.incident_id):
            raise ValueError("acceptance context differs from companion scope")
        if (
            self.context.policy != self.bundle.policy
            or self.context.handoff_decision_requested != self.bundle.handoff_decision_requested
        ):
            raise ValueError("acceptance context differs from retained policy")
        if self.result is not None and self.result.basis != self.context.basis:
            raise ValueError("acceptance result differs from original context basis")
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
        "schema_id": "output_acceptance", "schema_version": "1.0.0",
        "run_id": run_id, "incident_id": incident_id, "bundle": observation.bundle,
        "context": observation.context,
        "result": None if result is None else {
            "outcome": result.outcome, "basis": result.basis, "output": result.output,
            "violations": [v.to_dict() for v in result.violations],
            "verification": None if verification is None else {
                "judgments": verification.judgments,
                "violations": [v.to_dict() for v in verification.violations],
            }, "operator_decision_requested": result.operator_decision_requested,
        },
    })


def load_acceptance_record(raw: str | bytes) -> OutputAcceptanceRecord:
    return parse_acceptance_record(strict_json_loads(raw))


def parse_acceptance_record(value: object) -> OutputAcceptanceRecord:
    try:
        document = source_snapshot(value)
    except SourceSnapshotError as exc:
        raise ExperimentRecordError("output_acceptance", exc.violations) from exc
    if not isinstance(document, Mapping):
        raise ExperimentRecordError(
            "output_acceptance", (ContractViolation("NOT_AN_OBJECT", (), "expected object"),),
        )
    check_envelope(document, "output_acceptance", frozenset({"1.0.0"}))
    try:
        return OutputAcceptanceRecord.model_validate(document)
    except ValidationError as exc:
        raise ExperimentRecordError(
            "output_acceptance", tuple(violations_from_pydantic(exc)),
        ) from exc
