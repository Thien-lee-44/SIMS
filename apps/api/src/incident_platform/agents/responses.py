"""Exact untrusted role response reader; embedded deltas retain their existing contract."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import Field, ValidationError, model_validator

from incident_platform.agents.roles import ROLE_SET_VERSION, RoleId
from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.full_model import FullRecord, FullStructuredOutput
from incident_platform.output.verifier import ClaimJudgment
from incident_platform.state.binding import StateBinding
from incident_platform.state.delta import StateDelta


class DomainGate(FullRecord):
    kind: Literal["domain"]


class SopGate(FullRecord):
    kind: Literal["sop_applicability", "sop_missing_information"]
    evaluation: EvaluationRef


class DtGate(FullRecord):
    kind: Literal["dt_context"]
    context: DtContextArtifactRef


class RoleProposal(FullRecord):
    delta: StateDelta
    gate: Annotated[DomainGate | SopGate | DtGate, Field(discriminator="kind")]


class RoleResponse(FullRecord):
    schema_id: Literal["role_response"]
    schema_version: Literal["1.0.0"]
    role_id: RoleId
    role_version: Literal["fixed-roles-r1"]
    basis: StateBinding
    reason: NonBlankText
    proposals: tuple[RoleProposal, ...]
    output: FullStructuredOutput | None
    judgments: tuple[ClaimJudgment, ...]

    @model_validator(mode="after")
    def _role_payload(self) -> Self:
        valid = (
            (self.role_id == "verification" and not self.proposals and self.output is None)
            or (self.role_id != "verification" and not self.judgments)
        )
        if self.output is not None:
            valid = valid and self.role_id == "planning" and not self.proposals
        if not valid or self.role_version != ROLE_SET_VERSION:
            raise_violations([ContractViolation(
                "ROLE_RESPONSE_MISMATCH", (), "response payload differs from its role contract"
            )])
        return self


class RoleResponseError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__("role response rejected")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"violations": [violation.to_dict() for violation in self.violations]}


def load_role_response(raw: str) -> RoleResponse:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise RoleResponseError((ContractViolation("NOT_AN_OBJECT", (), "expected role object"),))
    check_envelope(document, "role_response", frozenset({"1.0.0"}))
    try:
        return RoleResponse.model_validate(document)
    except ValidationError as exc:
        raise RoleResponseError(tuple(violations_from_pydantic(exc))) from exc
