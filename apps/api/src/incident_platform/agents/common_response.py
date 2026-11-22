"""Exact native output3 role response; no output2 conversion or source authority."""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import model_validator

from incident_platform.agents.responses import RoleProposal
from incident_platform.agents.roles import RoleId
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.experiments.semantic_payload import SemanticPayload
from incident_platform.output.common_acceptance import CommonJudgment
from incident_platform.output.full_model import FullRecord
from incident_platform.state.binding import StateBinding

COMMON_ROLE_VERSION = "fixed-output3-roles-r1"


class CommonRoleResponse(FullRecord):
    schema_id: Literal["role_response"]
    schema_version: Literal["2.0.0"]
    role_id: RoleId
    role_version: Literal["fixed-output3-roles-r1"]
    basis: StateBinding
    reason: NonBlankText
    proposals: tuple[RoleProposal, ...]
    payload: SemanticPayload | None
    judgments: tuple[CommonJudgment, ...]

    @model_validator(mode="after")
    def _role(self) -> Self:
        if self.role_id == "verification":
            if self.proposals or self.payload is not None:
                raise ValueError("verification returns only original common judgments")
        elif self.judgments:
            raise ValueError("only verification may return common judgments")
        if self.payload is not None and (self.role_id != "planning" or self.proposals):
            raise ValueError("only planning may return a separate native terminal payload")
        return self

    @property
    def output(self) -> SemanticPayload | None:
        """Internal response-shape check only; this is never an output2 document."""
        return self.payload


def load_common_role_response(raw: str) -> CommonRoleResponse:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise TypeError("expected an exact common role response object")
    check_envelope(document, "role_response", frozenset({"2.0.0"}))
    return CommonRoleResponse.model_validate(document)
