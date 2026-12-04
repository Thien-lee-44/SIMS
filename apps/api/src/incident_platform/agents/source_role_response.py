"""Check role replies that refer to sources by ID."""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import model_validator

from incident_platform.agents.responses import RoleProposal
from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION, RoleId
from incident_platform.agents.roles import RoleProfile, RoleReplyKind
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.full_model import FullRecord
from incident_platform.output.reference_acceptance import CommonClaimCheck
from incident_platform.output.semantic_payload import SemanticPayload
from incident_platform.state.binding import StateBinding


class CommonRoleResponse(FullRecord):
    schema_id: Literal[RoleReplyKind.WITH_SOURCE_IDS]
    role_id: RoleId
    role_profile: Literal[RoleProfile.FIXED_WITH_SOURCE_TOOLS]
    basis: StateBinding
    reason: NonBlankText
    proposals: tuple[RoleProposal, ...]
    payload: SemanticPayload | None
    claim_checks: tuple[CommonClaimCheck, ...]

    @model_validator(mode="after")
    def _role(self) -> Self:
        if self.role_id == ROLE_VERIFICATION:
            if self.proposals or self.payload is not None:
                raise ValueError("verification returns only original common claim checks")
        elif self.claim_checks:
            raise ValueError("only verification may return common claim checks")
        if self.payload is not None and (self.role_id != ROLE_PLANNING or self.proposals):
            raise ValueError("Only planning can return the final result.")
        return self


def load_source_role_response(raw: str) -> CommonRoleResponse:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise TypeError("expected an exact common role response object")
    return CommonRoleResponse.model_validate(document)
