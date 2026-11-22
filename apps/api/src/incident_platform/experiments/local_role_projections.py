"""Native request envelopes shared by the two existing config6 role launchers."""

import json
from collections.abc import Sequence

from incident_platform.agents.common_response import CommonRoleResponse
from incident_platform.agents.roles import RoleDefinition
from incident_platform.experiments.role_configuration import FrozenRole
from incident_platform.inference.shared_native_codec import InstalledProjection
from incident_platform.output.neutral_verifier import (
    VERIFIER_PROMPT,
    NeutralVerifierResponse,
    verifier_system_message,
)


def role_projections(
    roles: Sequence[RoleDefinition | FrozenRole], *, id_prefix: str,
) -> tuple[InstalledProjection, ...]:
    """Keep caller order and identity namespace for non-verification roles."""
    schema = json.dumps(CommonRoleResponse.model_json_schema(), sort_keys=True)
    return tuple(
        InstalledProjection(
            schema_id="native_call_projection",
            schema_version="1.0.0",
            projection_id=id_prefix + role.role_id,
            mode="role",
            role=role.role_id,
            prompt=role.prompt,
            system_message=role.instructions + "\nResponse JSON Schema: " + schema,
            allowed_tools=role.allowed_tools,
            response_schema_json=schema,
        )
        for role in roles
    )


def verifier_projection(*, projection_id: str) -> InstalledProjection:
    return InstalledProjection(
        schema_id="native_call_projection",
        schema_version="1.0.0",
        projection_id=projection_id,
        mode="neutral_verifier",
        role="verification",
        prompt=VERIFIER_PROMPT,
        system_message=verifier_system_message(),
        allowed_tools=(),
        response_schema_json=json.dumps(NeutralVerifierResponse.model_json_schema(), sort_keys=True),
    )
