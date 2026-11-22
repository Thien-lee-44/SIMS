"""Install existing native call contracts from an explicit config6 plan, without dispatch."""

import json
from hashlib import sha256

from pydantic import JsonValue

from incident_platform.experiments.benchmark_config import FixedRoleConfigurationV6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.local_common_profile import DECLARATIONS, transport_registry
from incident_platform.experiments.local_role_projections import (
    role_projections,
    verifier_projection,
)
from incident_platform.experiments.semantic_payload import SemanticPayload
from incident_platform.inference.shared_native_adapter import shared_rendering_identity
from incident_platform.inference.shared_native_codec import InstalledProjection


def benchmark_projections(plan: FrozenBenchmarkPlan) -> tuple[InstalledProjection, ...]:
    """Resolve the exact frozen prompts; conflicting dispatch keys fail before runtime access."""
    selected: dict[tuple[str | None, str, str], InstalledProjection] = {}

    def retain(projection: InstalledProjection) -> None:
        key = (projection.role, projection.prompt.prompt_id, projection.prompt.prompt_version)
        previous = selected.get(key)
        if previous is not None and previous != projection:
            raise ValueError("one native role/prompt selection has conflicting frozen instructions")
        selected[key] = projection

    for config in plan.configs:
        specific = config.configuration_specific
        if isinstance(specific, FixedRoleConfigurationV6):
            for projection in role_projections(specific.profile.roles[:-1], id_prefix="common-role-"):
                retain(projection)
        else:
            resources = specific.resources
            prompt_digest = sha256(resources.prompt.model_dump_json().encode()).hexdigest()[:16]
            retain(InstalledProjection(
                schema_id="native_call_projection", schema_version="1.0.0",
                projection_id="common-single-" + prompt_digest,
                mode="single_agent", role=None, prompt=resources.prompt,
                system_message=resources.instructions,
                allowed_tools=tuple(tool.declaration for tool in resources.tools),
                response_schema_json=json.dumps(SemanticPayload.model_json_schema(), sort_keys=True),
            ))
    retain(verifier_projection(projection_id="common-neutral-verifier"))
    return tuple(sorted(selected.values(), key=lambda projection: projection.projection_id))


def benchmark_rendering_identity(plan: FrozenBenchmarkPlan) -> dict[str, JsonValue]:
    return shared_rendering_identity(transport_registry(), DECLARATIONS, benchmark_projections(plan))
