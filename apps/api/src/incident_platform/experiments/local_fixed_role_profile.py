"""Frozen code-only config6 B3 activation proposal; constructing it dispatches nothing."""

from pathlib import Path

from pydantic import JsonValue

from incident_platform.agents.workflow import FixedWorkflowPolicy, RoleExecutionPolicy
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.local_common_profile import (
    DECLARATIONS,
    frozen_plan,
    transport_registry,
)
from incident_platform.experiments.local_role_projections import (
    role_projections,
    verifier_projection,
)
from incident_platform.experiments.output_execution_records import (
    ExperimentConfigV5,
    StateSingleAgent,
)
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.role_configuration import freeze_role
from incident_platform.inference.shared_native_adapter import (
    shared_rendering_identity,
    shared_settings_version,
)
from incident_platform.inference.shared_native_codec import InstalledProjection
from incident_platform.output.common_context import common_policy_version
from incident_platform.output.neutral_verifier import (
    NeutralVerifierProfile,
    verifier_identity,
)
from incident_platform.persistence.neutral_role_records import (
    NeutralRoleProfile,
    neutral_roles,
)
from incident_platform.tools.source_material import SourceMaterialPolicy

PROFILE_ID = "local-config6-fixed-role-smoke-r1"
MAX_CALLS = 12
MAX_ROUNDS_PER_ROLE = 3
MAX_TOOL_ROUNDS = 2
MAX_PROPOSALS_PER_RESPONSE = 8
# Proposed supervisory deadline: 120s inference plus bounded State/source
# validation, retention and owner verification work; ADR0049 approval remains open.
ASSESSOR_TIMEOUT_MS = 180_000


def fixed_role_projections() -> tuple[InstalledProjection, ...]:
    """Exact ADR0042 B3 call envelopes; no runtime/model or database access."""
    roles = role_projections(neutral_roles()[:-1], id_prefix=PROFILE_ID + "-")
    verifier = verifier_projection(projection_id=PROFILE_ID + "-verification")
    return (*roles, verifier)


def fixed_role_rendering_identity() -> dict[str, JsonValue]:
    """Freeze complete shared-native catalog, projections and implementation bytes."""
    return shared_rendering_identity(
        transport_registry(), DECLARATIONS, fixed_role_projections()
    )


def fixed_role_settings_version() -> str:
    return shared_settings_version(fixed_role_rendering_identity())


def _base_config(root: Path, batch_id: str) -> ExperimentConfigV5:
    common, _ = frozen_plan(root, batch_id)
    selected = tuple(
        config
        for config in common.configs
        if config.configuration == "B2"
        and config.scenario.scenario_id == "fire-smoke-room-01"
        and config.scenario.evidence_variant == "clean"
    )
    if len(selected) != 1:
        raise ValueError("the fixed-role proposal requires one exact clean fire DEV basis")
    selected_config = selected[0]
    if not isinstance(selected_config.configuration_specific, StateSingleAgent):
        raise TypeError("the fixed-role proposal requires one exact State input")
    return selected_config


def frozen_fixed_role_plan(root: Path, batch_id: str) -> FrozenBenchmarkPlan:
    """Build the proposed immutable B3 plan without I/O beyond controlled source reads."""
    base = _base_config(root, batch_id)
    common = base.common_factors
    effective_settings = common.inference.settings.model_copy(
        update={
            "seed": base.randomness.requested_seed,
            "settings_version": fixed_role_settings_version(),
        }
    )
    verifier = NeutralVerifierProfile(
        schema_id="neutral_verifier_profile",
        schema_version="1.0.0",
        implementation="neutral-common-verifier-r1",
        transport_version="shared-native-projections-r1",
        model=common.model,
        settings=effective_settings,
        limits=common.inference.limits,
        timeout_ms=common.inference.timeout_ms,
    )
    acceptance = common.acceptance.model_copy(
        update={
            "policy": common.acceptance.policy.model_copy(
                update={"max_agent_calls": MAX_CALLS}
            ),
            "assessor": verifier_identity(verifier),
            "assessor_timeout_ms": ASSESSOR_TIMEOUT_MS,
        }
    )
    common_document = common.model_dump(mode="json")
    resource_document = common.resources.model_dump(mode="json")
    for field in ("source_transition_policy", "response_contract", "response_adapter"):
        resource_document.pop(field)
    resource_document["max_calls"] = MAX_CALLS
    inference_document = common.inference.model_dump(mode="json")
    inference_document["settings"] = effective_settings.model_dump(mode="json")
    common_document.update(
        inference=inference_document,
        resources=resource_document,
        acceptance=acceptance.model_dump(mode="json"),
        verifier=verifier.model_dump(mode="json"),
        validator=FactorReference.resolved(
            "common-output-acceptance", common_policy_version(acceptance)
        ).model_dump(mode="json"),
    )
    execution = RoleExecutionPolicy(
        max_rounds_per_role=MAX_ROUNDS_PER_ROLE,
        max_tool_rounds=MAX_TOOL_ROUNDS,
        max_proposals_per_response=MAX_PROPOSALS_PER_RESPONSE,
    )
    if common.resources.max_tools_per_call != 1:
        raise ValueError("B3 requires one native source tool per call")
    profile = NeutralRoleProfile(
        schema_id="owned_role_episode_profile",
        schema_version="4.0.0",
        profile_id=PROFILE_ID,
        capability="fixed-neutral-five-role-output3-terminal-r1",
        counting_policy="role-episode-accounting-r1",
        source_transition_policy="owned-source-change-refresh-r1",
        proposal_counter_policy="service-owned-admission-only",
        response_contract="common-output3-roles-neutral-verifier-r1",
        model=common.model,
        settings=verifier.settings,
        limits=common.inference.limits,
        timeout_ms=common.inference.timeout_ms,
        roles=tuple(freeze_role(role) for role in neutral_roles()),
        source_profile=common.resources.source_profile,
        source_material_policy=SourceMaterialPolicy(
            factory_id="state-source-material",
            factory_version="source-material-r1",
            max_evaluations=1,
            max_contexts=1,
        ),
        role_execution=execution,
        bounds=acceptance.policy,
        tool_limits=common.resources.tool_limits,
        tool_policy=common.resources.tool_policy,
        tool_timeout_ms=common.resources.tool_timeout_ms,
        trace_limits=common.resources.trace_limits,
        max_tools_per_call=1,
        acceptance=acceptance,
        verifier=verifier,
    )
    specific = base.configuration_specific
    if not isinstance(specific, StateSingleAgent):
        raise TypeError("the fixed-role proposal requires canonical initial State")
    initial = specific.initial_state_declarations
    orchestration = FixedWorkflowPolicy(
        policy_id="b3-fixed-five-role",
        policy_version="fixed-workflow-r1",
        failure_policy="stop_on_failure",
        **execution.model_dump(mode="python"),
    )
    document = base.model_dump(mode="json")
    document.update(
        schema_version="6.0.0",
        config_id=base.config_id + "-fixed-role",
        configuration="B3",
        common_factors=common_document,
        configuration_specific={
            "kind": "fixed_roles",
            "profile": profile.model_dump(mode="json"),
            "initial_state_declarations": initial.model_dump(mode="json"),
            "orchestration": orchestration.model_dump(mode="json"),
        },
        config_hash={
            "status": "unavailable",
            "value": None,
            "reason": "configuration construction",
        },
        shared_factors_fingerprint={
            "status": "unavailable",
            "value": None,
            "reason": "configuration construction",
        },
    )
    candidate = ExperimentConfigV6.model_validate(document)
    candidate = ExperimentConfigV6.model_validate(
        candidate.model_copy(
            update={
                "config_hash": config_hash_v6(candidate),
                "shared_factors_fingerprint": shared_hash_v6(candidate),
            }
        )
    )
    return FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(candidate,))
