"""Choose limits for the existing fixed five-role building workflow."""

from incident_platform.agents.role_settings import get_role_settings
from incident_platform.agents.source_roles import build_source_roles
from incident_platform.persistence.roles.five_role_records import FiveRoleProfile
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.tools.source_settings import SourceToolProfile

DEFAULT_MAX_OUTPUT_TOKENS = 8192
MODEL_CALL_TIMEOUT_MS = 120000
# The assessor includes durable admission, source checks and result publication,
# as well as the separately bounded provider call. Give storage its own allowance.
VERIFIER_STORAGE_ALLOWANCE_MS = 120000


def build_analysis_profile(
    model_id: str, sources: SourceToolProfile, *,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> FiveRoleProfile:
    roles = [get_role_settings(role).model_dump(mode="json") for role in build_source_roles()]
    model = {"provider": "openai", "model_id": model_id,
             "revision": None, "revision_status": "unavailable"}
    settings = {"settings_id": "building_model_settings", "temperature": None,
                "top_p": None, "max_output_tokens": max_output_tokens, "seed": None}
    limits = {"max_input_chars": 500000, "max_tools": 3, "max_output_chars": 100000,
              "max_tool_requests": 1, "max_timeout_ms": MODEL_CALL_TIMEOUT_MS}
    policy = {"policy_id": "building_evidence_review", "policy_version": "fixed_roles",
              "max_retrievals": 8, "max_replans": 0, "max_agent_calls": 16,
              "max_raw_output_chars": 100000}
    return FiveRoleProfile.model_validate({
        "schema_id": RoleRecordKind.FIXED_PROFILE,
        "profile_id": "building_measurement_review", "model": model,
        "settings": settings, "limits": limits, "timeout_ms": MODEL_CALL_TIMEOUT_MS,
        "roles": roles, "source_profile": sources.model_dump(mode="json"),
        "source_material_policy": {"max_evaluations": 4, "max_contexts": 4},
        "role_execution": {"max_rounds_per_role": 4, "max_tool_rounds": 3,
                           "max_proposals_per_response": 16},
        "run_limits": policy,
        "tool_limits": {"max_input_chars": 1000000, "max_output_bytes": 2000000,
                        "max_timeout_ms": 30000, "max_attempts": 8},
        "tool_policy": {"allowlist_id": "building_source_tools",
                        "allowlist_version": "checked_procedure_and_map",
                        "permission_policy_id": "installed_building_sources",
                        "permission_policy_version": "checked_report_scope"},
        "tool_timeout_ms": 30000,
        "trace_limits": {"max_actions": 128, "max_events": 256, "max_total_bytes": 8000000,
                         "max_event_bytes": 1000000, "max_issues_per_action": 32,
                         "max_source_links_per_action": 512, "max_parent_depth": 16},
        "max_tools_per_call": 1,
        "acceptance": {
            "schema_id": "output_context_policy", "policy": policy,
            "assessor": {
                "kind": "verification_role", "implementation_id": "fixed_role_verifier",
                "implementation_version": "verify_fixed_role_reply",
                "settings": {"role": roles[-1], "model": model, "settings": settings,
                             "timeout_ms": MODEL_CALL_TIMEOUT_MS, "limits": limits},
            },
            "assessor_timeout_ms": MODEL_CALL_TIMEOUT_MS + VERIFIER_STORAGE_ALLOWANCE_MS,
            "handoff_decision_requested": "Review the cited measurements and unresolved questions.",
        },
    })
