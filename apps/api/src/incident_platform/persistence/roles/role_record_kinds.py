"""Name the saved records for each role workflow."""

from enum import StrEnum


class RoleRecordKind(StrEnum):
    BASIC_PROFILE = "role_profile"
    BASIC_RUN = "role_run"
    BASIC_STEP = "role_step"

    CALL_SETTINGS = "role_call_settings"
    CALL_RUN = "role_call_run"
    CALL_EVENT = "role_call_event"

    TOOL_PROFILE = "role_profile_with_tools"
    TOOL_RUN = "role_run_with_tools"
    TOOL_STEP = "role_step_with_tools"

    FIXED_PROFILE = "fixed_role_profile"
    FIXED_RUN = "fixed_role_run"
    FIXED_STEP = "fixed_role_step"

    SEPARATE_VERIFIER_PROFILE = "role_profile_with_separate_verifier"
    SEPARATE_VERIFIER_RUN = "role_run_with_separate_verifier"
    SEPARATE_VERIFIER_STEP = "role_step_with_separate_verifier"

    CHILD_PROFILE = "child_role_profile"
    CHILD_RUN = "child_role_run"
    CHILD_STEP = "child_role_step"

    COMPARISON_PROFILE = "comparison_role_profile"
    COMPARISON_RUN = "comparison_role_run"
    COMPARISON_STEP = "comparison_role_step"

    FIXED_FINISH_REQUEST = "fixed_role_finish_request"
    SEPARATE_VERIFIER_FINISH_REQUEST = "separate_verifier_finish_request"
    ADAPTIVE_PROFILE = "adaptive_role_profile"
    ADAPTIVE_RUN = "adaptive_role_run"
    ADAPTIVE_STEP = "adaptive_role_step"
    WORKFLOW_SETTINGS = "adaptive_workflow_settings"
    WORKFLOW_RUN = "adaptive_workflow_run"
