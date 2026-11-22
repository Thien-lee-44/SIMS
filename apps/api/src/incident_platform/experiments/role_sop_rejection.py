"""Only classify a rejected model-owned SOP applicability proposal, never source failures."""
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory, call_capture_complete
from incident_platform.sop.evaluation import SopEvaluationValidationError


def is_sop_delta_mismatch(error: BaseException) -> bool:
    if not isinstance(error, SopEvaluationValidationError) or not error.violations:
        return False
    return all(
        violation.code == "SOP_RESULT_MISMATCH"
        and len(violation.loc) == 3
        and violation.loc[0] == "delta"
        and violation.loc[1] == "changes"
        and type(violation.loc[2]) is int
        and violation.loc[2] >= 0
        for violation in error.violations
    )


def model_sop_delta_rejection(history: ToolEpisodeHistory, original: BaseException) -> bool:
    """Recognize only a captured, unconsumed original model State proposal."""
    if not is_sop_delta_mismatch(original):
        return False
    if (history.result is None or history.reservation is None or not history.admissions
            or history.consumption is not None or history.acceptance is not None
            or history.tool_reserved is not None
            or not call_capture_complete(history.reservation, history.result)):
        return False
    response = history.result.result
    if response.status != "completed" or response.completion_text is None or response.tool_requests:
        return False
    try:
        parsed = history.response()
    except Exception:
        # Keep the original exception. Never reclassify an uncertain owner prefix.
        return False
    return bool(parsed.proposals)
