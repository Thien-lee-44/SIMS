"""Explain a rejected proposal about SOP applicability."""
from incident_platform.contracts.procedure_check_codes import SOP_RESULT_MISMATCH
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.persistence.roles.role_tool_history import (
    ToolEpisodeHistory,
    call_record_complete,
)
from incident_platform.sop.evaluation import SopEvaluationValidationError


def is_sop_delta_mismatch(error: BaseException) -> bool:
    if not isinstance(error, SopEvaluationValidationError) or not error.violations:
        return False
    return all(
        violation.code == SOP_RESULT_MISMATCH
        and len(violation.loc) == 3
        and violation.loc[0] == "delta"
        and violation.loc[1] == "changes"
        and type(violation.loc[2]) is int
        and violation.loc[2] >= 0
        for violation in error.violations
    )


def model_sop_delta_rejection(history: ToolEpisodeHistory, original: BaseException) -> bool:
    """Find the saved model proposal that the runner has yet to use."""
    if not is_sop_delta_mismatch(original):
        return False
    if (history.result is None or history.reservation is None or not history.admissions
            or history.consumption is not None or history.acceptance is not None
            or history.tool_reserved is not None
            or not call_record_complete(history.reservation, history.result)):
        return False
    response = history.result.result
    if response.status != CALL_COMPLETED or response.completion_text is None or response.tool_requests:
        return False
    try:
        parsed = history.response()
    except Exception:
        # Keep the original exception. Leave earlier run records unresolved when the store cannot confirm the result.
        return False
    return bool(parsed.proposals)
