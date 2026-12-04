"""Show checked routing steps without copying evidence or model replies."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, TypedDict

from incident_platform.agents.router import (
    PLAN_CHECK_FACT_RULES,
    ROUTE_FACT_UNKNOWN,
    STATE_FACT_RULES,
    AdaptivePolicy,
    Reason,
    RouterAction,
    Truth,
)
from incident_platform.contracts.reply_check_codes import (
    MODEL_PLANNING_CONTENT_MISSING,
    MODEL_PLANNING_OUTPUT_INVALID,
    MODEL_ROLE_RESPONSE_INVALID,
)
from incident_platform.experiments.runs.case_failure_codes import (
    ASSESSED_DECISION_NOT_COMMITTED,
    MANDATORY_SOURCE_OBSERVATIONS_MISSING,
    MODEL_CALL_LIMIT_REACHED,
    ORIGINAL_ACCEPTANCE_UNAVAILABLE,
    ORIGINAL_INFERENCE_CANCELLED,
    ORIGINAL_INFERENCE_ERROR,
    ORIGINAL_INFERENCE_REJECTED,
    ORIGINAL_INFERENCE_TIMEOUT,
    ORIGINAL_PLANNING_CALL_UNAVAILABLE,
    POLICY_DECISION_NOT_COMMITTED,
    SCENARIO_INGESTION_FAILED,
    SOURCE_TOOL_FAILED,
    TOOL_CALL_LIMIT_REACHED,
)
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    ROLE_ROUND_LIMIT_REACHED,
    ROLE_TOOL_ROUND_LIMIT_REACHED,
    STORAGE_CLEANUP_FAILED,
)
from incident_platform.persistence.roles.source_role_records import ObservedRouting
from incident_platform.tracing.run_logs import LOG_PROBLEM_ROUTE_OBSERVER_FAILED, report_log_problem

_SHOWN_FACT_RULES = frozenset({STATE_FACT_RULES, PLAN_CHECK_FACT_RULES})


class RouteProgress(TypedDict):
    stage: Literal["routing"]
    accepted_evidence_count: int
    state_version: int
    policy_id: str
    fact_rules: str | None
    predicates: dict[str, Truth]
    unknown_predicates: list[str]
    action: RouterAction
    reason_codes: list[Reason]
    adapter_model_calls_at_route: int
    step: int


RouteListener = Callable[[RouteProgress], None]
_observer: ContextVar[RouteListener | None] = ContextVar("b4_route_updates", default=None)


def build_route_progress(
    route: ObservedRouting, policy: AdaptivePolicy, evidence_count: int,
) -> RouteProgress:
    facts = route.facts
    predicates = {
        "handoff_required": facts.handoff_required,
        "sources_exhausted": facts.sources_exhausted,
        "new_evidence": facts.new_evidence,
        "unchecked_conflict": facts.unchecked_conflict,
        "retrieval_needed": facts.retrieval_needed,
        "replan_needed": facts.replan_needed,
        "plan_current": facts.plan_current,
        "waiting_for_verification": facts.waiting_for_verification,
        "completion_candidate": facts.completion_candidate,
    }
    return {
        "stage": "routing",
        "accepted_evidence_count": evidence_count,
        "state_version": facts.basis.state_version,
        "policy_id": policy.policy_id,
        "fact_rules": facts.fact_rules if facts.fact_rules in _SHOWN_FACT_RULES else None,
        "predicates": predicates,
        "unknown_predicates": [name for name, value in predicates.items() if value == ROUTE_FACT_UNKNOWN],
        "action": route.action,
        "reason_codes": [route.reason],
        "adapter_model_calls_at_route": route.agent_calls,
        "step": route.steps,
    }


@contextmanager
def record_route_progress(listener: RouteListener) -> Iterator[None]:
    token = _observer.set(listener)
    try:
        yield
    finally:
        _observer.reset(token)


def write_route_progress(
    route: ObservedRouting, policy: AdaptivePolicy, evidence_count: int,
) -> None:
    listener = _observer.get()
    if listener is not None:
        try:
            listener(build_route_progress(route, policy, evidence_count))
        except Exception:  # noqa: BLE001
            # A failed progress callback leaves the saved routing decision in place.
            report_log_problem(LOG_PROBLEM_ROUTE_OBSERVER_FAILED)


def failure_location(
    details: Mapping[str, object] | None, *, adapter_invoked: bool,
) -> dict[str, str | None] | None:
    """Report the phase and component where the run failed."""
    if details is None:
        return None
    code = details.get("code")
    phase = details.get("stage")
    observed_phase = str(phase) if phase in (
        "reserved", "ingestion", "reasoning", "verification", "finishing", "publication", "unresolved",
    ) else None
    if code in (SOURCE_TOOL_FAILED, MANDATORY_SOURCE_OBSERVATIONS_MISSING):
        component = "source_assembly"
    elif code in (
        MODEL_PLANNING_OUTPUT_INVALID, MODEL_ROLE_RESPONSE_INVALID,
        MODEL_PLANNING_CONTENT_MISSING,
    ):
        component = "parser"
    elif code in (
        ORIGINAL_INFERENCE_REJECTED, ORIGINAL_INFERENCE_ERROR,
        ORIGINAL_INFERENCE_TIMEOUT, ORIGINAL_INFERENCE_CANCELLED,
    ):
        component = "provider_or_adapter" if adapter_invoked else "inference_admission"
    elif code in (COMMIT_OUTCOME_UNKNOWN, STORAGE_CLEANUP_FAILED):
        component = "persistence"
    elif code in (POLICY_DECISION_NOT_COMMITTED, ASSESSED_DECISION_NOT_COMMITTED):
        component = "finish_engine"
    elif observed_phase == "verification":
        component = "verification"
    elif code == SCENARIO_INGESTION_FAILED:
        component = "scenario_ingestion"
    elif code in (
        MODEL_CALL_LIMIT_REACHED, ROLE_TOOL_ROUND_LIMIT_REACHED, TOOL_CALL_LIMIT_REACHED,
        ROLE_ROUND_LIMIT_REACHED, ORIGINAL_PLANNING_CALL_UNAVAILABLE, ORIGINAL_ACCEPTANCE_UNAVAILABLE,
    ):
        component = "campaign_runner"
    else:
        component = "unclassified"
    return {"phase": observed_phase, "component": component}
