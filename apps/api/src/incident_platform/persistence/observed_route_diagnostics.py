"""Process-local, redacted diagnostic of original committed routing decisions."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, TypedDict

from incident_platform.agents.router import AdaptivePolicy, Reason, RouterAction, Truth
from incident_platform.persistence.observed_role_records import ObservedRouting

_KNOWN_DERIVERS = frozenset({
    ("state1-inspection", "state1-inspection-r1"),
    ("synthetic-advisory-only", "synthetic-advisory-only-r1"),
    ("state1-canonical-draft", "state1-canonical-draft-r1"),
})


class RouteDiagnostic(TypedDict):
    stage: Literal["routing"]
    accepted_evidence_count: int
    state_version: int
    policy_id: str
    policy_version: str
    deriver_id: str | None
    deriver_version: str | None
    predicates: dict[str, Truth]
    unknown_predicates: list[str]
    action: RouterAction
    reason_codes: list[Reason]
    adapter_model_calls_at_route: int
    step: int


RouteSink = Callable[[RouteDiagnostic], None]
_observer: ContextVar[RouteSink | None] = ContextVar("observed_b4_route_diagnostic", default=None)


def project_route(
    route: ObservedRouting, policy: AdaptivePolicy, evidence_count: int,
) -> RouteDiagnostic:
    facts = route.facts
    predicates = {
        "handoff_required": facts.handoff_required,
        "sources_exhausted": facts.sources_exhausted,
        "new_evidence": facts.new_evidence,
        "unchecked_conflict": facts.unchecked_conflict,
        "retrieval_needed": facts.retrieval_needed,
        "replan_needed": facts.replan_needed,
        "plan_current": facts.plan_current,
        "verification_pending": facts.verification_pending,
        "completion_candidate": facts.completion_candidate,
    }
    identity = (facts.derivation_id, facts.derivation_version)
    return {
        "stage": "routing",
        "accepted_evidence_count": evidence_count,
        "state_version": facts.basis.state_version,
        "policy_id": policy.policy_id,
        "policy_version": policy.policy_version,
        "deriver_id": identity[0] if identity in _KNOWN_DERIVERS else None,
        "deriver_version": identity[1] if identity in _KNOWN_DERIVERS else None,
        "predicates": predicates,
        "unknown_predicates": [name for name, value in predicates.items() if value == "unknown"],
        "action": route.action,
        "reason_codes": [route.reason],
        "adapter_model_calls_at_route": route.agent_calls,
        "step": route.steps,
    }


@contextmanager
def capture_route_diagnostics(sink: RouteSink) -> Iterator[None]:
    token = _observer.set(sink)
    try:
        yield
    finally:
        _observer.reset(token)


def publish_route_diagnostic(
    route: ObservedRouting, policy: AdaptivePolicy, evidence_count: int,
) -> None:
    sink = _observer.get()
    if sink is not None:
        sink(project_route(route, policy, evidence_count))


def failure_location(
    details: Mapping[str, object] | None, *, adapter_invoked: bool,
) -> dict[str, str | None] | None:
    """Classify the observed failure boundary, never infer a root cause."""
    if details is None:
        return None
    code = details.get("code")
    phase = details.get("stage")
    observed_phase = str(phase) if phase in (
        "reserved", "ingestion", "reasoning", "verification", "terminal", "publication", "unresolved",
    ) else None
    if code in ("SOURCE_TOOL_FAILED", "MANDATORY_SOURCE_OBSERVATIONS_MISSING"):
        boundary = "source_assembly"
    elif code in (
        "MODEL_PLANNING_OUTPUT_INVALID", "MODEL_ROLE_RESPONSE_INVALID",
        "MODEL_PLANNING_CONTENT_MISSING",
    ):
        boundary = "parser"
    elif code in (
        "ORIGINAL_INFERENCE_REJECTED", "ORIGINAL_INFERENCE_ERROR",
        "ORIGINAL_INFERENCE_TIMEOUT", "ORIGINAL_INFERENCE_CANCELLED",
    ):
        boundary = "provider_or_adapter" if adapter_invoked else "inference_admission"
    elif code in ("COMMIT_OUTCOME_UNKNOWN", "STORAGE_CLEANUP_FAILED"):
        boundary = "persistence"
    elif code in ("POLICY_TERMINAL_NOT_COMMITTED", "ASSESSED_TERMINAL_NOT_COMMITTED"):
        boundary = "terminal_engine"
    elif observed_phase == "verification":
        boundary = "verification"
    elif code == "SCENARIO_INGESTION_FAILED":
        boundary = "scenario_ingestion"
    elif code in (
        "COMMON_CALL_BOUND", "ROLE_TOOL_ROUND_BOUND", "COMMON_TOOL_ATTEMPT_BOUND",
        "ROLE_ROUND_BOUND", "ORIGINAL_PLANNING_CALL_UNAVAILABLE", "ORIGINAL_ACCEPTANCE_UNAVAILABLE",
    ):
        boundary = "campaign_runner"
    else:
        boundary = "unclassified"
    return {"phase": observed_phase, "boundary": boundary}
