"""Check the plan and sources using facts in the current incident state."""

from incident_platform.agents.router import (
    PLAN_CHECK_FACT_RULES,
    ROUTE_FACT_FALSE,
    ROUTE_FACT_TRUE,
    ROUTE_FACT_UNKNOWN,
    ROUTE_FACTS_FROM_STATE,
    RoutingFacts,
    Truth,
)
from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.digital_twin.result_status import MAP_RESOLVED
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import (
    CONFLICT_OPEN,
    PLAN_SUPPORTED,
    PLAN_UNCERTAIN,
    PLAN_UNSUPPORTED,
    IncidentState,
)


class CheckRoutingFromState:
    """Leave authority and source limits unknown until the state records them."""

    fact_rules = PLAN_CHECK_FACT_RULES

    def facts_from_state(self, state: IncidentState) -> RoutingFacts:
        unresolved_conflict = any(
            conflict.status == CONFLICT_OPEN for conflict in state.conflicts
        )
        missing_context = (
            bool(state.mandatory_missing_information)
            or any(item.applicability == SOP_APPLICABILITY_UNKNOWN for item in state.sop_applicability)
            or any(
                item.resolution_status != MAP_RESOLVED
                for item in state.digital_twin_context_refs
            )
        )
        verified = state.recommendation_verification
        replan: Truth = (
            ROUTE_FACT_TRUE if verified is not None and verified.verification_status == PLAN_UNSUPPORTED
            else ROUTE_FACT_UNKNOWN if verified is not None and verified.verification_status == PLAN_UNCERTAIN
            else ROUTE_FACT_FALSE
        )
        waiting_for_verification: Truth = (
            ROUTE_FACT_TRUE if state.current_plan and verified is None
            else ROUTE_FACT_UNKNOWN if verified is not None and verified.verification_status == PLAN_UNCERTAIN
            else ROUTE_FACT_FALSE
        )
        completion: Truth = (
            ROUTE_FACT_TRUE if (
                state.current_plan
                and verified is not None
                and verified.verification_status == PLAN_SUPPORTED
                and not unresolved_conflict
                and not missing_context
            )
            else ROUTE_FACT_FALSE if not state.current_plan or unresolved_conflict or missing_context
            else ROUTE_FACT_UNKNOWN
        )
        return RoutingFacts(
            basis=bind_incident_state(state),
            fact_rules=self.fact_rules,
            source=ROUTE_FACTS_FROM_STATE,
            handoff_required=ROUTE_FACT_UNKNOWN,
            sources_exhausted=ROUTE_FACT_UNKNOWN,
            new_evidence=ROUTE_FACT_UNKNOWN if state.evidence_refs else ROUTE_FACT_FALSE,
            unchecked_conflict=ROUTE_FACT_TRUE if unresolved_conflict else ROUTE_FACT_FALSE,
            retrieval_needed=ROUTE_FACT_TRUE if missing_context else ROUTE_FACT_FALSE,
            replan_needed=replan,
            plan_current=ROUTE_FACT_UNKNOWN if state.current_plan else ROUTE_FACT_FALSE,
            waiting_for_verification=waiting_for_verification,
            completion_candidate=completion,
        )
