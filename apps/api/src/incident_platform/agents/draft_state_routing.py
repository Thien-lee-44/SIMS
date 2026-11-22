"""Proposed deterministic State1 routing signals for B4-01 (#127).

This opt-in derivative is not a validated experiment policy. It never invents
authority, source exhaustion, risk or evidence freshness markers that State1
cannot prove. The accepted trial deriver remains unchanged.
"""

from incident_platform.agents.router import RoutingFacts, Truth
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState


class DraftCanonicalRoutingDeriver:
    """Candidate State-only facts; explicit unknowns stop the original router."""

    derivation_id = "state1-canonical-draft"
    derivation_version = "state1-canonical-draft-r1"

    def derive(self, state: IncidentState) -> RoutingFacts:
        unresolved_conflict = any(
            conflict.status == "unresolved" for conflict in state.conflicts
        )
        missing_context = (
            bool(state.mandatory_missing_information)
            or any(item.applicability == "unknown" for item in state.sop_applicability)
            or any(
                item.resolution_status != "resolved"
                for item in state.digital_twin_context_refs
            )
        )
        verified = state.recommendation_verification
        replan: Truth = (
            "true" if verified is not None and verified.verification_status == "unsupported"
            else "unknown" if verified is not None and verified.verification_status == "uncertain"
            else "false"
        )
        verification_pending: Truth = (
            "true" if state.current_plan and verified is None
            else "unknown" if verified is not None and verified.verification_status == "uncertain"
            else "false"
        )
        completion: Truth = (
            "true" if (
                state.current_plan
                and verified is not None
                and verified.verification_status == "supported"
                and not unresolved_conflict
                and not missing_context
            )
            else "false" if not state.current_plan or unresolved_conflict or missing_context
            else "unknown"
        )
        return RoutingFacts(
            basis=bind_incident_state(state),
            derivation_id=self.derivation_id,
            derivation_version=self.derivation_version,
            provenance="deterministic-current-state",
            source="incident_state",
            handoff_required="unknown",
            sources_exhausted="unknown",
            new_evidence="unknown" if state.evidence_refs else "false",
            unchecked_conflict="true" if unresolved_conflict else "false",
            retrieval_needed="true" if missing_context else "false",
            replan_needed=replan,
            plan_current="unknown" if state.current_plan else "false",
            verification_pending=verification_pending,
            completion_candidate=completion,
        )
