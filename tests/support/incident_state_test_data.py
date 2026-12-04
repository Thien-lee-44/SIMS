"""Build test state and changes for a case with conflicting smoke reports."""

# Test builders also accept invalid values for checks that reject them.
from pathlib import Path
from typing import Any

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.state import (
    IncidentState,
    StateDelta,
    create_initial_incident_state,
    parse_state_delta,
)
from incident_platform.state.model import PLAN_SUPPORTED, Hypothesis, RiskSeverity, RoutingMetadata
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE

RUN_ID = "run_conflicting_fire_reports"
INCIDENT_ID = "incident_smoke_in_room"
SMOKE = "ev-sd-201-alarm"
HEAT = "ev-hd-201-high"
CAMERA = "camera_smoke_at_room_door"
GUARD = "guard_reports_smoke"
GUARD_CLEAR = "guard_reports_room_clear"

Doc = dict[str, Any]
# The rules the sample deltas are proposed under (wire data, so a literal).


def ref(evidence_id: str, run_id: str = RUN_ID) -> Doc:
    return {"run_id": run_id, "evidence_id": evidence_id}


def initial_state() -> IncidentState:
    return create_initial_incident_state(
        run_id=RUN_ID,
        incident_id=INCIDENT_ID,
        hypotheses=(
            Hypothesis(
                hypothesis_id="hyp-fire-room-201",
                statement="There is a fire in room 201.",
                assessment="unknown",
                evidence_refs=(),
            ),
        ),
        evidence_refs=(),
        conflicts=(),
        mandatory_missing_information=(),
        sop_applicability=(),
        digital_twin_context_refs=(),
        current_plan=(),
        recommendation_verification=None,
        risk_severity=RiskSeverity(assessment="unknown"),
        routing_metadata=RoutingMetadata(
            rule_set="choose_next_role", retrieval_count=0, replan_count=0
        ),
    )


def delta_doc(
    from_version: int,
    changes: list[Doc],
    *,
    actor: Doc | None = None,
    references: Doc | None = None,
    **overrides: object,
) -> Doc:
    document: Doc = {
        "schema_id": "state_delta",
        "delta_id": f"delta-{from_version + 1:04d}",
        "run_id": RUN_ID,
        "incident_id": INCIDENT_ID,
        "from_state_version": from_version,
        "to_state_version": from_version + 1,
        "actor": actor or {"kind": "agent", "actor_id": "b2-agent", "role": None},
        "cause": "New evidence was integrated.",
        "created_at": f"2026-10-22T10:{from_version % 60:02d}:00.000000Z",
        "change_rule": OPEN_INCIDENT_CHANGE_RULE,
        "references": references
        or {"evidence_refs": [], "sop_refs": [], "digital_twin_refs": []},
        "changes": changes,
    }
    document.update(overrides)
    return document


def delta(from_version: int, changes: list[Doc], **kwargs: Any) -> StateDelta:
    return parse_state_delta(delta_doc(from_version, changes, **kwargs))


def add_evidence(*evidence_ids: str) -> list[Doc]:
    return [{"op": "add_evidence_ref", "evidence_ref": ref(e)} for e in evidence_ids]


def assess(assessment: str, *evidence_ids: str) -> Doc:
    return {
        "op": "assess_hypothesis",
        "hypothesis_id": "hyp-fire-room-201",
        "assessment": assessment,
        "evidence_refs": [ref(e) for e in evidence_ids],
    }


GUARD_CONFLICT: Doc = {
    "conflict_id": "conflict-guard-reports",
    "propositions": [
        "Smoke is coming from room 201.",
        "Room 201 has no smoke and no heat.",
    ],
    "evidence_refs": [ref(GUARD), ref(GUARD_CLEAR)],
    "status": "unresolved",
    "resolution_basis": None,
}
REINSPECTION: Doc = {
    "missing_information_id": "missing-reinspection",
    "question": "Has room 201 been re-inspected after the two guard reports?",
    "required_by": "The guard reports contradict each other.",
    "candidate_source_or_tool_ids": ["guard-team-a"],
}
OPERATOR = {"kind": "operator", "actor_id": "operator-1", "role": None}


def fire_history_docs() -> list[Doc]:
    """Evidence arrives, a conflict and a missing item appear, then an operator
    resolves them and a recommendation is recorded."""
    return [
        delta_doc(0, [*add_evidence(SMOKE, HEAT), assess(PLAN_SUPPORTED, SMOKE, HEAT)],
                  delta_id="record_sensor_alerts"),
        delta_doc(
            1,
            [*add_evidence(CAMERA, GUARD), assess(PLAN_SUPPORTED, SMOKE, HEAT, CAMERA, GUARD)],
            references={"evidence_refs": [ref(CAMERA)], "sop_refs": [], "digital_twin_refs": []},
            delta_id="add_camera_and_guard_reports",
        ),
        delta_doc(
            2,
            [
                *add_evidence(GUARD_CLEAR),
                {"op": "add_conflict", "conflict": GUARD_CONFLICT},
                {"op": "add_missing_information", "missing_information": REINSPECTION},
                assess("unknown", SMOKE, HEAT, CAMERA, GUARD, GUARD_CLEAR),
            ],
            cause="A second guard report contradicts the first.",
            delta_id="record_conflicting_guard_report",
        ),
        delta_doc(
            3,
            [{"op": "increment_routing_counter", "counter": "retrieval"}],
            actor={"kind": "service", "actor_id": "orchestrator", "role": None},
            cause="The guard team was asked to re-inspect.",
            delta_id="ask_guard_to_check_again",
        ),
        delta_doc(
            4,
            [
                {
                    "op": "resolve_conflict",
                    "conflict_id": "conflict-guard-reports",
                    "resolution_basis": {"kind": "operator", "decision_id": "decision-1"},
                },
                {
                    "op": "resolve_missing_information",
                    "missing_information_id": "missing-reinspection",
                    "resolution_basis": {"kind": "operator", "decision_id": "decision-1"},
                },
                assess(PLAN_SUPPORTED, SMOKE, HEAT, CAMERA, GUARD),
            ],
            actor=OPERATOR,
            cause="The operator confirmed smoke after re-inspection.",
            delta_id="confirm_smoke_after_guard_check",
        ),
        delta_doc(
            5,
            [
                {
                    "op": "replace_current_plan",
                    "current_plan": [
                        {
                            "plan_step_id": "step-evacuate",
                            "description": "Evacuate floor 2.",
                            "evidence_refs": [ref(SMOKE), ref(CAMERA)],
                            "sop_refs": [],
                            "digital_twin_refs": [],
                        }
                    ],
                },
                {
                    "op": "set_recommendation",
                    "recommendation_verification": {
                        "recommendation_id": "rec-1",
                        "summary": "Evacuate floor 2 and dispatch the fire team.",
                        "verification_status": PLAN_SUPPORTED,
                        "evidence_refs": [ref(SMOKE), ref(CAMERA), ref(GUARD)],
                    },
                },
            ],
            actor={"kind": "agent", "actor_id": "b2-agent", "role": ROLE_PLANNING},
            cause="A plan and a recommendation were proposed.",
            delta_id="propose_evacuation",
        ),
    ]


def fire_history() -> list[StateDelta]:
    return [parse_state_delta(document) for document in fire_history_docs()]

SAVED_FIRE_DATA = (
    Path(__file__).resolve().parents[2]
    / "apps/api/tests/test_data/state_delta/fire_with_conflicting_reports"
)
SAVED_FIRE_HISTORY = (
    SAVED_FIRE_DATA / "record_sensor_alerts.json",
    SAVED_FIRE_DATA / "add_camera_and_guard_reports.json",
    SAVED_FIRE_DATA / "record_conflicting_guard_report.json",
    SAVED_FIRE_DATA / "ask_guard_to_check_again.json",
    SAVED_FIRE_DATA / "confirm_smoke_after_guard_check.json",
    SAVED_FIRE_DATA / "propose_evacuation.json",
)
