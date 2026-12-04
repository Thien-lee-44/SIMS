from incident_platform.experiments.runs.handoff_summary import _rank_b4_operator_handoff


def test_b4_fallback_prioritizes_current_conflicts_without_claiming_authority() -> None:
    result = _rank_b4_operator_handoff({
        "req-authority": "unknown", "location": "missing",
        "req-impact_unknown": "conflicted", "req_emergency_notice_still_needed": "conflicted",
        "req-occupancy_unknown": "missing",
    })
    assert result["operator_follow_up"] == [{
        "source": "current_verified_sop_requirements",
        "label": "Equipment or utility impact", "status": "conflicted",
        "question": "Which conflicting reports about equipment or utility impact can another source check?",
    }]
    assert result["operator_decision"] == {
        "authority_granted": False, "authority_status": "unknown",
        "authority_check": "Who is authorized to make the next decision?",
        "decision_focus": "Determine what equipment or service is affected.",
        "additional_open_check_count": 3,
    }
    empty = _rank_b4_operator_handoff({})
    assert empty["operator_follow_up"] == []
    assert empty["operator_decision"] == {
        "authority_granted": False, "authority_status": "not_established_by_this_review",
        "decision_focus": None, "additional_open_check_count": 0,
    }
