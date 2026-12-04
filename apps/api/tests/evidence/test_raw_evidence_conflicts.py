"""Raw B1 conflict identity never grants State authority; the registered SOP defines it."""
from copy import deepcopy

import pytest

from incident_platform.contracts.procedure_check_codes import SOURCE_CONFLICT
from incident_platform.experiments.sources.conflicts_in_evidence import project_raw_conflicts
from incident_platform.sop.raw_evaluation import SopCheckKind


def make_conflict_inputs():
    run_id = "run_conflicting_requests"
    check_id = "check_conflicting_requests"
    reports = ["review_requested_report", "no_review_requested_report"]
    selected = [{
        "evaluation": {"evaluation_id": check_id, "schema_id": SopCheckKind.EVIDENCE_LOCATION},
        "step_id": "draft",
        "finding": {
            "status": "conflicted", "reason_code": SOURCE_CONFLICT,
            "requirement_id": "review-requested",
            "source_refs": [
                {"kind": "evidence_field", "evidence": {"run_id": run_id, "evidence_id": report}}
                for report in reports
            ],
        },
    }]
    return {
        "model_conflicts": [{
            "conflict_id": "untrusted-annotation",
            "propositions": ["requested", "not requested"],
            "evidence_ids": reports,
        }],
        "model_raw_findings": [{
            "evaluation_id": check_id, "step_id": "draft", "requirement_id": "review-requested",
        }],
        "selected_raw_findings": selected,
        "run_id": run_id,
    }


def test_raw_conflict_is_source_backed_not_a_state_conflict():
    data = make_conflict_inputs()
    kept_source = deepcopy(data["selected_raw_findings"])
    kept_claim = deepcopy(data["model_conflicts"])
    assert project_raw_conflicts(**data) == []
    assert data["selected_raw_findings"] == kept_source
    assert data["model_conflicts"] == kept_claim


@pytest.mark.parametrize("change", [
    {"selected_raw_findings": []},
    {"model_raw_findings": []},
    {"run_id": "another-run"},
    {"model_conflicts": [{"conflict_id": "fake", "evidence_ids": ["fake-a", "fake-b"]}]},
])
def test_missing_or_mismatched_raw_source_fails_closed(change):
    data = make_conflict_inputs()
    data.update(change)
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_non_conflicting_source_cannot_authorize_a_conflict():
    data = make_conflict_inputs()
    data["selected_raw_findings"][0]["finding"]["status"] = "unknown"
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_same_source_cannot_be_reused_for_two_annotations():
    data = make_conflict_inputs()
    claim = dict(data["model_conflicts"][0])
    data["model_conflicts"].append(dict(claim, conflict_id="fabricated-alias"))
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_duplicates_and_invalid_evidence_ids_are_rejected():
    data = make_conflict_inputs()
    report = data["model_conflicts"][0]["evidence_ids"][0]
    data["model_conflicts"][0]["evidence_ids"] = [report, report]
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_raw_nonconflicting_path_still_works():
    assert project_raw_conflicts(model_conflicts=[], model_raw_findings=[],
                                selected_raw_findings=[], run_id="run_without_conflicts") == []
