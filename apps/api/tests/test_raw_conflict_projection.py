"""Raw B1 conflict identity never grants State authority; canonical SOP controls it."""
from copy import deepcopy

import pytest

from incident_platform.experiments.raw_conflict_projection import project_raw_conflicts


def fixture():
    selected = [{
        "evaluation": {"evaluation_id": "eval-1", "schema_id": "raw_sop_evaluation"},
        "step_id": "draft",
        "finding": {
            "status": "conflicted", "reason_code": "SOURCE_CONFLICT",
            "requirement_id": "review-requested",
            "source_refs": [
                {"kind": "evidence_field", "evidence": {"run_id": "run-1", "evidence_id": "request-a"}},
                {"kind": "evidence_field", "evidence": {"run_id": "run-1", "evidence_id": "request-b"}},
            ],
        },
    }]
    return {
        "model_conflicts": [{
            "conflict_id": "untrusted-annotation",
            "propositions": ["requested", "not requested"],
            "evidence_ids": ["request-a", "request-b"],
        }],
        "model_raw_findings": [{
            "evaluation_id": "eval-1", "step_id": "draft", "requirement_id": "review-requested",
        }],
        "selected_raw_findings": selected,
        "run_id": "run-1",
    }


def test_raw_conflict_is_source_backed_not_a_state_conflict():
    data = fixture()
    preserved_source = deepcopy(data["selected_raw_findings"])
    preserved_claim = deepcopy(data["model_conflicts"])
    assert project_raw_conflicts(**data) == []
    assert data["selected_raw_findings"] == preserved_source
    assert data["model_conflicts"] == preserved_claim


@pytest.mark.parametrize("change", [
    {"selected_raw_findings": []},
    {"model_raw_findings": []},
    {"run_id": "another-run"},
    {"model_conflicts": [{"conflict_id": "fake", "evidence_ids": ["fake-a", "fake-b"]}]},
])
def test_missing_or_mismatched_raw_source_fails_closed(change):
    data = fixture()
    data.update(change)
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_non_conflicting_source_cannot_authorize_a_conflict():
    data = fixture()
    data["selected_raw_findings"][0]["finding"]["status"] = "unknown"
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_same_source_cannot_be_reused_for_two_annotations():
    data = fixture()
    claim = dict(data["model_conflicts"][0])
    data["model_conflicts"].append(dict(claim, conflict_id="fabricated-alias"))
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_duplicates_and_invalid_evidence_ids_are_rejected():
    data = fixture()
    data["model_conflicts"][0]["evidence_ids"] = ["request-a", "request-a"]
    with pytest.raises(ValueError):
        project_raw_conflicts(**data)


def test_raw_nonconflicting_path_still_works():
    assert project_raw_conflicts(model_conflicts=[], model_raw_findings=[],
                                selected_raw_findings=[], run_id="run-1") == []
