"""Check how the run report explains unavailable measurements."""

from incident_platform.evaluation.campaign_coverage import run_metric_coverage


def test_all_eight_dimensions_keep_explicit_unavailable_metrics():
    coverage = run_metric_coverage()
    assert {item.dimension for item in coverage} == {
        "task_outcome", "policy_and_authority", "grounding_and_state", "tool_use",
        "multi_agent_contribution", "reliability", "efficiency", "coverage_and_reproducibility",
    }
    assert len(coverage) == 8
    for dimension in coverage:
        assert dimension.original_observations and dimension.unavailable
        assert all(item.value is None and item.reason for item in dimension.unavailable)
    metrics = {item.metric: item for dimension in coverage for item in dimension.unavailable}
    assert metrics["task_correctness"].value is None
    assert "all eight base cases" in metrics["paired_case_interval"].reason
    assert "repeated runs with matching settings" in metrics["repeated_run_reliability"].reason
