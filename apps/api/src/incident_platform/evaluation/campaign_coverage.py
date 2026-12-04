"""Describe which measurements saved runs can support."""

from dataclasses import dataclass


@dataclass(frozen=True)
class UnavailableMetric:
    metric: str
    reason: str
    value: None = None


@dataclass(frozen=True)
class MetricCoverage:
    """Measurements available from each kind of saved run data."""

    dimension: str
    original_observations: tuple[str, ...]
    unavailable: tuple[UnavailableMetric, ...]


def run_metric_coverage() -> tuple[MetricCoverage, ...]:
    """Group the available and missing measures by topic."""
    return (
        MetricCoverage("task_outcome", ("run status and outcome", "output checks and final decisions"), (
            UnavailableMetric("task_correctness", "Task correctness needs expected answers for this output format."),
            UnavailableMetric("action_validity_and_coverage", "Action scoring needs independently reviewed expected actions."),
        )),
        MetricCoverage("policy_and_authority", ("original acceptance findings", "saved final decisions"), (
            UnavailableMetric("sop_conformance", "This score needs a reviewed list of the required rules for each case."),
            UnavailableMetric("handoff_correctness", "Handoff scoring needs reviewed correct handoffs and separate treatment of policy stops."),
        )),
        MetricCoverage("grounding_and_state", ("saved evidence and source references", "original State history where applicable"), (
            UnavailableMetric("semantic_grounding", "Evidence support needs an independent review."),
            UnavailableMetric("full_traceability", "This score needs reviewed links to evidence, the SOP and the Digital Twin."),
            UnavailableMetric("conflict_and_missing_information_recall", "Recall needs reviewed expected conflicts and missing items."),
            UnavailableMetric("unsupported_resolution_rate", "This rate needs a reviewed list of resolved items."),
        )),
        MetricCoverage("tool_use", ("tool requests and results", "action trace identities"), (
            UnavailableMetric("tool_relevance_and_no_call_correctness", "Tool scoring needs a reviewed choice for each step, including steps that need no tool."),
        )),
        MetricCoverage("multi_agent_contribution", ("existing B3 stage inspection", "B4 role calls, verifier checks and route choices"), (
            UnavailableMetric("paired_quality_effect", "This measure needs a quality score and matching settings for the compared runs."),
            UnavailableMetric("coordination_score", "A rule for scoring coordination is needed."),
        )),
        MetricCoverage("reliability", ("all original failures/retries/reservations", "original outcome distribution inputs"), (
            UnavailableMetric("repeated_run_reliability", "This measure needs repeated runs with matching settings."),
            UnavailableMetric("pass_k", "This measure needs an approved pass rule and a count of eligible repeats."),
        )),
        MetricCoverage("efficiency", ("saved usage and reasons for missing values", "original duration where recorded"), (
            UnavailableMetric("estimated_cost", "A cost is available when the provider reports the billed amount and currency."),
            UnavailableMetric("unrecorded_stage_timing", "The run records do not time source, permission and save steps separately."),
        )),
        MetricCoverage("coverage_and_reproducibility", ("independently verified plan, settings, and source", "original manifest digest and artifact references", "missing planned cells/attempts"), (
            UnavailableMetric("scientific_comparability", "Comparability also requires matching model settings and run conditions."),
            UnavailableMetric("paired_case_interval", "Confidence intervals need all eight base cases in six evidence conditions."),
        )),
    )
