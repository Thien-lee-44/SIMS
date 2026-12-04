"""Read the B4 planner summary separately from its proposed decision."""

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.run_names import (
    SELECTED_B4_PREFIX,
    SPLIT_CLAIMS_SUFFIX,
)
from incident_platform.experiments.runs.check_reported_locations import (
    REPORTED_LOCATION_COVERAGE_SUFFIX,
)
from incident_platform.output.planning_evidence import PLANNING_EVIDENCE_HANDLES_SUFFIX

CITED_SUMMARY = "cited_summary"
B4_SUMMARY_FACTS_SUFFIX = "-" + CITED_SUMMARY

_GUIDANCE = (
    "In assessment.summary, use only the facts that already have citations in "
    "assessment.claims. Keep each fact's source and any uncertainty. "
    "Keep every delivered unresolved SOP item exactly in source_findings. The controlled SOP definition "
    "describes rules, not what this evaluation returned. Do not restate an evaluated requirement's "
    "known, missing, unknown or conflicted status or reason code in an assessment claim or summary "
    "using only a SOP step citation. Keep a true missing-information or negative observation in "
    "assessment only when separately supported by the exact evidence or Digital Twin citation, and never infer "
    "absence, cause, authorization, or physical safety from an unresolved finding or a map link. "
    "Keep requested follow-up checks, decisions and policy or authority dispositions exclusively in "
    "the appropriate final fields. If delivered mandatory SOP findings leave impact unknown and "
    "which functions, services or loads are affected matters, ask which are affected. "
    "Do not infer that any particular function is affected. If the only next step is to provide "
    "a specific missing fact and no policy condition requires human claim check, use request_information "
    "with outcome.status information_required. Ask a specific question in outcome.reason, set "
    "operator_decision_requested to null and leave proposed_actions empty. Keep human_handoff when "
    "a human claim check is required, for example about authority, unresolved safety or conflicting "
    "reports; put the exact question for that claim check in outcome.operator_decision_requested. "
    "Neither outcome establishes authority or permits operational action."
)


def b4_report_facts(configuration: str, suite: str, role: str | None) -> dict[str, str] | None:
    base = (suite.removesuffix(SPLIT_CLAIMS_SUFFIX)
            .removesuffix(PLANNING_EVIDENCE_HANDLES_SUFFIX)
            .removesuffix(REPORTED_LOCATION_COVERAGE_SUFFIX))
    if configuration != B4 or role != ROLE_PLANNING or not base.startswith(SELECTED_B4_PREFIX):
        return None
    if base.endswith(B4_SUMMARY_FACTS_SUFFIX):
        return {"kind": CITED_SUMMARY, "guidance": _GUIDANCE}
    return None
