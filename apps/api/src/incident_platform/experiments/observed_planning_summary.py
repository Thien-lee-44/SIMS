"""Opt-in B4 planner summary/disposition separation; not a verifier exception."""

from incident_platform.experiments.dev30_reported_location_coverage import REPORTED_LOCATION_COVERAGE_SUFFIX
from incident_platform.experiments.observed_planning_evidence import PLANNING_EVIDENCE_HANDLES_SUFFIX

B4_SUMMARY_FACTS_VERSION = "b4-summary-facts-only-r2"
B4_SUMMARY_FACTS_SUFFIX = "-sumfact2"

_V1_VERSION = "b4-summary-facts-only-r1"
_V1_SUFFIX = "-sumfact1"
_V1_GUIDANCE = (
    "Use assessment.summary as an evidence synopsis, not a decision rationale. Restate only the same "
    "source-grounded propositions already stated with citations in assessment.claims; keep the original "
    "certainty, attribution and scope. Include an unknown only as a factual report that the delivered "
    "evidence or SOP actually marks it unknown, and only if a cited claim already says so. "
    "Keep recommendations, whether review is warranted or required, requested follow-up checks, "
    "operator decisions, and policy or authority dispositions exclusively in the appropriate terminal fields. "
    "For example, put 'the safe state is not established' in the summary only if supported by a cited claim; "
    "'an authorized operator should review' belongs in the terminal, not the summary. "
    "If delivered mandatory SOP findings leave impact unknown and which functions, services or loads are "
    "affected matters to the decision, ask which functions, services or loads are affected. For a handoff, "
    "put that question in terminal.operator_decision_requested; otherwise describe the needed information in "
    "terminal.reason, respecting the terminal schema. Do not infer that any particular function is affected."
)


_GUIDANCE = (
    "Use assessment.summary as an evidence synopsis, not a decision rationale. Restate only propositions "
    "already stated with citations in assessment.claims, preserving attribution and uncertainty. "
    "Keep every delivered unresolved SOP item exactly in source_findings. The controlled SOP definition "
    "describes rules, not what this evaluation returned. Do not restate an evaluated requirement's "
    "known, missing, unknown or conflicted status or reason code in an assessment claim or summary "
    "using only a SOP step citation. Preserve a true missing-information or negative observation in "
    "assessment only when separately supported by the exact evidence or DT citation, and never infer "
    "absence, cause, authorization, or physical safety from an unresolved finding or a topology mapping. "
    "Keep requested follow-up checks, decisions and policy or authority dispositions exclusively in "
    "the appropriate terminal fields. If delivered mandatory SOP findings leave impact unknown and "
    "which functions, services or loads are affected matters, ask which are affected. "
    "Do not infer that any particular function is affected. If the only next step is to provide "
    "a specific missing fact and no policy condition requires human judgment, use request_information "
    "with terminal.status information_required. Ask the bounded question in terminal.reason, set "
    "operator_decision_requested to null and leave proposed_actions empty. Keep human_handoff when "
    "a human judgment is required, for example about authority, unresolved safety or conflicting "
    "reports; put the exact question for that judgment in terminal.operator_decision_requested. "
    "Neither outcome establishes authority or permits operational action."
)


def b4_summary_facts_projection(configuration: str, suite: str, role: str | None) -> dict[str, str] | None:
    base = (suite.removesuffix("-b4-atomic-claims-r1")
            .removesuffix(PLANNING_EVIDENCE_HANDLES_SUFFIX)
            .removesuffix(REPORTED_LOCATION_COVERAGE_SUFFIX))
    if configuration != "B4" or role != "planning" or not base.startswith("dev30-b4-diagnostic-plan-r1-"):
        return None
    if base.endswith(B4_SUMMARY_FACTS_SUFFIX):
        return {"version": B4_SUMMARY_FACTS_VERSION, "guidance": _GUIDANCE}
    if base.endswith(_V1_SUFFIX):
        return {"version": _V1_VERSION, "guidance": _V1_GUIDANCE}
    return None
