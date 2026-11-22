"""Prompt-only adjudication units for the exact standalone B4 panel failure pattern."""

import re

B4_CLAIM_UNITS_VERSION = "b4-claim-evidence-units-r1"
B4_CLAIM_UNITS_SUFFIX = "-c1"
_CLAIM_UNITS_SUITE = re.compile(r"^dev30-b4-diagnostic-plan-r1-(?:[0-9a-f]{21}|[0-9a-f]{18}-ds)-c1(?:-|$)")


def b4_claim_units_projection(configuration: str, suite: str, role: str | None) -> dict[str, str] | None:
    if configuration != "B4" or role != "planning" or not _CLAIM_UNITS_SUITE.match(suite):
        return None
    return {
        "version": B4_CLAIM_UNITS_VERSION,
        "reported_location": (
            "If needed, state a report's location as one separate reported observation and cite only "
            "the evidence record that says it. Do not combine it with independently delivered topology."
        ),
        "topology_location": (
            "If a delivered DT relation directly links the incident entity to a reported area, assert that "
            "single edge as a separate topology observation supported by the exact DT context, both edge "
            "endpoints and that edge. Do not append a whole room-floor-building path from additional edges. "
            "If no single delivered edge proves it, leave the location unverified."
        ),
        "unresolved_sop": (
            "Never combine multiple SOP requirement occurrences into one status claim with many SOP references. "
            "Keep all exact source_findings, and identify the decision-relevant open checks in terminal.reason "
            "or terminal.operator_decision_requested, as applicable. A specific unresolved occurrence matters "
            "as a single claim only if the cited delivered evidence supports that statement about the observation. "
            "An open check does not establish the underlying operational fact, its negation, or authority."
        ),
    }
