"""Tell the B4 planner to keep reports, map facts and SOP checks separate."""

import re

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.run_names import b4_suite_suffix

B4_CLAIM_UNITS_VERSION = "claim-by-source"
B4_CLAIM_UNITS_SUFFIX = "-c1"
_CLAIM_UNITS_SUITE = re.compile(r"^(?:[0-9a-f]{21}|[0-9a-f]{18}-ds)-c1(?:-|$)")


def b4_claim_instructions(configuration: str, suite: str, role: str | None) -> dict[str, str] | None:
    if configuration != B4 or role != ROLE_PLANNING or not _CLAIM_UNITS_SUITE.match(b4_suite_suffix(suite)):
        return None
    return {
        "version": B4_CLAIM_UNITS_VERSION,
        "reported_location": (
            "If needed, state a report's location as one separate reported observation and cite only "
            "the evidence record that says it. Do not combine it with independently delivered topology."
        ),
        "topology_location": (
            "If a Digital Twin link supplied to the role directly links the incident entity to a reported area, assert that "
            "single edge as a separate topology observation supported by the exact Digital Twin result, both edge "
            "endpoints and that edge. Do not append a whole room-floor-building path from additional edges. "
            "If no single delivered edge proves it, leave the location unverified."
        ),
        "unresolved_sop": (
            "Never combine multiple SOP requirement occurrences into one status claim with many SOP references. "
            "Keep all exact source_findings, and identify the decision-relevant open checks in outcome.reason "
            "or outcome.operator_decision_requested, as applicable. A specific unresolved occurrence matters "
            "as a single claim only if the cited delivered evidence supports that statement about the observation. "
            "An open check does not establish the underlying operational fact, its negation, or authority."
        ),
    }
