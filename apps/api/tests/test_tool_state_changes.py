"""The historical experiment import remains a compatibility alias."""

from incident_platform.experiments.tool_state_changes import sop_changes as legacy_sop_changes
from incident_platform.sop.tool_changes import sop_changes


def test_legacy_sop_changes_reexports_the_canonical_implementation() -> None:
    assert legacy_sop_changes is sop_changes
