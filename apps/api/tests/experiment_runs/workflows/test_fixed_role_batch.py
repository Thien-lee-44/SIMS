"""Check saved role settings and evidence for proposed routing rules."""

import pytest

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B1, B3, B4
from incident_platform.evaluation.fixed_role_failures import (
    FailureEvidence,
    propose_candidate_signal,
)


def test_saved_matrix_keeps_trace_space_for_each_role() -> None:
    from batch_cases import selected_config
    from comparison_cases import matrix

    base, _ = selected_config(B1)
    plan, _ = matrix()
    role_config = plan.configs[-1]
    role_count = len(role_config.configuration_specific.profile.roles)
    before = base.common_factors.resources.trace_limits
    expected = before.model_copy(
        update={
            "max_actions": before.max_actions + role_count,
            "max_events": before.max_events + 2 * role_count,
            "max_total_bytes": (
                before.max_total_bytes + 2 * role_count * before.max_event_bytes
            ),
        }
    )
    assert all(
        config.common_factors.resources.trace_limits == expected for config in plan.configs
    )
    assert role_config.configuration_specific.profile.trace_limits == expected


def test_checked_failures_keep_the_routing_signal_as_a_candidate():
    empty = propose_candidate_signal("missing_information", ())
    assert empty.status == "candidate" and empty.evidence_status == "insufficient_evidence"

    evidence = FailureEvidence(
        category="conflict_or_missing_information",
        configuration=B3,
        run_id="run-1",
        trace_id="trace-1",
        incident_id="incident-1",
        code="MANDATORY_INFORMATION_UNRESOLVED",
        role_id=ROLE_PLANNING,
    )
    observed = propose_candidate_signal("missing_information", (evidence,))
    assert observed.status == "candidate"
    assert observed.evidence_status == "checked_test_failures"
    assert observed.evidence == (evidence,)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("category", "invented", "taxonomy category"),
        ("configuration", B4, "benchmark configuration"),
        ("role_id", "invented", "known B3 role"),
        ("dataset_split", "TEST", "Use reviewed failures from the test cases"),
    ],
)
def test_candidate_signal_scaffold_rejects_untyped_taxonomy_values(
    field: str,
    value: str,
    message: str,
) -> None:
    values = {
        "category": "planning",
        "configuration": B3,
        "run_id": "run-1",
        "trace_id": "trace-1",
        "incident_id": "incident-1",
        "code": "FAILED",
        "role_id": ROLE_PLANNING,
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        FailureEvidence(**values)  # type: ignore[arg-type]  # deliberate invalid contract input

    with pytest.raises(ValueError, match="known candidate signal"):
        propose_candidate_signal("invented", ())  # type: ignore[arg-type]  # rejected signal
