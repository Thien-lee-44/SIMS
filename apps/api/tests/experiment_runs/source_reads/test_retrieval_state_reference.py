import json

from workflow_plan_setup import ROOT, observed_template

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.contracts.baselines import B3, B4
from incident_platform.experiments.inputs.build_plan import build_selected_b4_plans
from incident_platform.experiments.runs.check_reported_locations import (
    reported_location_coverage_enabled,
)
from incident_platform.experiments.runs.check_role_state_reply import b4_role_basis_echo
from incident_platform.experiments.runs.model_requests import _b4_claim_instructions
from incident_platform.experiments.runs.plan_summary import b4_report_facts
from incident_platform.experiments.runs.run_case import _decode_named_role_completion
from incident_platform.output.planning_evidence import planning_evidence_handles_enabled
from incident_platform.state.binding import StateBinding


def test_retrieval_reply_requires_the_current_matching_state() -> None:
    template = observed_template()
    selection = frozenset({"air-handler-fan-fault-complete-evidence"})
    flags = dict(atomic_claims=True, planning_evidence_handles=True,
                 reported_location_coverage=True, summarize_cited_facts=True)
    old, _ = build_selected_b4_plans(ROOT, template, selection, **flags)
    scoped, plans = build_selected_b4_plans(ROOT, template, selection, role_basis_echo=True, **flags)
    assert scoped.suite_id != old.suite_id
    assert scoped.common_factors == old.common_factors
    assert scoped.adaptive_policy == old.adaptive_policy
    for plan in plans:
        config = next(config for config in plan.configs if config.configuration == B4)
        planning = next(role for role in config.configuration_specific.roles if role.role_id == ROLE_PLANNING)
        assert _b4_claim_instructions(config, planning) is not None
        assert planning_evidence_handles_enabled(config.configuration, config.suite_id, planning.role_id)
        assert reported_location_coverage_enabled(config.configuration, config.suite_id, planning.role_id)
        assert b4_report_facts(config.configuration, config.suite_id, planning.role_id) is not None
    post_admission = StateBinding.model_validate({
        "schema_id": "incident_state", "run_id": "run-fixture",
        "incident_id": "incident-fixture", "state_version": 8, "state_hash": {
            "value": "b" * 64, "hash_algorithm": "sha-256", "json_format": "rfc8785",
        },
    })
    assert b4_role_basis_echo(B4, old.suite_id, ROLE_SOP_CONTEXT_RETRIEVAL, post_admission) is None
    assert b4_role_basis_echo(B3, scoped.suite_id, ROLE_SOP_CONTEXT_RETRIEVAL, post_admission) is None
    assert b4_role_basis_echo(B4, scoped.suite_id, "planning", post_admission) is None
    echo = b4_role_basis_echo(B4, scoped.suite_id, ROLE_SOP_CONTEXT_RETRIEVAL, post_admission)
    assert echo is not None and echo["exact_basis"] == post_admission.model_dump(mode="json")
    doc = dict(schema_id="source_run_role_reply", role_id=ROLE_SOP_CONTEXT_RETRIEVAL,
               role_profile="check_sources", reason="Synthetic fixture.", proposals=[],
               output=None, claim_checks=[], basis=echo["exact_basis"])
    _, accepted = _decode_named_role_completion(json.dumps(doc), ROLE_SOP_CONTEXT_RETRIEVAL)
    assert accepted is not None and accepted.basis == post_admission
    assert isinstance(doc["basis"], dict)
    for modification in ({"state_version": 7}, {"run_id": "different-run"}, {"state_hash": dict(
            post_admission.state_hash.model_dump(), value="a" * 64)}):
        stale_document = doc | {"basis": doc["basis"] | modification}
        _, stale = _decode_named_role_completion(json.dumps(stale_document), ROLE_SOP_CONTEXT_RETRIEVAL)
        # The unchanged runner and independent history compare the parsed basis by exact equality.
        assert stale is not None and stale.basis != post_admission
