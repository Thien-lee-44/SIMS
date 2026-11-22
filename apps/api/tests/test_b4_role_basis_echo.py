import json

from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments.observed_attempt_runner import _decode_named_role_completion
from incident_platform.experiments.observed_native_plan import build_b4_diagnostic_plans
from incident_platform.experiments.observed_role_basis_echo import b4_role_basis_echo
from incident_platform.state.binding import StateBinding
from incident_platform.experiments.observed_requests import _b4_atomic_claims_projection
from incident_platform.experiments.observed_planning_evidence import planning_evidence_handles_enabled
from incident_platform.experiments.dev30_reported_location_coverage import reported_location_coverage_enabled
from incident_platform.experiments.observed_planning_summary import b4_summary_facts_projection


def test_retrieval_basis_echo_uses_current_binding_without_accepting_stale_or_mismatched() -> None:
    template = observed_template()
    selection = frozenset({"equipment-ahu-fan-fault-01.clean"})
    flags = dict(atomic_claims=True, planning_evidence_handles=True,
                 reported_location_coverage=True, summary_facts_only=True)
    old, _ = build_b4_diagnostic_plans(ROOT, template, selection, **flags)
    scoped, plans = build_b4_diagnostic_plans(ROOT, template, selection, role_basis_echo=True, **flags)
    assert scoped.suite_id != old.suite_id
    assert scoped.common_factors == old.common_factors
    assert scoped.adaptive_policy == old.adaptive_policy
    for plan in plans:
        config = next(config for config in plan.configs if config.configuration == "B4")
        planning = next(role for role in config.configuration_specific.roles if role.role_id == "planning")
        assert _b4_atomic_claims_projection(config, planning) is not None
        assert planning_evidence_handles_enabled(config.configuration, config.suite_id, planning.role_id)
        assert reported_location_coverage_enabled(config.configuration, config.suite_id, planning.role_id)
        assert b4_summary_facts_projection(config.configuration, config.suite_id, planning.role_id) is not None
    post_admission = StateBinding.model_validate({
        "schema_id": "incident_state", "schema_version": "1.0.0", "run_id": "run-fixture",
        "incident_id": "incident-fixture", "state_version": 8, "state_hash": {
            "value": "b" * 64, "hash_algorithm": "sha-256", "canonicalization_id": "plan04-jcs-rfc8785-v1",
        },
    })
    assert b4_role_basis_echo("B4", old.suite_id, "sop_context_retrieval", post_admission) is None
    assert b4_role_basis_echo("B3", scoped.suite_id, "sop_context_retrieval", post_admission) is None
    assert b4_role_basis_echo("B4", scoped.suite_id, "planning", post_admission) is None
    echo = b4_role_basis_echo("B4", scoped.suite_id, "sop_context_retrieval", post_admission)
    assert echo is not None and echo["exact_basis"] == post_admission.model_dump(mode="json")
    doc = dict(schema_id="role_response", schema_version="3.0.0", role_id="sop_context_retrieval",
               role_version="observed-output4-roles-r1", reason="Synthetic fixture.", proposals=[],
               output=None, judgments=[], basis=echo["exact_basis"])
    _, accepted = _decode_named_role_completion(json.dumps(doc), "sop_context_retrieval")
    assert accepted is not None and accepted.basis == post_admission
    assert isinstance(doc["basis"], dict)
    for modification in ({"state_version": 7}, {"run_id": "different-run"}, {"state_hash": dict(
            post_admission.state_hash.model_dump(), value="a" * 64)}):
        stale_document = doc | {"basis": doc["basis"] | modification}
        _, stale = _decode_named_role_completion(json.dumps(stale_document), "sop_context_retrieval")
        # The unchanged runner and independent journal compare the parsed basis by exact equality.
        assert stale is not None and stale.basis != post_admission
