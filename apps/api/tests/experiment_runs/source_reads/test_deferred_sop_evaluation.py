from types import SimpleNamespace as NS

from workflow_plan_setup import ROOT

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.evidence.model import EvidenceKind, EvidenceRecord
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.runs.b4_wait_for_context import (
    eligible_resources,
    evaluation_includes,
    matches_saved_call,
)
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.source_reads import build_case_read_settings
from incident_platform.inference.model import CALL_COMPLETED, SourceToolKind, ToolRequest
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.state.binding import StateBinding


def test_sop_checks_context_matches_selected_sources(monkeypatch):
    case = next(x for x in load_comparison_cases(ROOT) if x.case_id == "smoke-in-several-areas-missing-evidence")
    records = tuple(EvidenceRecord(schema_id=EvidenceKind.RECORD,
        evidence_id=e.evidence_id, source_id=e.source_id, modality=e.modality, payload=e.payload,
        entity_refs=e.entity_refs, observed_at="2026-01-01T00:00:00Z", received_at="2026-01-01T00:00:00Z")
        for event in case.scenario.events for e in (event.evidence_input,))
    binding = load_case_sources(ROOT, case.case_id, DIGITAL_TWIN_ON)
    case_sources = NS(binding=binding, source_profile=build_case_read_settings(binding), delivered_receipt_ids=("read",))
    all_ids = eligible_resources(records, case_sources, capacity=10)
    assert len(all_ids) > 1
    assert eligible_resources(records, case_sources, capacity=len(all_ids) - 1) == ()
    assert eligible_resources(records + records, case_sources, capacity=len(all_ids)) == all_ids
    off = load_case_sources(ROOT, case.case_id, DIGITAL_TWIN_OFF)
    assert eligible_resources(records, NS(binding=off, source_profile=build_case_read_settings(off)), capacity=10) == ()
    query_map = {x.resource_id: x.query for x in case_sources.source_profile.digital_twin}
    assert len(query_map) > len(all_ids)
    contexts = tuple(NS(context_id=x, query=NS(to_graph_query=lambda x=x: query_map[x])) for x in all_ids)
    monkeypatch.setattr("incident_platform.experiments.runs.b4_wait_for_context._state_map_reference",
                        lambda artifact: artifact.context_id)
    claims = tuple(NS(context=x.context_id, query=x.query.to_graph_query()) for x in contexts)
    assert not evaluation_includes(NS(selection=NS(contexts=claims[:-1])), contexts)
    assert not evaluation_includes(NS(selection=NS(contexts=claims[:-1] + (claims[0],))), contexts)
    assert evaluation_includes(NS(selection=NS(contexts=claims)), contexts)

    basis = StateBinding.model_validate(dict(schema_id="incident_state",
        run_id="run", incident_id="incident", state_version=2,
        state_hash=dict(value="a" * 64, hash_algorithm="sha-256", json_format="rfc8785")))
    ctx = NS(run_id=basis.run_id, incident_id=basis.incident_id, state_version=2,
             trace_id="trace", role=ROLE_PLANNING)
    receipt = NS(context=ctx, receipt_id="read", basis=StateOutputBasis(kind="state", state=basis),
                 case_id=binding.case_id, dt_mode=binding.dt_mode, source_profile_sha256=binding.source_profile_sha256,
                 observation=NS(resource_id="sop-main"))
    proposal = ToolRequest(
        name=SOP_CHECK_TOOL, source_kind=SourceToolKind.CASE,
        arguments_json='{"resource_id":"sop-main"}',
    )
    call = NS(request=NS(context=ctx), result=NS(status=CALL_COMPLETED, tool_requests=(proposal,)))
    round_ = NS(role_id=ROLE_PLANNING, calls=(call,), after=basis)
    def match(*, role="planning", expected=basis):
        return matches_saved_call(receipt, sources=case_sources, basis=expected, trace_id="trace",
            rounds=(round_,), role=role, tool_name=SOP_CHECK_TOOL)
    assert match()
    assert not match(role=ROLE_SOP_CONTEXT_RETRIEVAL)
    assert not match(expected=basis.model_copy(update={"state_version": 3}))
    case_sources.delivered_receipt_ids = ()
    assert not match()
