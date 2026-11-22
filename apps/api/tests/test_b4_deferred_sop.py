from types import SimpleNamespace as NS

from observed_native_fixtures import ROOT

from incident_platform.evidence.model import EvidenceRecord
from incident_platform.experiments.b4_deferred_sop import eligible_resources, evaluation_includes, matches_owned_call
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.experiments.dev30_source_observations import dev30_source_profile
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.state.binding import StateBinding


def test_multiarea_real_fixture_and_scoped_receipt_gate(monkeypatch):
    case = next(x for x in load_dev30_catalog(ROOT) if x.case_id == "fire-multiarea-smoke-01.missing")
    records = tuple(EvidenceRecord(schema_id="evidence_record", schema_version="1.0.0",
        evidence_id=e.evidence_id, source_id=e.source_id, modality=e.modality, payload=e.payload,
        entity_refs=e.entity_refs, observed_at="2026-01-01T00:00:00Z", received_at="2026-01-01T00:00:00Z")
        for event in case.scenario.events for e in (event.evidence_input,))
    binding = bind_dev30_sources(ROOT, case.case_id, "on")
    owner = NS(binding=binding, source_profile=dev30_source_profile(binding), delivered_receipt_ids=("read",))
    all_ids = eligible_resources(records, owner, capacity=10)
    assert len(all_ids) > 1
    assert eligible_resources(records, owner, capacity=len(all_ids) - 1) == ()
    assert eligible_resources(records + records, owner, capacity=len(all_ids)) == all_ids
    off = bind_dev30_sources(ROOT, case.case_id, "off")
    assert eligible_resources(records, NS(binding=off, source_profile=dev30_source_profile(off)), capacity=10) == ()
    query_map = {x.resource_id: x.query for x in owner.source_profile.digital_twin}
    assert len(query_map) > len(all_ids)
    contexts = tuple(NS(context_id=x, query=NS(to_graph_query=lambda x=x: query_map[x])) for x in all_ids)
    monkeypatch.setattr("incident_platform.experiments.b4_deferred_sop._state_context_reference",
                        lambda artifact: artifact.context_id)
    claims = tuple(NS(context=x.context_id, query=x.query.to_graph_query()) for x in contexts)
    assert not evaluation_includes(NS(selection=NS(contexts=claims[:-1])), contexts)
    assert not evaluation_includes(NS(selection=NS(contexts=claims[:-1] + (claims[0],))), contexts)
    assert evaluation_includes(NS(selection=NS(contexts=claims)), contexts)

    basis = StateBinding.model_validate(dict(schema_id="incident_state", schema_version="1.0.0",
        run_id="run", incident_id="incident", state_version=2,
        state_hash=dict(value="a" * 64, hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1")))
    ctx = NS(run_id=basis.run_id, incident_id=basis.incident_id, state_version=2,
             trace_id="trace", role="planning")
    receipt = NS(context=ctx, receipt_id="read", basis=StateOutputBasis(kind="state", state=basis),
                 case_id=binding.case_id, dt_mode=binding.dt_mode, source_profile_sha256=binding.source_profile_sha256,
                 observation=NS(resource_id="sop-main"))
    call = NS(request=NS(context=ctx), result=NS(status="completed", tool_requests=(NS(
              name="source.sop.evaluate", version="2.0.0", arguments_json='{"resource_id":"sop-main"}'),)))
    round_ = NS(role_id="planning", calls=(call,), after=basis)
    def match(*, role="planning", expected=basis):
        return matches_owned_call(receipt, sources=owner, basis=expected, trace_id="trace",
            rounds=(round_,), role=role, tool_name="source.sop.evaluate")
    assert match()
    assert not match(role="sop_context_retrieval")
    assert not match(expected=basis.model_copy(update={"state_version": 3}))
    owner.delivered_receipt_ids = ()
    assert not match()
