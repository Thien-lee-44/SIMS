"""Only supported, exactly delivered DT citations can appear in B4 handoffs."""

from types import SimpleNamespace as NS

from incident_platform.experiments.dev30_handoff import render_human_handoff
from incident_platform.output.common_model import CommonDtCitation
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


def test_b4_handoff_retains_supported_dt_only_verdict_for_mixed_claim():
    context_ref = CommonDtCitation.model_validate({
        "context": {"schema_id": "dt_context", "schema_version": "1.0.0", "context_id": "dt-one",
            "artifact_hash": {"value": "a" * 64, "hash_algorithm": "sha-256",
                "canonicalization_id": "plan04-jcs-rfc8785-v1",
                "projection_id": "dt-context-document-r1"}},
        "entity_ids": ["panel", "panel-room"], "relation_ids": [],
    })
    basis = NS(kind="state")
    claim = NS(claim_id="c1", statement="The pinned registry maps the panel to the panel room.",
               evidence_refs=("candidate-also-had-evidence",), sop_refs=(), digital_twin_refs=(context_ref,))
    judgment = NS(claim_id="c1", status="supported", evidence_refs=(), sop_refs=(), digital_twin_refs=(context_ref,))
    context = NS(run_id="run", incident_id="incident", basis=basis, evidence_sources=(),
                 dt_contexts=(context_ref.context,))
    candidate = NS(basis=basis, assessment=NS(claims=(claim,)), unresolved_conflicts=())
    result = NS(outcome="human_handoff", output=None, violations=(), verification=NS(violations=(), judgments=(judgment,)))
    record = NS(terminal_outcome="human_handoff", execution_status="completed", configuration="B4",
                dt_condition="on", run_id="run", incident_id="incident", final_basis=basis)
    attempt = NS(record=record, acceptance=NS(result=result, candidate=candidate, context=context))
    assert render_human_handoff(attempt)["findings"] == [{
        "statement": claim.statement, "digital_twin_refs": [context_ref.model_dump(mode="json")],
    }]
    assert result.output is None and result.outcome == "human_handoff"
    judgment.status = "uncertain"
    assert render_human_handoff(attempt)["findings"] == []
    judgment.status = "supported"
    record.dt_condition = "off"
    assert render_human_handoff(attempt)["findings"] == []
    record.dt_condition = "on"
    context.dt_contexts = ()
    assert render_human_handoff(attempt)["findings"] == []
    context.dt_contexts = (context_ref.context,)
    claim.digital_twin_refs = (context_ref.model_copy(update={"entity_ids": ("different-entity",)}),)
    assert render_human_handoff(attempt)["findings"] == []
    claim.digital_twin_refs = (context_ref,)
    record.final_basis = NS(kind="other")
    assert render_human_handoff(attempt)["findings"] == []
    record.final_basis = basis
    exact_evidence = EvidenceSourceRef(schema_id="evidence_record", schema_version="1.0.0",
                                       run_id="run", evidence_id="original-evidence")
    claim.evidence_refs = (exact_evidence,)
    judgment.evidence_refs = (exact_evidence,)
    assert render_human_handoff(attempt)["findings"] == []
    context.evidence_sources = (exact_evidence,)
    assert render_human_handoff(attempt)["findings"] == [{
        "statement": claim.statement,
        "evidence_refs": [exact_evidence.model_dump(mode="json")],
        "digital_twin_refs": [context_ref.model_dump(mode="json")],
    }]
    # A foreign DT context must not be hidden by a valid evidence family.
    context.dt_contexts = ()
    assert render_human_handoff(attempt)["findings"] == []
