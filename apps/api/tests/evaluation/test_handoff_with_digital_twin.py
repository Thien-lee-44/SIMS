"""Check that B4 handoffs cite only supported Digital Twin facts."""

from types import SimpleNamespace as NS

from incident_platform.contracts.baselines import B4
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED, CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.evidence.model import EvidenceKind
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.runs.handoff_summary import render_human_handoff
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.output.reference_output import CommonDtCitation
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


def test_b4_handoff_keeps_supported_dt_only_verdict_for_mixed_claim():
    context_ref = CommonDtCitation.model_validate({
        "context": {"schema_id": "dt_context", "context_id": "dt-one",
            "artifact_hash": {"value": "a" * 64, "hash_algorithm": "sha-256",
                "json_format": "rfc8785",
                "hash_fields": "context_record"}},
        "entity_ids": ["panel", "panel-room"], "relation_ids": [],
    })
    basis = NS(kind="state")
    claim = NS(claim_id="c1", statement="The pinned registry maps the panel to the panel room.",
               evidence_refs=("candidate-also-had-evidence",), sop_refs=(), digital_twin_refs=(context_ref,))
    claim_check = NS(claim_id="c1", status=CLAIM_SUPPORTED, evidence_refs=(), sop_refs=(), digital_twin_refs=(context_ref,))
    context = NS(run_id="run", incident_id="incident", basis=basis, evidence_sources=(),
                 dt_contexts=(context_ref.context,))
    candidate = NS(basis=basis, assessment=NS(claims=(claim,)), unresolved_conflicts=())
    result = NS(outcome="human_handoff", output=None, violations=(), verification=NS(violations=(), claim_checks=(claim_check,)))
    record = NS(final_outcome="human_handoff", execution_status=RUN_COMPLETED, configuration=B4,
                dt_condition=DIGITAL_TWIN_ON, run_id="run", incident_id="incident", final_basis=basis)
    attempt = NS(record=record, acceptance=NS(result=result, candidate=candidate, context=context))
    assert render_human_handoff(attempt)["findings"] == [{
        "statement": claim.statement, "digital_twin_refs": [context_ref.model_dump(mode="json")],
    }]
    assert result.output is None and result.outcome == HUMAN_HANDOFF
    claim_check.status = CLAIM_UNCERTAIN
    assert render_human_handoff(attempt)["findings"] == []
    claim_check.status = CLAIM_SUPPORTED
    record.dt_condition = DIGITAL_TWIN_OFF
    assert render_human_handoff(attempt)["findings"] == []
    record.dt_condition = DIGITAL_TWIN_ON
    context.dt_contexts = ()
    assert render_human_handoff(attempt)["findings"] == []
    context.dt_contexts = (context_ref.context,)
    claim.digital_twin_refs = (context_ref.model_copy(update={"entity_ids": ("different-entity",)}),)
    assert render_human_handoff(attempt)["findings"] == []
    claim.digital_twin_refs = (context_ref,)
    record.final_basis = NS(kind="other")
    assert render_human_handoff(attempt)["findings"] == []
    record.final_basis = basis
    exact_evidence = EvidenceSourceRef(schema_id=EvidenceKind.RECORD,
                                       run_id="run", evidence_id="original-evidence")
    claim.evidence_refs = (exact_evidence,)
    claim_check.evidence_refs = (exact_evidence,)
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
