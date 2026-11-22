from incident_platform.experiments.dev30_handoff import _owned_report_findings
from incident_platform.sop.evaluation_sources import EvidenceFieldRef, EvidenceSourceRef
from incident_platform.sop.location_models import FactFindingV2


def _source(idx: int) -> EvidenceSourceRef:
    return EvidenceSourceRef(schema_id="evidence_record", schema_version="2.0.0",
                             run_id="owned-run", evidence_id=f"evidence-{idx}")


def _field(source: EvidenceSourceRef) -> EvidenceFieldRef:
    return EvidenceFieldRef(kind="evidence_field", run_id=source.run_id,
                            evidence_id=source.evidence_id, payload_path=("smoke_reported",),
                            value_encoding="scalar")


def test_owned_b4_report_survives_duplicate_receipts_but_not_conflict_or_foreign_proof() -> None:
    first, second, other = (_source(i) for i in (1, 2, 3))
    scoped = (first, second)
    affirmative = FactFindingV2(
        requirement_id="req-smoke_reported", status="known", value=True,
        source_refs=(_field(first), _field(second)), conflict_refs=(), reason_code="KNOWN_VALUE",
    )
    unscoped = affirmative.model_copy(update={"source_refs": (_field(other),)})
    negative = affirmative.model_copy(update={"value": False})
    conflicting = FactFindingV2(
        requirement_id="req-smoke_reported", status="conflicted", value=None,
        source_refs=(_field(first), _field(second)), conflict_refs=(), reason_code="SOURCE_CONFLICT",
    )
    assert _owned_report_findings((affirmative, affirmative, unscoped), scoped) == [{
        "source": "current_owner_verified_sop",
        "statement": "Current scoped evidence contains a smoke report.",
        "source_record_count": 2,
        "physical_occurrence_confirmed": False,
    }]
    assert _owned_report_findings((unscoped,), scoped) == []
    assert _owned_report_findings((affirmative, negative), scoped) == []
    assert _owned_report_findings((affirmative, conflicting), scoped) == []
