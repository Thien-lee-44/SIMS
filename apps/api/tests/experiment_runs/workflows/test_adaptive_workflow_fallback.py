from incident_platform.contracts.procedure_check_codes import KNOWN_VALUE, SOURCE_CONFLICT
from incident_platform.evidence.model import EvidenceKind
from incident_platform.experiments.runs.handoff_summary import _find_report_facts
from incident_platform.sop.evaluation_sources import EvidenceFieldRef, EvidenceSourceRef
from incident_platform.sop.location_models import CaseFactFinding


def _source(idx: int) -> EvidenceSourceRef:
    return EvidenceSourceRef(schema_id=EvidenceKind.WITH_SOURCE,
                             run_id="saved-run", evidence_id=f"evidence-{idx}")


def _field(source: EvidenceSourceRef) -> EvidenceFieldRef:
    return EvidenceFieldRef(kind="evidence_field", run_id=source.run_id,
                            evidence_id=source.evidence_id, payload_path=("smoke_reported",),
                            value_encoding="scalar")


def test_adaptive_report_accepts_repeated_receipts_with_matching_evidence() -> None:
    first, second, other = (_source(i) for i in (1, 2, 3))
    scoped = (first, second)
    affirmative = CaseFactFinding(
        requirement_id="req-smoke_reported", status="known", value=True,
        source_refs=(_field(first), _field(second)), conflict_refs=(), reason_code=KNOWN_VALUE,
    )
    unscoped = affirmative.model_copy(update={"source_refs": (_field(other),)})
    negative = affirmative.model_copy(update={"value": False})
    conflicting = CaseFactFinding(
        requirement_id="req-smoke_reported", status="conflicted", value=None,
        source_refs=(_field(first), _field(second)), conflict_refs=(), reason_code=SOURCE_CONFLICT,
    )
    assert _find_report_facts((affirmative, affirmative, unscoped), scoped) == [{
        "source": "current_verified_sop",
        "statement": "Current scoped evidence contains a smoke report.",
        "source_record_count": 2,
        "physical_occurrence_confirmed": False,
    }]
    assert _find_report_facts((unscoped,), scoped) == []
    assert _find_report_facts((affirmative, negative), scoped) == []
    assert _find_report_facts((affirmative, conflicting), scoped) == []
