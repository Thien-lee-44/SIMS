"""Check location details from sample smoke reports."""

from types import SimpleNamespace

from workflow_plan_setup import ROOT

from incident_platform.contracts.source_operations import CHECK_SOP, READ_DIGITAL_TWIN
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.model import EvidenceKind, EvidenceRecord
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.runs.check_reported_locations import (
    build_reported_location_coverage,
)
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.source_reads import build_case_read_settings
from incident_platform.sop.location_models import StateCaseSopEvaluation
from incident_platform.tools.source_contracts import CaseSourceToolObservation


def test_explicit_location_coverage_tracks_spare_read_and_saved_sop_scope() -> None:
    case = next(case for case in load_comparison_cases(ROOT) if case.case_id == "smoke-in-several-areas-missing-evidence")
    source_selection = load_case_sources(ROOT, case.case_id, DIGITAL_TWIN_ON)
    available = tuple((item.resource_id, item.query) for item in build_case_read_settings(source_selection).digital_twin)
    records = tuple(
        EvidenceRecord(schema_id=EvidenceKind.RECORD,
            evidence_id=source.evidence_id, source_id=source.source_id, modality=source.modality,
            payload=source.payload, entity_refs=source.entity_refs,
            observed_at="2026-01-01T00:00:00Z", received_at="2026-01-01T00:00:00Z")
        for event in case.scenario.events for source in (event.evidence_input,)
    )
    original_view = build_reported_location_coverage(records, available, (), dt_mode=DIGITAL_TWIN_ON, planning_lookup_slots=0)
    rows = original_view["reported_locations"]
    eligible = tuple(row["reported_location_id"] for row in rows)
    assert len(eligible) >= 2 and len(available) > len(eligible)
    assert all(row["lookup_status"] == "not_queried" for row in rows)
    expected = {
        r.payload["reported_location_id"] for r in records if "smoke_reported" in r.payload
        or "concurrent smoke report" in r.payload.get("observation", "").lower()
    }
    assert set(eligible) == expected
    direct = next(r for r in records if r.payload["reported_location_id"] in eligible
                  and "smoke_reported" not in r.payload)
    extra_id = "synthetic-unpinned-reported-site"
    extra = direct.model_dump(mode="json")
    extra["evidence_id"] = "synthetic-extra-report"
    extra["entity_refs"] = [extra_id]
    extra["payload"].update(reported_location_id=extra_id, reported_entity_id=extra_id,
                            observation="A field operator reports smoke at this assigned location.")
    more = EvidenceRecord.model_validate(extra)
    extended = build_reported_location_coverage((*records, more), available, (),
                                               dt_mode=DIGITAL_TWIN_ON, planning_lookup_slots=1)
    assert next(r for r in extended["reported_locations"] if r["reported_location_id"] == extra_id)[
        "lookup_status"] == "no_pinned_lookup"
    extra["payload"]["observation"] = "No smoke was reported at this location."
    negative = EvidenceRecord.model_validate(extra)
    assert build_reported_location_coverage((*records, negative), available, (),
        dt_mode=DIGITAL_TWIN_ON, planning_lookup_slots=0)["reported_locations"] == rows
    first = eligible[0]
    resource, query = next((resource, query) for resource, query in available if query.target_entity_id == first)

    def delivered(resource, query, identity, status="resolved"):
        artifact = DtContext.model_construct(context_id=identity,
            query=SimpleNamespace(to_graph_query=lambda: query), resolution_status=status)
        return CaseSourceToolObservation.model_construct(resource_id=resource, operation=READ_DIGITAL_TWIN, artifact=artifact)

    known = delivered(resource, query, "saved-topology")
    artifact = StateCaseSopEvaluation.model_construct(selection=SimpleNamespace(contexts=(
        SimpleNamespace(context=SimpleNamespace(context_id=known.artifact.context_id), query=query),
    )))
    sop = CaseSourceToolObservation.model_construct(resource_id="sop-main", operation=CHECK_SOP, artifact=artifact)
    # Existing model-facing spare slot is a hint, not an extra or injected tool.
    duplicate_reports = records + records
    next_view = build_reported_location_coverage(duplicate_reports, available, (known, sop),
                                                  dt_mode=DIGITAL_TWIN_ON, planning_lookup_slots=1)
    assert len(next_view["reported_locations"]) == len(eligible)
    assert next_view["planning_lookup_slots"] == 1
    computed = {row["reported_location_id"]: row for row in next_view["reported_locations"]}
    assert computed[first]["lookup_status"] == "queried_resolved_topology"
    assert computed[first]["used_by_saved_sop_evaluation"] is True
    other = next(x for x in eligible if x != first)
    assert computed[other]["lookup_status"] == "not_queried"
    resource2, query2 = next((res, q) for res, q in available if q.target_entity_id == other)
    assert computed[other]["unqueried_resource"] == resource2
    assert next_view["unqueried_beyond_current_budget"] == max(0, len(eligible) - 1 - next_view["planning_lookup_slots"])

    # A new read may be unresolved and is never retroactively a read used by SOP.
    second = delivered(resource2, query2, "untested-saved-by-sop", "ambiguous")
    updated = build_reported_location_coverage(records, available, (known, sop, second),
                                                dt_mode=DIGITAL_TWIN_ON, planning_lookup_slots=0)
    other_row = next(r for r in updated["reported_locations"] if r["reported_location_id"] == other)
    assert other_row["lookup_status"] == "queried_unresolved"
    assert other_row["used_by_saved_sop_evaluation"] is False

    off = build_reported_location_coverage(records, available, (known, sop), dt_mode=DIGITAL_TWIN_OFF, planning_lookup_slots=9)
    assert off["planning_lookup_slots"] == 0
    assert all(r["lookup_status"] == "not_evaluated_dt_off" and r["unqueried_resource"] is None
               and not r["used_by_saved_sop_evaluation"] for r in off["reported_locations"])
