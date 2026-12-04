"""Reconstruct operator cards from immutable reports and their saved reading context."""

from incident_platform.buildings.reports.demo_reports import READ_OPERATOR_REPORT, DemoReportView
from incident_platform.buildings.reports.incident_context import ReportBuildingContext
from incident_platform.buildings.simulation.telemetry import TelemetryReading, measurement_payload
from incident_platform.evidence.model import EvidenceWithSource


def saved_report_view(record: EvidenceWithSource, context: ReportBuildingContext) -> DemoReportView:
    if context.report_received_at != record.received_at or context.through_simulation_second is None:
        raise ValueError("The saved reading context does not match the report.")
    operations = {step.operation for step in record.processing_steps}
    operator = READ_OPERATOR_REPORT in operations
    if not record.entity_refs or (not operator and len(record.entity_refs) != 1):
        raise ValueError("The saved report must locate one object.")
    # A person can compare several rooms; its first room is the card's map anchor.
    entity_id = record.entity_refs[0]
    reading = None
    smoke = "read_fire_illustration" in operations and record.payload.get("illustration") is True
    if smoke and not any(item.room_id == entity_id and item.source_id == record.source_id
                         and item.observed_at == record.observed_at and item.value is True
                         for item in context.indicators):
        raise ValueError("The saved smoke report has no matching observed indicator.")
    if record.modality == "sensor" and not smoke:
        matches = [
            item for item in context.latest
            if item.reading.entity_id == entity_id
            and item.simulation_second == context.through_simulation_second
            and item.received_at == record.observed_at
            and item.reading.unit is not None
            and measurement_payload(item.reading.kind.value, item.reading.value, item.reading.unit) == record.payload
        ]
        if len(matches) != 1:
            raise ValueError("The saved sensor report has no matching physical reading.")
        point = matches[0].reading
        reading = TelemetryReading.model_validate({
            "entity_id": entity_id, "point": point.point, "quantity": point.kind.value,
            "unit": point.unit, "value": point.value,
        })
    text = record.payload.get("text")
    return DemoReportView(
        id=record.evidence_id, entity_id=entity_id,
        source="sensor" if reading or smoke else "operator_report" if operator else "field_report",
        origin="operator" if operator else "simulation",
        simulation_second=context.through_simulation_second,
        observed_at=record.observed_at, received_at=record.received_at,
        reading=reading, text=text if isinstance(text, str) else None,
        scenario_observed_at=context.run.observed_at(context.through_simulation_second).isoformat(),
    )
