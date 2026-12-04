from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from incident_platform.buildings.reports.saved_reports import saved_report_view
from incident_platform.buildings.simulation.observations import ReadingKind


def report_context():
    observed = "2026-01-01T00:00:00.000000Z"
    received = "2026-01-01T00:00:01.000000Z"
    reading = SimpleNamespace(entity_id="room_sensor", point="room_temperature",
                              kind=ReadingKind.TEMPERATURE, value=298.0, unit="K")
    record = SimpleNamespace(evidence_id="report_1", entity_refs=("room_sensor",),
                             modality="sensor", observed_at=observed, received_at=received,
                             processing_steps=(SimpleNamespace(operation="read_simulation_signal"),),
                             payload={"signal": "temperature", "value": 298.0, "unit": "K"})
    context = SimpleNamespace(run=SimpleNamespace(observed_at=lambda seconds: datetime(2024, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)),
                              report_received_at=received, through_simulation_second=600,
                              latest=(SimpleNamespace(reading=reading, simulation_second=600,
                                                      received_at=observed),))
    return record, context


def test_saved_card_preserves_original_reading_and_times():
    record, context = report_context()
    view = saved_report_view(record, context)
    assert view.scenario_observed_at == "2024-01-01T00:10:00.000000Z"
    assert view.reading.point == "room_temperature"
    assert view.reading.value == 298.0
    assert view.simulation_second == 600
    assert (view.observed_at, view.received_at) == (record.observed_at, record.received_at)
    assert (view.source, view.origin) == ("sensor", "simulation")


@pytest.mark.parametrize("field,value", [
    ("simulation_second", 900), ("received_at", "2026-01-01T00:00:02Z"),
])
def test_saved_card_rejects_a_different_time(field, value):
    record, context = report_context()
    setattr(context.latest[0], field, value)
    with pytest.raises(ValueError, match="matching physical reading"):
        saved_report_view(record, context)


def test_saved_card_rejects_a_different_measurement():
    record, context = report_context()
    context.latest[0].reading.value = 299.0
    with pytest.raises(ValueError, match="matching physical reading"):
        saved_report_view(record, context)


def test_saved_person_report_keeps_its_origin():
    record, context = report_context()
    record.modality = "field_report"
    record.processing_steps = (SimpleNamespace(operation="read_operator_report"),)
    record.payload = {"text": "The room feels warm."}
    view = saved_report_view(record, context)
    assert view.source == "operator_report" and view.origin == "operator"
    assert view.reading is None and view.text == "The room feels warm."

def test_saved_operator_comparison_keeps_text_and_primary_map_room():
    record, context = report_context()
    record.modality = "field_report"
    record.entity_refs = ("office", "training")
    record.processing_steps = (SimpleNamespace(operation="read_operator_report"),)
    record.payload = {"text": "Compare office and training measurements."}
    view = saved_report_view(record, context)
    assert view.entity_id == "office" and view.origin == "operator"
    assert view.text == record.payload["text"] and view.reading is None
    record.modality = "sensor"
    record.processing_steps = (SimpleNamespace(operation="read_simulation_signal"),)
    with pytest.raises(ValueError, match="one object"):
        saved_report_view(record, context)
