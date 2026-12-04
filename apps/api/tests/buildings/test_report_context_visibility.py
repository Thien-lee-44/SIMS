from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from incident_platform.buildings.reports.incident_context import require_report_reading
from incident_platform.buildings.simulation.collect_readings import ReportDeliveryNotReady
from incident_platform.buildings.simulation.observations import ReadingKind


def sample():
    record = SimpleNamespace(
        received_at="2026-01-01T00:00:02Z", observed_at="2026-01-01T00:00:01Z",
        modality="sensor", entity_refs=("sensor",),
        payload={"signal": "airflow", "value": 0.2, "unit": "kg/s"},
    )
    item = SimpleNamespace(
        received_at=record.observed_at,
        reading=SimpleNamespace(entity_id="sensor", kind=ReadingKind.AIRFLOW, value=0.2, unit="kg/s"),
    )
    return record, item


def test_same_value_from_previous_frame_cannot_become_report_context():
    record, item = sample()
    item.received_at = "2026-01-01T00:00:00Z"
    with pytest.raises(ReportDeliveryNotReady, match="physical reading"):
        require_report_reading(record, (item,), datetime(2026, 1, 1, 0, 0, 3, tzinfo=UTC))
    item.received_at = record.observed_at
    require_report_reading(record, (item,), datetime(2026, 1, 1, 0, 0, 3, tzinfo=UTC))


def test_clock_skew_waits_without_making_the_cutoff_include_future_data():
    record, item = sample()
    with pytest.raises(ReportDeliveryNotReady, match="clock"):
        require_report_reading(record, (item,), datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC))
    require_report_reading(record, (item,), datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC))


@pytest.mark.parametrize("field,value", [("entity_id", "other_sensor"), ("value", 0.3), ("unit", "m3/s")])
def test_context_requires_the_same_physical_measurement(field, value):
    record, item = sample()
    setattr(item.reading, field, value)
    with pytest.raises(ReportDeliveryNotReady, match="physical reading"):
        require_report_reading(record, (item,), datetime(2026, 1, 1, 0, 0, 3, tzinfo=UTC))
