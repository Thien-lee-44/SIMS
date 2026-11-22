"""Progress derives from already retained attempts, without provider or archive I/O."""

from types import SimpleNamespace
from typing import cast

import pytest

from incident_platform.experiments.observed_campaign_checkpoint import ObservedCheckpoint
from incident_platform.experiments.observed_campaign_runner import (
    ObservedCampaignProgress,
    OwnedObservedCampaignProducer,
)
from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt
from incident_platform.experiments.observed_native_records import ObservedNativePlan


def _producer(events: list[ObservedCampaignProgress]) -> OwnedObservedCampaignProducer:
    producer = OwnedObservedCampaignProducer.__new__(OwnedObservedCampaignProducer)
    producer.progress = events.append
    producer.plan = cast(ObservedNativePlan, SimpleNamespace(configs=(
        SimpleNamespace(config_id="one", configuration="B1", dt_condition="on"),
        SimpleNamespace(config_id="two", configuration="B2", dt_condition="on"),
        SimpleNamespace(config_id="four", configuration="B4", dt_condition="on"),
    )))
    return producer


@pytest.mark.parametrize(
    ("raw_provider_code", "visible_code"),
    [("openai-rate-limit", "openai-rate-limit"), ("secret-sentinel", None)],
)
def test_retained_progress_counts_distinct_phase_cells_and_only_known_codes(
    raw_provider_code: str,
    visible_code: str | None,
) -> None:
    events: list[ObservedCampaignProgress] = []
    producer = _producer(events)
    record = SimpleNamespace(
        config_id="one", configuration="B1", scenario_instance_id="case-one",
        execution_status="failed", failure_class="provider_error",
        usage=SimpleNamespace(llm_calls=SimpleNamespace(value=2)),
    )
    attempt = cast(ObservedNativeAttempt, SimpleNamespace(
        record=record,
        calls=(SimpleNamespace(result=SimpleNamespace(
            error=SimpleNamespace(provider_code=raw_provider_code),
        )),),
    ))
    producer.head = cast(ObservedCheckpoint, SimpleNamespace(verified=SimpleNamespace(
        attempts=(attempt, attempt, SimpleNamespace(record=SimpleNamespace(config_id="four"))),
    )))
    producer._progress("start", "B1-B3")
    producer._retained_progress(attempt)
    assert events == [
        ObservedCampaignProgress(
            kind="start", phase="B1-B3", condition="on", retained_cells=1, planned_cells=2,
        ),
        ObservedCampaignProgress(
            kind="attempt-complete", phase="B1-B3", condition="on", retained_cells=1,
            planned_cells=2, baseline="B1", case_id="case-one", status="failed",
            failure_class="provider_error", model_calls=2, provider_code=visible_code,
        ),
    ]


def test_closed_progress_stream_does_not_interrupt_runner() -> None:
    def closed(_event: ObservedCampaignProgress) -> None:
        raise BrokenPipeError

    producer = _producer([])
    producer.head = None
    producer.progress = closed
    producer._progress("start", "B1-B3")
