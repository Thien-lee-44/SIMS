"""Original common tool-loop accounting; fresh archive checks never enter these totals."""

from incident_platform.experiments.common_execution_record import CommonExecutionRecord
from incident_platform.experiments.records import CostMeasurement, RunUsage
from incident_platform.inference.model import Measurement


def common_usage(record: CommonExecutionRecord) -> RunUsage:
    complete = len(record.calls) == len(record.requests)

    def total(field: str) -> Measurement:
        values = [getattr(call.usage, field) for call in record.calls]
        if not complete or any(value.value is None for value in values):
            return Measurement.unavailable("one-or-more-call-measurements-unavailable")
        return Measurement.reported(sum(value.value for value in values))

    return RunUsage(
        agent_calls=Measurement.reported(len(record.requests)),
        llm_calls=(Measurement.reported(sum(c.adapter_invoked for c in record.calls)) if complete
                   else Measurement.unavailable("one-or-more-call-results-unavailable")),
        tool_calls=Measurement.reported(len(record.tools)),
        retrieval_calls=Measurement.reported(sum(t.handler_invoked for t in record.tools)),
        input_tokens=total("input_tokens"), output_tokens=total("output_tokens"),
        provider_latency_ms=total("provider_latency_ms"),
        provider_cost=CostMeasurement.unavailable("the inference port reports no provider cost"),
    )


def total_common_usage(values: tuple[RunUsage, ...]) -> RunUsage:
    def total(field: str) -> Measurement:
        items = [getattr(value, field) for value in values]
        if any(item.value is None for item in items):
            return Measurement.unavailable("one-or-more-attempt-measurements-unavailable")
        return Measurement.reported(sum(item.value for item in items))

    return RunUsage(agent_calls=total("agent_calls"), llm_calls=total("llm_calls"),
        tool_calls=total("tool_calls"), retrieval_calls=total("retrieval_calls"),
        input_tokens=total("input_tokens"), output_tokens=total("output_tokens"),
        provider_latency_ms=total("provider_latency_ms"),
        provider_cost=CostMeasurement.unavailable("the inference port reports no provider cost"))
