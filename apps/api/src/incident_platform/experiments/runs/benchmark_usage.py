"""Actual original physical invocation measurements, including the verifier tail."""

from collections.abc import Iterable

from incident_platform.experiments.runs.verified_tool_run import BenchmarkExecutionRecord
from incident_platform.experiments.storage.run_records import CostMeasurement, RunUsage
from incident_platform.inference.model import CALL_MEASUREMENTS_MISSING, CALL_RESULTS_MISSING, Measurement


def _sum_measurements(measurements: Iterable[Measurement], *, complete: bool) -> Measurement:
    unavailable = CALL_MEASUREMENTS_MISSING
    if not complete:
        return Measurement.unavailable(unavailable)

    total = 0
    for measurement in measurements:
        if measurement.value is None:
            return Measurement.unavailable(unavailable)
        total += measurement.value
    return Measurement.reported(total)


def benchmark_usage(execution: BenchmarkExecutionRecord) -> RunUsage:
    complete = all(item.result is not None for item in execution.call_prefix)
    calls = execution.calls
    return RunUsage(
        agent_calls=Measurement.reported(len(execution.requests)),
        llm_calls=(
            Measurement.reported(sum(call.adapter_invoked for call in calls))
            if complete
            else Measurement.unavailable(CALL_RESULTS_MISSING)
        ),
        tool_calls=Measurement.reported(len(execution.tools)),
        retrieval_calls=Measurement.reported(sum(tool.handler_invoked for tool in execution.tools)),
        input_tokens=_sum_measurements(
            (call.usage.input_tokens for call in calls), complete=complete
        ),
        output_tokens=_sum_measurements(
            (call.usage.output_tokens for call in calls), complete=complete
        ),
        provider_latency_ms=_sum_measurements(
            (call.usage.provider_latency_ms for call in calls), complete=complete
        ),
        provider_cost=CostMeasurement.unavailable("the inference port reports no provider cost"),
    )
