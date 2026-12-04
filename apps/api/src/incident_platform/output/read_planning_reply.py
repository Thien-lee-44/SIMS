"""Read the model reply using the input type and role of the original request."""

from incident_platform.inference.model import InferenceRequest
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.output.raw_finding_labels import parse_raw_planning_output
from incident_platform.output.sop_reply_labels import parse_run_plan_reply


def parse_observed_planning_wire(text: str | dict[str, object], request: InferenceRequest) -> ObservedStructuredOutput:
    if isinstance(text, str) and request.context.role is None and request.context.state_version is None:
        return parse_raw_planning_output(text, request)
    return parse_run_plan_reply(text, request)
