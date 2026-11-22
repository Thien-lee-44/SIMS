"""Dispatch exact planning wire carrier by original owned request role and basis."""

from incident_platform.inference.model import InferenceRequest
from incident_platform.output.observed_model import ObservedStructuredOutput
from incident_platform.output.observed_raw_finding_handles import parse_raw_planning_output
from incident_platform.output.observed_sop_handles import parse_owned_planning_output


def parse_observed_planning_wire(text: str | dict, request: InferenceRequest) -> ObservedStructuredOutput:
    if isinstance(text, str) and request.context.role is None and request.context.state_version is None:
        return parse_raw_planning_output(text, request)
    return parse_owned_planning_output(text, request)
