"""Read and check saved traces from campaign runs."""

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.tracing.model import CampaignTrace


def load_observed_trace(raw: str | bytes) -> CampaignTrace:
    return CampaignTrace.model_validate(strict_json_loads(raw))
