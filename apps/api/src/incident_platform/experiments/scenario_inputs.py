"""Revalidate an installed scenario base at the experiment trust boundary."""

from incident_platform.experiments._validation import _metadata, detached_model
from incident_platform.scenario.loader import parse_scenario_base, scenario_base_model
from incident_platform.scenario.variants import SCENARIO_BASE_SCHEMA_ID, ScenarioBaseArtifact


def snapshot_scenario_base(base: ScenarioBaseArtifact) -> ScenarioBaseArtifact:
    """Detach without losing absent fields or hiding unexpected runtime data."""
    _metadata(base, (), SCENARIO_BASE_SCHEMA_ID)
    expected = scenario_base_model(vars(base))
    return parse_scenario_base(detached_model(base, SCENARIO_BASE_SCHEMA_ID, expected))
