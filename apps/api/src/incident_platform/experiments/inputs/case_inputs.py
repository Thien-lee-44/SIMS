"""Check the installed scenario before using it in an experiment."""

from incident_platform.experiments.inputs.check_records import _metadata, copy_model_fields
from incident_platform.scenario.loader import parse_scenario_base, scenario_base_model
from incident_platform.scenario.variants import SCENARIO_BASE_SCHEMA_ID, ScenarioBaseArtifact


def copy_scenario_base(base: ScenarioBaseArtifact) -> ScenarioBaseArtifact:
    """Detach without losing absent fields or hiding unexpected runtime data."""
    _metadata(base, (), SCENARIO_BASE_SCHEMA_ID)
    expected = scenario_base_model(vars(base))
    return parse_scenario_base(copy_model_fields(base, SCENARIO_BASE_SCHEMA_ID, expected))
