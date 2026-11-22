"""Runner-independent reading and writing of scenario artifacts."""

from collections.abc import Mapping

from pydantic import JsonValue, ValidationError
from pydantic_core import PydanticSerializationError

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.scenario.model import (
    SCENARIO_SCHEMA_ID,
    SUPPORTED_SCENARIO_SCHEMA_VERSIONS,
    ScenarioDefinition,
)
from incident_platform.scenario.variants import (
    SCENARIO_BASE_MODELS,
    SCENARIO_BASE_SCHEMA_ID,
    SUPPORTED_SCENARIO_BASE_SCHEMA_VERSIONS,
    ScenarioBaseArtifact,
)


class ScenarioValidationError(ArtifactRejectedError):
    def __init__(self, schema_id: str, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(", ".join(v.code for v in violations))
        self.schema_id = schema_id
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": self.schema_id,
            "violations": [v.to_dict() for v in self.violations],
        }


def _require_object(artifact: object, schema_id: str) -> Mapping[str, object]:
    if not isinstance(artifact, Mapping):
        raise ScenarioValidationError(
            schema_id, (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    return artifact


def parse_scenario(artifact: object) -> ScenarioDefinition:
    document = _require_object(artifact, SCENARIO_SCHEMA_ID)
    check_envelope(document, SCENARIO_SCHEMA_ID, SUPPORTED_SCENARIO_SCHEMA_VERSIONS)
    try:
        return ScenarioDefinition.model_validate(document)
    except ValidationError as exc:
        raise ScenarioValidationError(
            SCENARIO_SCHEMA_ID, tuple(violations_from_pydantic(exc))
        ) from exc


def scenario_base_model(document: Mapping[str, object]) -> type[ScenarioBaseArtifact]:
    """Return the model for an exact admitted scenario-base envelope."""
    version = check_envelope(
        document, SCENARIO_BASE_SCHEMA_ID, SUPPORTED_SCENARIO_BASE_SCHEMA_VERSIONS
    )
    return SCENARIO_BASE_MODELS[version]


def parse_scenario_base(artifact: object) -> ScenarioBaseArtifact:
    document = _require_object(artifact, SCENARIO_BASE_SCHEMA_ID)
    model = scenario_base_model(document)
    try:
        return model.model_validate(document)
    except ValidationError as exc:
        raise ScenarioValidationError(
            SCENARIO_BASE_SCHEMA_ID, tuple(violations_from_pydantic(exc))
        ) from exc


def load_scenario_json(raw: str | bytes) -> ScenarioDefinition:
    return parse_scenario(strict_json_loads(raw))


def load_scenario_base_json(raw: str | bytes) -> ScenarioBaseArtifact:
    return parse_scenario_base(strict_json_loads(raw))


def dump_scenario(scenario: ScenarioDefinition) -> dict[str, JsonValue]:
    """JSON-ready form that keeps absent optional fields absent.

    The instance is validated again from a detached Python-mode dump first:
    `model_copy(update=...)` and `model_construct()` skip validation and
    `model_validate()` trusts an existing instance, so the writer must not emit an
    artifact that the reader would reject (e.g. an empty timeline).
    """
    if not isinstance(scenario, ScenarioDefinition):
        raise TypeError("dump_scenario needs a ScenarioDefinition")
    try:
        detached = scenario.model_dump(mode="python", exclude_unset=True, warnings=False)
    except (PydanticSerializationError, RecursionError) as exc:
        raise ScenarioValidationError(
            SCENARIO_SCHEMA_ID,
            (ContractViolation("INVALID_JSON_VALUE", (), "scenario cannot be serialized"),),
        ) from exc
    return parse_scenario(detached).model_dump(mode="json", exclude_unset=True)
