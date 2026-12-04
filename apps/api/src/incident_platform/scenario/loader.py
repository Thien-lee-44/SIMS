"""Runner-independent reading and writing of scenario artifacts."""

from collections.abc import Mapping

from pydantic import JsonValue, ValidationError
from pydantic_core import PydanticSerializationError

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.scenario.model import SCENARIO_SCHEMA_ID, ScenarioDefinition
from incident_platform.scenario.variants import (
    SCENARIO_BASE_SCHEMA_ID,
    CaseRulesWithCopies,
    CaseRulesWithRepeats,
    ScenarioBaseArtifact,
    ScenarioWithCopyRule,
    ScenarioWithRepeatRule,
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
            schema_id, (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    return artifact


def parse_scenario(artifact: object) -> ScenarioDefinition:
    document = _require_object(artifact, SCENARIO_SCHEMA_ID)
    kind = document.get("schema_id")
    if not isinstance(kind, str) or kind != SCENARIO_SCHEMA_ID:
        raise EnvelopeError(EnvelopeErrorCode.UNKNOWN_SCHEMA_ID, schema_id=kind)
    try:
        return ScenarioDefinition.model_validate(document)
    except ValidationError as exc:
        raise ScenarioValidationError(
            SCENARIO_SCHEMA_ID, tuple(violations_from_pydantic(exc))
        ) from exc


def scenario_base_model(document: Mapping[str, object]) -> type[ScenarioBaseArtifact]:
    """Select the report copy or repeat rule before checking the full record."""
    kind = document.get("schema_id")
    if kind != SCENARIO_BASE_SCHEMA_ID:
        raise EnvelopeError(EnvelopeErrorCode.UNKNOWN_SCHEMA_ID, schema_id=kind)
    variants = document.get("variants")
    if isinstance(variants, CaseRulesWithRepeats):
        return ScenarioWithRepeatRule
    if isinstance(variants, CaseRulesWithCopies):
        return ScenarioWithCopyRule
    rule = variants.get("duplicate") if isinstance(variants, Mapping) else None
    if isinstance(rule, Mapping):
        if "inject" in rule and "redeliver" not in rule:
            return ScenarioWithCopyRule
        if "redeliver" in rule and "inject" not in rule:
            return ScenarioWithRepeatRule
    raise ScenarioValidationError(
        SCENARIO_BASE_SCHEMA_ID,
        (ContractViolation(
            "INVALID_COPY_RULE",
            ("variants", "duplicate"),
            "Choose either repeated delivery or a copy with a new report ID.",
        ),),
    )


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

    Check the fields on the object before writing. Pydantic can leave extra
    fields out of the dump and trust an existing model with unchecked changes.
    """
    if not isinstance(scenario, ScenarioDefinition):
        raise TypeError("dump_scenario needs a ScenarioDefinition")
    extra_fields = vars(scenario).keys() - ScenarioDefinition.model_fields.keys()
    extra_fields.update(scenario.model_extra or {})
    if extra_fields:
        raise ScenarioValidationError(
            SCENARIO_SCHEMA_ID,
            tuple(
                ContractViolation("extra_forbidden", (name,), "field outside the scenario")
                for name in sorted(extra_fields)
            ),
        )
    try:
        detached = scenario.model_dump(mode="python", exclude_unset=True, warnings=False)
    except (PydanticSerializationError, RecursionError) as exc:
        raise ScenarioValidationError(
            SCENARIO_SCHEMA_ID,
            (ContractViolation(INVALID_JSON_VALUE, (), "scenario cannot be serialized"),),
        ) from exc
    return parse_scenario(detached).model_dump(mode="json", exclude_unset=True)
