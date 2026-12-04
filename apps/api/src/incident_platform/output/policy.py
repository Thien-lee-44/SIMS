"""Read the settings used to check an output and identify them by their contents."""

from collections.abc import Mapping
from typing import Annotated, Literal, cast

from pydantic import Field, JsonValue, ValidationError, field_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import find_json_value_problem, strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.model import PositiveInt
from incident_platform.output.full_model import FullRecord

ACCEPTANCE_POLICY_ID = "full-output-acceptance"


class ExecutionCounts(FullRecord):
    retrieval_count: StateVersion
    replan_count: StateVersion
    agent_call_count: StateVersion


class OutputValidationPolicy(FullRecord):
    policy_id: StableId
    policy_version: StableId
    max_retrievals: StateVersion
    max_replans: StateVersion
    max_agent_calls: StateVersion
    max_raw_output_chars: Annotated[int, Field(strict=True, ge=1)]


class AssessorIdentity(FullRecord):
    """Installed assessor identity and all effective non-secret settings.

    This identity pins application selection, not proof of semantic correctness.
    Count the assessor's model calls separately. The one-call runner
    uses only assessors that run without a model.
    """

    kind: Literal["in_process", "verification_role"]
    implementation_id: StableId
    implementation_version: StableId
    settings: dict[str, JsonValue]

    @field_validator("settings", mode="before")
    @classmethod
    def _settings_arrays(cls, value: object) -> object:
        # FullRecord copies arrays as tuples. Pydantic needs lists for JSON values.
        return _json_arrays(value)


def _json_arrays(value: object) -> object:
    if isinstance(value, (tuple, list)):
        return [_json_arrays(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_arrays(item) for key, item in value.items()}
    return value


class AcceptancePolicyBundle(FullRecord):
    schema_id: Literal["state_output_policy"]
    policy: OutputValidationPolicy
    assessor: AssessorIdentity
    assessor_timeout_ms: PositiveInt
    handoff_decision_requested: NonBlankText


class AcceptancePolicyError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        self.violations = violations
        super().__init__("invalid acceptance policy bundle")

    def to_dict(self) -> dict[str, object]:
        return {"violations": [v.to_dict() for v in self.violations]}


def parse_acceptance_policy(value: object) -> AcceptancePolicyBundle:
    try:
        document = copy_source_values(value)
    except SourceCopyError as exc:
        raise AcceptancePolicyError(exc.violations) from exc
    except AttributeError as exc:
        raise AcceptancePolicyError(
            (
                ContractViolation(
                    INVALID_JSON_VALUE,
                    (),
                    "policy metadata is unreadable",
                ),
            )
        ) from exc
    if not isinstance(document, Mapping):
        raise AcceptancePolicyError((ContractViolation(NOT_AN_OBJECT, (), "expected policy"),))
    problem = find_json_value_problem(document)
    if problem is not None:
        raise AcceptancePolicyError((ContractViolation(INVALID_JSON_VALUE, (), problem),))
    try:
        return AcceptancePolicyBundle.model_validate(document)
    except ValidationError as exc:
        raise AcceptancePolicyError(tuple(violations_from_pydantic(exc))) from exc


def load_acceptance_policy_json(raw: str | bytes) -> AcceptancePolicyBundle:
    return parse_acceptance_policy(strict_json_loads(raw))


def dump_acceptance_policy(value: AcceptancePolicyBundle) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_acceptance_policy(value).model_dump(mode="json"))


def acceptance_policy_hash(value: AcceptancePolicyBundle) -> str:
    """Hash the full set of rules used to check a reply."""
    return "sha256-" + hash_bytes(write_stable_json(dump_acceptance_policy(value)))
