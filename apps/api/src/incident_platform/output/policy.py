"""Exact, content-addressed common acceptance policy (ADR 0016)."""

from collections.abc import Mapping
from hashlib import sha256
from typing import Literal, cast

import rfc8785
from pydantic import JsonValue, ValidationError, field_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import find_json_value_problem, strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.model import PositiveInt
from incident_platform.output.full_model import FullRecord
from incident_platform.output.full_validator import OutputValidationPolicy

ACCEPTANCE_POLICY_ID = "full-output-acceptance"


class AssessorIdentity(FullRecord):
    """Installed assessor identity and all effective non-secret settings.

    This identity pins application selection, not proof of semantic correctness.
    Model-backed assessors require their own inference accounting and are not part
    of the one-call runner's in-process profile.
    """

    kind: Literal["in_process", "verification_role"]
    implementation_id: StableId
    implementation_version: StableId
    settings: dict[str, JsonValue]

    @field_validator("settings", mode="before")
    @classmethod
    def _settings_arrays(cls, value: object) -> object:
        # FullRecord first preserves/checks original attributes using source_snapshot.
        # That safe snapshot represents JSON arrays as tuples; JsonValue requires lists.
        return _json_arrays(value)


def _json_arrays(value: object) -> object:
    if isinstance(value, (tuple, list)):
        return [_json_arrays(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_arrays(item) for key, item in value.items()}
    return value


class AcceptancePolicyBundle(FullRecord):
    schema_id: Literal["acceptance_policy_bundle"]
    schema_version: Literal["1.0.0"]
    validator_version: Literal["full-output-validator-r1"]
    output_schema_version: Literal["2.0.0"]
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
        document = source_snapshot(value)
    except SourceSnapshotError as exc:
        raise AcceptancePolicyError(exc.violations) from exc
    except AttributeError as exc:
        raise AcceptancePolicyError(
            (
                ContractViolation(
                    "INVALID_JSON_VALUE",
                    (),
                    "policy metadata is unreadable",
                ),
            )
        ) from exc
    if not isinstance(document, Mapping):
        raise AcceptancePolicyError((ContractViolation("NOT_AN_OBJECT", (), "expected policy"),))
    check_envelope(document, "acceptance_policy_bundle", frozenset({"1.0.0"}))
    problem = find_json_value_problem(document)
    if problem is not None:
        raise AcceptancePolicyError((ContractViolation("INVALID_JSON_VALUE", (), problem),))
    try:
        return AcceptancePolicyBundle.model_validate(document)
    except ValidationError as exc:
        raise AcceptancePolicyError(tuple(violations_from_pydantic(exc))) from exc


def load_acceptance_policy_json(raw: str | bytes) -> AcceptancePolicyBundle:
    return parse_acceptance_policy(strict_json_loads(raw))


def dump_acceptance_policy(value: AcceptancePolicyBundle) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_acceptance_policy(value).model_dump(mode="json"))


def acceptance_policy_version(value: AcceptancePolicyBundle) -> str:
    """Every effective value participates; no hash or caller ID grants authority."""
    return "sha256-" + sha256(rfc8785.dumps(dump_acceptance_policy(value))).hexdigest()
