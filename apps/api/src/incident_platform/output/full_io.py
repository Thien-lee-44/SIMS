"""Exact full-output2 reading/export, separate from legacy pilot entry points."""

from collections.abc import Mapping
from typing import cast

from pydantic import BaseModel, JsonValue, ValidationError

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import find_json_value_problem, strict_json_loads
from incident_platform.output.full_model import FULL_OUTPUT_SCHEMA_VERSION, FullStructuredOutput
from incident_platform.output.loader import StructuredOutputValidationError


def parse_full_output(value: object) -> FullStructuredOutput:
    return parse_exact_output(value, FullStructuredOutput, FULL_OUTPUT_SCHEMA_VERSION)


def parse_exact_output[T: BaseModel](value: object, model: type[T], version: str) -> T:
    try:
        document = source_snapshot(value)
    except SourceSnapshotError as exc:
        raise StructuredOutputValidationError(exc.violations) from exc
    except AttributeError as exc:
        raise StructuredOutputValidationError(
            (ContractViolation("INVALID_JSON_VALUE", (), "source metadata is unreadable"),)
        ) from exc
    if not isinstance(document, Mapping):
        raise StructuredOutputValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a full output object"),)
        )
    check_envelope(document, "structured_output", frozenset({version}))
    problem = find_json_value_problem(document)
    if problem is not None:
        raise StructuredOutputValidationError(
            (ContractViolation("INVALID_JSON_VALUE", (), problem),)
        )
    try:
        return model.model_validate(document)
    except ValidationError as exc:
        raise StructuredOutputValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_full_output_json(raw: str | bytes) -> FullStructuredOutput:
    return parse_full_output(strict_json_loads(raw))


def dump_full_output(output: FullStructuredOutput) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_full_output(output).model_dump(mode="json"))
