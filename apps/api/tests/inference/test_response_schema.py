"""Provider schema conversion never replaces the application reply validator."""

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from incident_platform.agents.source_role_response import (
    CommonRoleResponse,
    load_source_role_response,
)
from incident_platform.agents.verification_source_choices import VerificationSourceReply
from incident_platform.contracts.strict_json import DUPLICATE_JSON_KEY, InvalidJsonError
from incident_platform.inference.response_schema import response_json_schema


@pytest.mark.parametrize("second", ["Review the cited measurements.", "Operate the equipment."])
def test_duplicate_operator_decision_is_rejected_even_when_values_match(second):
    raw = ('{"payload":{"outcome":{"operator_decision_requested":"Review the cited measurements.",'
           '"operator_decision_requested":"' + second + '"}}}')
    with pytest.raises(InvalidJsonError) as rejected:
        load_source_role_response(raw)
    assert rejected.value.code == DUPLICATE_JSON_KEY


def test_provider_schema_keeps_fields_and_does_not_change_application_schema():
    original = CommonRoleResponse.model_json_schema()
    converted = response_json_schema(CommonRoleResponse)
    assert CommonRoleResponse.model_json_schema() == original
    assert converted["required"] == original["required"]
    assert set(converted["$defs"]) == set(original["$defs"])
    for name, definition in original["$defs"].items():
        if definition.get("type") == "object":
            assert converted["$defs"][name]["required"] == definition["required"]
            assert converted["$defs"][name]["additionalProperties"] is False


def test_open_object_schema_cannot_silently_enter_strict_mode():
    class OpenReply(BaseModel):
        text: str
    with pytest.raises(ValueError, match="closed, required"):
        response_json_schema(OpenReply)


def test_empty_verifier_proposals_keep_a_provider_item_schema_and_empty_contract():
    original = VerificationSourceReply.model_json_schema()
    converted = response_json_schema(VerificationSourceReply)
    proposals = converted["properties"]["proposals"]
    assert proposals["items"] == {"type": "null"}
    assert proposals["maxItems"] == 0
    assert VerificationSourceReply.model_json_schema() == original
    with pytest.raises(ValidationError):
        TypeAdapter(tuple[()]).validate_python([None])
