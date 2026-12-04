"""Check plan reading and safe error messages during retries."""

import pytest
from pydantic import BaseModel, ValidationError

from incident_platform.agents.role_ids import ROLE_EVIDENCE_CHECKING
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.incident_reply import INFORMATION_REQUIRED
from incident_platform.experiments.runs.plan_errors import (
    planning_parse_rejection,
    planning_rejection,
    read_saved_plan_error,
    stored_planning_rejection,
)
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.model import ReplyOutcome
from incident_platform.output.output_with_source_findings import parse_observed_output
from incident_platform.sop.raw_evaluation import SopCheckHashFields, SopCheckKind


def test_planning_rejection_classifies_only_fixed_reason_and_path_tokens() -> None:
    cases = (
        ('{"bad-private-key":', "json_syntax", []),
        ('{"schema_id":"secret-but-valid-id","schema_version":"unexpected_format"}',
         "schema_discriminator", ["schema_id"]),
        ('{"schema_id":"output_with_source_findings"}',
         "schema_missing_field", ["run_id"]),
        ('{"schema_id":"output_with_source_findings","run_id":42}',
         "schema_wrong_type", ["run_id"]),
    )
    for raw, reason, path in cases:
        with pytest.raises(ArtifactRejectedError) as caught:
            parse_observed_output(raw)
        info = planning_parse_rejection(caught.value)
        assert info == {"reason": reason, "path": path}
        assert read_saved_plan_error(info) == info

    extra = StructuredOutputValidationError((
        ContractViolation("extra_forbidden", ("assessment", 8, "private-user-id"), "secret text"),
    ))
    assert planning_parse_rejection(extra) == {
        "reason": "schema_extra_field", "path": ["assessment", "<index>", "<field>"],
    }
    assert planning_rejection("basis_identity_mismatch", ("basis",)) == {
        "reason": "basis_identity_mismatch", "path": ["basis"],
    }
    assert read_saved_plan_error({"reason": "schema_extra_field", "path": ["secret-name"]}) is None


def test_finish_planning_rejection_exposes_only_fixed_children_and_handoff_codes() -> None:
    class Envelope(BaseModel):
        outcome: ReplyOutcome

    cases = (
        ("human_handoff", "synthetic reason", None, "handoff_decision_missing",
         "operator_decision_requested"),
        (INFORMATION_REQUIRED, "synthetic reason", "synthetic question",
         "handoff_decision_unexpected", "operator_decision_requested"),
        (INFORMATION_REQUIRED, " ", None, "schema_constraint", "reason"),
        ("private-arbitrary-status", "synthetic reason", None, "schema_discriminator", "status"),
    )
    for status, reason, question, expected, child in cases:
        with pytest.raises(ValidationError) as caught:
            Envelope.model_validate({"outcome": {
                "status": status, "reason": reason, "operator_decision_requested": question,
            }})
        wrapped = StructuredOutputValidationError(tuple(violations_from_pydantic(caught.value)))
        detail = planning_parse_rejection(wrapped)
        assert detail == {"reason": expected, "path": ["outcome", child]}
        assert read_saved_plan_error(stored_planning_rejection(detail)) == detail

    assert planning_rejection("schema_extra_field", ("outcome", "not-a-schema-key"))["path"] == [
        "outcome", "<field>",
    ]
    assert read_saved_plan_error({"reason": "schema_constraint", "path": ["assessment", "reason"]}) is None



def test_source_finding_error_names_the_field_without_its_value() -> None:
    from incident_platform.output.output_with_source_findings import ObservedUnresolvedFinding

    class Envelope(BaseModel):
        source_findings: tuple[ObservedUnresolvedFinding, ...]

    for tag in (SopCheckKind.EVIDENCE_LOCATION, SopCheckKind.STATE_LOCATION):
        for leaf in ("artifact_sha256", "evaluation_id"):
            evaluation = {
                "schema_id": tag, "evaluation_id": "eval-one",
                "artifact_sha256": "a" * 64, "hash_algorithm": "sha-256",
                "json_format": "rfc8785", "hash_fields": SopCheckHashFields.DOCUMENT,
                leaf: "private invalid value",
            }
            with pytest.raises(ValidationError) as caught:
                Envelope.model_validate({"source_findings": [{"evaluation": evaluation}]})
            wrapped = StructuredOutputValidationError(tuple(violations_from_pydantic(caught.value)))
            detail = planning_parse_rejection(wrapped)
            assert detail == {
                "reason": "string_pattern_mismatch",
                "path": ["source_findings", "<index>", "evaluation", tag, leaf],
            }
            assert read_saved_plan_error(stored_planning_rejection(detail)) == detail

    assert planning_rejection("string_pattern_mismatch", (
        "assessment", 0, "evaluation", "sop_evaluation", "artifact_sha256",
    )) == {
        "reason": "schema_constraint",
        "path": ["assessment", "<index>", "evaluation", "<field>", "<field>"],
    }
    assert read_saved_plan_error({
        "reason": "string_pattern_mismatch", "path": ["assessment", "<field>"],
    }) is None


def test_named_role_decoder_keeps_declared_output_error_and_scoped_role_error() -> None:
    from test_run_output_source_checks import setup

    from incident_platform.experiments.runs.run_case import (
        _CaseRunFailure,
        _decode_named_role_completion,
    )
    from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
    from incident_platform.persistence.roles.source_role_records import ObservedRoleResponse

    with pytest.raises(_CaseRunFailure) as caught:
        _decode_named_role_completion(
            '{"schema_id":"output_with_source_findings","run_id":42}', "planning",
        )
    assert caught.value.planning_details == {"reason": "schema_wrong_type", "path": ["run_id"]}

    wire, context, _, _ = setup(raw=False)
    valid = ObservedStructuredOutput.model_validate(wire)
    assert _decode_named_role_completion(valid.model_dump_json(), "planning") == (valid, None)
    role = ObservedRoleResponse(
        schema_id="source_run_role_reply", role_id=ROLE_EVIDENCE_CHECKING,
        role_profile="check_sources", basis=context.basis.state,
        reason="synthetic", proposals=(), output=None, claim_checks=(),
    )
    assert _decode_named_role_completion(role.model_dump_json(), ROLE_EVIDENCE_CHECKING) == (None, role)
    invalid = role.model_copy(update={"role_profile": "private-model-value"})
    with pytest.raises(_CaseRunFailure) as caught:
        _decode_named_role_completion(invalid.model_dump_json(), ROLE_EVIDENCE_CHECKING)
    detail = caught.value.planning_details
    assert detail == {"reason": "schema_discriminator", "path": ["role_response", "role_profile"]}
    assert read_saved_plan_error(stored_planning_rejection(detail)) == detail
