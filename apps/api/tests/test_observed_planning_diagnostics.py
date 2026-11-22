"""Exercise actual planning decoding and prove retry/report diagnostics stay redacted."""

import pytest
from pydantic import BaseModel, ValidationError

from incident_platform.contracts.errors import ArtifactRejectedError, ContractViolation, violations_from_pydantic
from incident_platform.experiments.observed_planning_diagnostics import (
    planning_parse_rejection,
    planning_rejection,
    retained_planning_rejection,
    stored_planning_rejection,
)
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.model import TerminalOutcome
from incident_platform.output.observed_model import parse_observed_output


def test_planning_rejection_classifies_only_fixed_reason_and_path_tokens() -> None:
    cases = (
        ('{"bad-private-key":', "json_syntax", []),
        ('{"schema_id":"secret-but-valid-id","schema_version":"4.0.0"}',
         "schema_discriminator", ["schema_id"]),
        ('{"schema_id":"structured_output","schema_version":"4.0.0"}',
         "schema_missing_field", ["run_id"]),
        ('{"schema_id":"structured_output","schema_version":"4.0.0","run_id":42}',
         "schema_wrong_type", ["run_id"]),
    )
    for raw, reason, path in cases:
        with pytest.raises(ArtifactRejectedError) as caught:
            parse_observed_output(raw)
        info = planning_parse_rejection(caught.value)
        assert info == {"reason": reason, "path": path}
        assert retained_planning_rejection(info) == info

    extra = StructuredOutputValidationError((
        ContractViolation("extra_forbidden", ("assessment", 8, "private-user-id"), "secret text"),
    ))
    assert planning_parse_rejection(extra) == {
        "reason": "schema_extra_field", "path": ["assessment", "<index>", "<field>"],
    }
    assert planning_rejection("basis_identity_mismatch", ("basis",)) == {
        "reason": "basis_identity_mismatch", "path": ["basis"],
    }
    assert retained_planning_rejection({"reason": "schema_extra_field", "path": ["secret-name"]}) is None


def test_terminal_planning_rejection_exposes_only_fixed_children_and_handoff_codes() -> None:
    class Envelope(BaseModel):
        terminal: TerminalOutcome

    cases = (
        ("human_handoff", "synthetic reason", None, "terminal_handoff_decision_missing",
         "operator_decision_requested"),
        ("information_required", "synthetic reason", "synthetic question",
         "terminal_handoff_decision_unexpected", "operator_decision_requested"),
        ("information_required", " ", None, "schema_constraint", "reason"),
        ("private-arbitrary-status", "synthetic reason", None, "schema_discriminator", "status"),
    )
    for status, reason, question, expected, child in cases:
        with pytest.raises(ValidationError) as caught:
            Envelope.model_validate({"terminal": {
                "status": status, "reason": reason, "operator_decision_requested": question,
            }})
        wrapped = StructuredOutputValidationError(tuple(violations_from_pydantic(caught.value)))
        detail = planning_parse_rejection(wrapped)
        assert detail == {"reason": expected, "path": ["terminal", child]}
        assert retained_planning_rejection(stored_planning_rejection(detail)) == detail

    assert planning_rejection("schema_extra_field", ("terminal", "not-a-schema-key"))["path"] == [
        "terminal", "<field>",
    ]
    assert retained_planning_rejection({"reason": "schema_constraint", "path": ["assessment", "reason"]}) is None



def test_source_finding_evaluation_pattern_diagnostic_is_scoped_and_value_free() -> None:
    from incident_platform.output.observed_model import ObservedUnresolvedFinding

    class Envelope(BaseModel):
        source_findings: tuple[ObservedUnresolvedFinding, ...]

    for tag, projection in (
        ("raw_sop_evaluation", "raw-sop-evaluation-document-r2"),
        ("sop_evaluation", "sop-evaluation-document-r2"),
    ):
        for leaf in ("artifact_sha256", "evaluation_id"):
            evaluation = {
                "schema_id": tag, "schema_version": "2.0.0", "evaluation_id": "eval-one",
                "artifact_sha256": "a" * 64, "hash_algorithm": "sha-256",
                "canonicalization_id": "plan04-jcs-rfc8785-v1", "projection_id": projection,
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
            assert retained_planning_rejection(stored_planning_rejection(detail)) == detail

    assert planning_rejection("string_pattern_mismatch", (
        "assessment", 0, "evaluation", "sop_evaluation", "artifact_sha256",
    )) == {
        "reason": "schema_constraint",
        "path": ["assessment", "<index>", "evaluation", "<field>", "<field>"],
    }
    assert retained_planning_rejection({
        "reason": "string_pattern_mismatch", "path": ["assessment", "<field>"],
    }) is None


def test_named_role_decoder_keeps_declared_output_error_and_scoped_role_error() -> None:
    from test_observed_output import setup

    from incident_platform.experiments.observed_attempt_runner import (
        _AttemptFailure,
        _decode_named_role_completion,
    )
    from incident_platform.output.observed_model import ObservedStructuredOutput
    from incident_platform.persistence.observed_role_records import ObservedRoleResponse

    with pytest.raises(_AttemptFailure) as caught:
        _decode_named_role_completion(
            '{"schema_id":"structured_output","schema_version":"4.0.0","run_id":42}', "planning",
        )
    assert caught.value.planning_details == {"reason": "schema_wrong_type", "path": ["run_id"]}

    wire, context, _, _ = setup(raw=False)
    valid = ObservedStructuredOutput.model_validate(wire)
    assert _decode_named_role_completion(valid.model_dump_json(), "planning") == (valid, None)
    role = ObservedRoleResponse(
        schema_id="role_response", schema_version="3.0.0", role_id="evidence_checking",
        role_version="observed-output4-roles-r1", basis=context.basis.state,
        reason="synthetic", proposals=(), output=None, judgments=(),
    )
    assert _decode_named_role_completion(role.model_dump_json(), "evidence_checking") == (None, role)
    invalid = role.model_copy(update={"role_version": "private-model-value"})
    with pytest.raises(_AttemptFailure) as caught:
        _decode_named_role_completion(invalid.model_dump_json(), "evidence_checking")
    detail = caught.value.planning_details
    assert detail == {"reason": "schema_discriminator", "path": ["role_response", "role_version"]}
    assert retained_planning_rejection(stored_planning_rejection(detail)) == detail
