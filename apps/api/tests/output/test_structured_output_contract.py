"""Check how the reply reader validates fields and rejects invalid results."""

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.contracts.errors import (
    BLANK_TEXT,
    DUPLICATE_SET_ELEMENT,
    INCIDENT_ID_MISMATCH,
    INVALID_UNICODE,
    NOT_AN_OBJECT,
    RUN_ID_MISMATCH,
)
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, INFORMATION_REQUIRED
from incident_platform.contracts.reply_check_codes import (
    DECISION_OUTCOME_MISMATCH,
    DUPLICATE_COMPONENT_ID,
    MISSING_HANDOFF_DECISION_REQUEST,
    MISSING_MANDATORY_INFORMATION,
    MISSING_PROPOSED_ACTION,
    MISSING_REPLY_OUTCOME,
    UNDELIVERED_EVIDENCE_REFERENCE,
    UNEXPECTED_HANDOFF_DECISION_REQUEST,
)
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    INVALID_JSON,
    NON_FINITE_NUMBER,
    InvalidJsonError,
)
from incident_platform.output import (
    InvalidOutputContextError,
    OutputContext,
    OutputValidationResult,
    StructuredOutput,
    StructuredOutputValidationError,
    dump_structured_output,
    load_structured_output_json,
    parse_structured_output,
    validate_structured_output,
)
from incident_platform.output.model import STATUS_FOR_RECOMMENDED_DECISION
from incident_platform.output.validator import INVALID_OUTPUT_FAILURE_CLASS

OUTPUT_EXAMPLES = Path(__file__).parents[1] / "test_data" / "structured_output"
EXAMPLE_NAMES = ("final_recommendation", INFORMATION_REQUIRED, "human_handoff")
CONTEXT = OutputContext(
    run_id="check_smoke_reports",
    incident_id="smoke_in_supply_room",
    state_version=None,
    delivered_evidence_ids=frozenset({"staff_smoke_report", "heat_sensor_alert"}),
    max_raw_output_chars=None,
)
DELETE = object()
Path_ = tuple[str | int, ...]


def load_output_example(name: str) -> dict[str, object]:
    loaded: dict[str, object] = json.loads((OUTPUT_EXAMPLES / f"{name}.json").read_text("utf-8"))
    return loaded


def changed(name: str, path: Path_, value: object) -> dict[str, object]:
    """The named output example with one value replaced, or removed when value is DELETE."""
    document = copy.deepcopy(load_output_example(name))
    parent: object = document
    for key in path[:-1]:
        parent = parent[key]  # type: ignore[index]  # navigating test JSON
    if value is DELETE:
        del parent[path[-1]]  # type: ignore[attr-defined]  # dict or list
    elif isinstance(parent, list) and path[-1] == len(parent):
        parent.append(value)
    else:
        parent[path[-1]] = value  # type: ignore[index]  # dict or list
    return document


def found(result: OutputValidationResult) -> list[tuple[str, Path_]]:
    return [(violation.code, violation.loc) for violation in result.violations]


# --- valid test data --------------------------------------------------------------


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_valid_output_examples_keep_their_fields_when_saved_and_loaded(name: str) -> None:
    document = load_output_example(name)

    result = validate_structured_output(document, CONTEXT)

    assert result.is_valid and result.violations == ()
    assert result.failure_class is None
    assert result.output is not None
    assert dump_structured_output(result.output) == document
    assert STATUS_FOR_RECOMMENDED_DECISION[result.output.recommended_decision] == (
        result.output.outcome.status
    )


@pytest.mark.parametrize(
    ("name", "path", "value"),
    [
        ("final_recommendation", ("assessment", "claims", 0, "evidence_refs"), []),
        ("final_recommendation", ("proposed_actions", 0, "sop_refs"), []),
        ("final_recommendation", ("proposed_actions", 0, "digital_twin_refs"), []),
        ("final_recommendation", ("proposed_actions", 0, "digital_twin_refs", 0, "entity_ids"), []),
        (
            "final_recommendation",
            ("assessment", "claims", 1),
            {"claim_id": "heat_reported", "statement": "Second claim.", "evidence_refs": []},
        ),
        ("human_handoff", ("unresolved_conflicts", 0, "propositions", 2), "Example proposition C."),
        ("human_handoff", ("unresolved_conflicts",), []),
        (
            "human_handoff",
            ("proposed_actions",),
            [{
                "action_id": "ask_for_room_check",
                "description": "Interim action.",
                "evidence_refs": [],
                "sop_refs": [],
                "digital_twin_refs": [],
            }],
        ),
        (
            INFORMATION_REQUIRED,
            ("unresolved_conflicts",),
            [{"conflict_id": "c-1", "propositions": ["A.", "B."], "evidence_refs": []}],
        ),
        ("final_recommendation", ("assessment", "summary"), " Kept as written. "),
    ],
    ids=[
        "claim-without-citation",
        "action-without-sop-ref",
        "action-without-dt-ref",
        "dt-ref-without-entities",
        "two-claims",
        "three-propositions",
        "handoff-without-unresolved-items",
        "handoff-with-interim-action",
        "information-request-with-conflict",
        "text-not-trimmed",
    ],
)
def test_output_validator_accepts_supported_field_values(name: str, path: Path_, value: object) -> None:
    result = validate_structured_output(changed(name, path, value), CONTEXT)

    assert result.is_valid, found(result)


def test_state_version_is_accepted_when_the_run_has_that_state() -> None:
    context = CONTEXT.model_copy(update={"state_version": 3})

    result = validate_structured_output(
        changed("final_recommendation", ("state_version",), 3), context
    )

    assert result.is_valid
    assert result.output is not None and result.output.state_version == 3


# --- invalid test data, one per field rule ------------------------------------------

ACTION = ("proposed_actions", 0)
CLAIM = ("assessment", "claims", 0)
CONFLICT = ("unresolved_conflicts", 0)
MISSING = ("mandatory_missing_information", 0)

INVALID_FIELD_CASES: list[tuple[str, str, Path_, object, str, Path_]] = [
    # envelope
    ("schema-id", "final_recommendation", ("schema_id",), "other_output", "literal_error",
     ("schema_id",)),
    ("missing-report-kind", "final_recommendation", ("schema_id",), DELETE,
     "missing", ("schema_id",)),
    ("unexpected-version-field", "final_recommendation", ("schema_version",), "unexpected_format",
     "extra_forbidden", ("schema_version",)),
    # identity
    ("run-id-missing", "final_recommendation", ("run_id",), DELETE, "missing", ("run_id",)),
    ("run-id-pattern", "final_recommendation", ("run_id",), "run 1", "string_pattern_mismatch",
     ("run_id",)),
    ("incident-id-type", "final_recommendation", ("incident_id",), 7, "string_type",
     ("incident_id",)),
    ("state-version-missing", "final_recommendation", ("state_version",), DELETE, "missing",
     ("state_version",)),
    ("state-version-negative", "final_recommendation", ("state_version",), -1,
     "greater_than_equal", ("state_version",)),
    ("state-version-unsafe", "final_recommendation", ("state_version",), 2**53,
     "less_than_equal", ("state_version",)),
    ("state-version-string", "final_recommendation", ("state_version",), "3", "int_type",
     ("state_version",)),
    ("state-version-bool", "final_recommendation", ("state_version",), True, "int_type",
     ("state_version",)),
    # assessment
    ("summary-empty", "final_recommendation", ("assessment", "summary"), "", BLANK_TEXT,
     ("assessment", "summary")),
    ("summary-whitespace", "final_recommendation", ("assessment", "summary"), " \n\t",
     BLANK_TEXT, ("assessment", "summary")),
    ("summary-lone-surrogate", "final_recommendation", ("assessment", "summary"), "\ud800",
     INVALID_UNICODE, ("assessment", "summary")),
    ("summary-type", "final_recommendation", ("assessment", "summary"), 1, "string_type",
     ("assessment", "summary")),
    ("claims-empty", "final_recommendation", ("assessment", "claims"), [], "too_short",
     ("assessment", "claims")),
    ("claim-id-duplicate", "final_recommendation", ("assessment", "claims", 1),
     {"claim_id": "smoke_reported", "statement": "Again.", "evidence_refs": []},
     DUPLICATE_COMPONENT_ID, ("assessment", "claims", 1, "claim_id")),
    ("claim-statement-blank", "final_recommendation", (*CLAIM, "statement"), " ", BLANK_TEXT,
     (*CLAIM, "statement")),
    ("claim-citation-duplicate", "final_recommendation", (*CLAIM, "evidence_refs"),
     [{"evidence_id": "staff_smoke_report"}, {"evidence_id": "staff_smoke_report"}],
     DUPLICATE_SET_ELEMENT, (*CLAIM, "evidence_refs")),
    ("citation-id-empty", "final_recommendation", (*CLAIM, "evidence_refs", 0, "evidence_id"),
     "", "string_pattern_mismatch", (*CLAIM, "evidence_refs", 0, "evidence_id")),
    ("citation-extra-field", "final_recommendation", (*CLAIM, "evidence_refs", 0, "run_id"),
     "check_smoke_reports", "extra_forbidden", (*CLAIM, "evidence_refs", 0, "run_id")),
    # decision and actions
    ("decision-unknown", "final_recommendation", ("recommended_decision",), "evacuate",
     "UNKNOWN_DECISION_VALUE", ("recommended_decision",)),
    ("final-without-action", "final_recommendation", ("proposed_actions",), [],
     MISSING_PROPOSED_ACTION, ("proposed_actions",)),
    ("action-id-duplicate", "final_recommendation", ("proposed_actions", 1),
     {"action_id": "ask_for_room_check", "description": "Again.", "evidence_refs": [], "sop_refs": [],
      "digital_twin_refs": []},
     DUPLICATE_COMPONENT_ID, ("proposed_actions", 1, "action_id")),
    ("action-description-blank", "final_recommendation", (*ACTION, "description"), "",
     BLANK_TEXT, (*ACTION, "description")),
    ("sop-step-missing", "final_recommendation", (*ACTION, "sop_refs", 0, "step_id"), DELETE,
     "missing", (*ACTION, "sop_refs", 0, "step_id")),
    ("sop-ref-duplicate", "final_recommendation", (*ACTION, "sop_refs", 1),
     {"sop_id": "fire_procedure", "step_set": "sample_procedure", "step_id": "check_room"},
     DUPLICATE_SET_ELEMENT, (*ACTION, "sop_refs")),
    ("dt-version-type", "final_recommendation",
     (*ACTION, "digital_twin_refs", 0, "map_revision"), 1, "string_type",
     (*ACTION, "digital_twin_refs", 0, "map_revision")),
    ("dt-entity-duplicate", "final_recommendation",
     (*ACTION, "digital_twin_refs", 0, "entity_ids"), ["supply_room", "supply_room"],
     DUPLICATE_SET_ELEMENT, (*ACTION, "digital_twin_refs", 0, "entity_ids")),
    # unresolved items
    ("conflict-one-proposition", "human_handoff", (*CONFLICT, "propositions"), ["Only."],
     "too_short", (*CONFLICT, "propositions")),
    ("conflict-duplicate-propositions", "human_handoff", (*CONFLICT, "propositions"),
     ["Same.", "Same."], DUPLICATE_SET_ELEMENT, (*CONFLICT, "propositions")),
    ("conflict-blank-proposition", "human_handoff", (*CONFLICT, "propositions", 1), " ",
     BLANK_TEXT, (*CONFLICT, "propositions", 1)),
    ("conflict-id-duplicate", "human_handoff", ("unresolved_conflicts", 1),
     {"conflict_id": "smoke_reports_disagree", "propositions": ["A.", "B."], "evidence_refs": []},
     DUPLICATE_COMPONENT_ID, ("unresolved_conflicts", 1, "conflict_id")),
    ("missing-question-blank", INFORMATION_REQUIRED, (*MISSING, "question"), "",
     BLANK_TEXT, (*MISSING, "question")),
    ("missing-required-by-blank", INFORMATION_REQUIRED, (*MISSING, "required_by"), "\t",
     BLANK_TEXT, (*MISSING, "required_by")),
    ("missing-id-duplicate", INFORMATION_REQUIRED, ("mandatory_missing_information", 1),
     {"missing_information_id": "room_check_needed", "question": "Again?", "required_by": "Rule.",
      "evidence_refs": []},
     DUPLICATE_COMPONENT_ID, ("mandatory_missing_information", 1, "missing_information_id")),
    ("request-without-missing-item", INFORMATION_REQUIRED, ("mandatory_missing_information",),
     [], MISSING_MANDATORY_INFORMATION, ("mandatory_missing_information",)),
    ("final-with-missing-item", "final_recommendation", ("mandatory_missing_information",),
     load_output_example(INFORMATION_REQUIRED)["mandatory_missing_information"],
     "FINAL_WITH_MANDATORY_MISSING_INFORMATION", ("mandatory_missing_information",)),
    ("final-with-conflict", "final_recommendation", ("unresolved_conflicts",),
     load_output_example("human_handoff")["unresolved_conflicts"],
     "FINAL_WITH_UNRESOLVED_CONFLICT", ("unresolved_conflicts",)),
    # reply outcome
    ("reject-unexpected-outcome-field", "final_recommendation", ("unexpected_outcome",), {},
     "extra_forbidden", ("unexpected_outcome",)),
    ("missing-outcome", "final_recommendation", ("outcome",), DELETE,
     MISSING_REPLY_OUTCOME, ("outcome",)),
    ("null-outcome", "final_recommendation", ("outcome",), None, MISSING_REPLY_OUTCOME,
     ("outcome",)),
    ("invalid-outcome-type", "final_recommendation", ("outcome",), "done", "model_type",
     ("outcome",)),
    ("unknown-outcome-status", "final_recommendation", ("outcome", "status"), "finished",
     "UNKNOWN_REPLY_STATUS", ("outcome", "status")),
    ("outcome-does-not-match-decision", "final_recommendation", ("outcome", "status"),
     INFORMATION_REQUIRED, DECISION_OUTCOME_MISMATCH, ("outcome", "status")),
    ("blank-outcome-reason", "final_recommendation", ("outcome", "reason"), " ", BLANK_TEXT,
     ("outcome", "reason")),
    ("handoff-without-decision-request", "human_handoff",
     ("outcome", "operator_decision_requested"), None, MISSING_HANDOFF_DECISION_REQUEST,
     ("outcome", "operator_decision_requested")),
    ("handoff-blank-decision-request", "human_handoff",
     ("outcome", "operator_decision_requested"), "", BLANK_TEXT,
     ("outcome", "operator_decision_requested")),
    ("final-with-decision-request", "final_recommendation",
     ("outcome", "operator_decision_requested"), "Approve?",
     UNEXPECTED_HANDOFF_DECISION_REQUEST, ("outcome", "operator_decision_requested")),
    # Keep expected answers and case labels out of the output format.
    ("evidence_condition_in_model_reply", "final_recommendation", ("evidence_variant",), "missing",
     "extra_forbidden", ("evidence_variant",)),
    ("expected_decision_in_model_reply", "final_recommendation", ("expected_decision",), "recommend_action",
     "extra_forbidden", ("expected_decision",)),
]


@pytest.mark.parametrize(
    ("name", "path", "value", "code", "loc"),
    [case[1:] for case in INVALID_FIELD_CASES],
    ids=[case[0] for case in INVALID_FIELD_CASES],
)
def test_invalid_field_is_reported_at_its_path(
    name: str, path: Path_, value: object, code: str, loc: Path_
) -> None:
    result = validate_structured_output(changed(name, path, value), CONTEXT)

    assert not result.is_valid
    assert result.failure_class == INVALID_OUTPUT_FAILURE_CLASS
    assert result.output is None
    assert (code, loc) in found(result)


def test_all_violations_are_reported_together() -> None:
    document = changed("final_recommendation", ("recommended_decision",), "panic")
    del document["outcome"]

    result = validate_structured_output(document, CONTEXT)

    assert found(result) == [
        ("UNKNOWN_DECISION_VALUE", ("recommended_decision",)),
        (MISSING_REPLY_OUTCOME, ("outcome",)),
    ]


def test_output_schema_excludes_expected_answers_and_case_labels() -> None:
    names = set(StructuredOutput.model_fields)

    assert not names & {"evidence_variant", "variant", "answer_key", "expected_answer", "expected_decision"}


# --- binding to the execution context ----------------------------------------------


def test_identity_written_by_the_model_must_match_the_execution() -> None:
    document = load_output_example("final_recommendation")
    document.update(run_id="run-other", incident_id="inc-other", state_version=7)

    result = validate_structured_output(document, CONTEXT)

    assert found(result) == [
        (RUN_ID_MISMATCH, ("run_id",)),
        (INCIDENT_ID_MISMATCH, ("incident_id",)),
        ("STATE_VERSION_MISMATCH", ("state_version",)),
    ]


def test_a_state_based_run_rejects_an_output_without_its_state_version() -> None:
    context = CONTEXT.model_copy(update={"state_version": 3})

    result = validate_structured_output(load_output_example("final_recommendation"), context)

    assert found(result) == [("STATE_VERSION_MISMATCH", ("state_version",))]
    assert result.violations[0].message == "state_version must be 3 for this run"


UNDELIVERED = {"evidence_id": "ev-not-delivered"}


@pytest.mark.parametrize(
    ("name", "citation_loc"),
    [
        ("final_recommendation", (*CLAIM, "evidence_refs", 0)),
        ("final_recommendation", (*ACTION, "evidence_refs", 1)),
        ("human_handoff", (*CONFLICT, "evidence_refs", 1)),
        (INFORMATION_REQUIRED, (*MISSING, "evidence_refs", 0)),
    ],
    ids=["claim", "action", "conflict", "missing-information"],
)
def test_undelivered_evidence_is_reported_at_its_document_path(
    name: str, citation_loc: Path_
) -> None:
    result = validate_structured_output(changed(name, citation_loc, UNDELIVERED), CONTEXT)

    assert found(result) == [
        (UNDELIVERED_EVIDENCE_REFERENCE, (*citation_loc, "evidence_id"))
    ]


def test_evidence_delivered_to_another_run_is_not_delivered_to_this_one() -> None:
    context = CONTEXT.model_copy(update={"delivered_evidence_ids": frozenset({"heat_sensor_alert"})})

    result = validate_structured_output(load_output_example("final_recommendation"), context)

    assert [code for code, _ in found(result)] == [UNDELIVERED_EVIDENCE_REFERENCE] * 2


@pytest.mark.parametrize("delivered", ["staff_smoke_report", {"staff_smoke_report"}, ["staff_smoke_report"]])
def test_output_context_rejects_mutable_evidence_id_sets_and_other_types(delivered: object) -> None:
    with pytest.raises(ValidationError):
        OutputContext(
            run_id="check_smoke_reports",
            incident_id="smoke_in_supply_room",
            state_version=None,
            delivered_evidence_ids=delivered,  # type: ignore[arg-type]  # rejected input
            max_raw_output_chars=None,
        )


def test_an_unvalidated_context_is_a_caller_error_not_an_invalid_output() -> None:
    context = OutputContext.model_construct(
        run_id="check_smoke_reports",
        incident_id="smoke_in_supply_room",
        state_version=None,
        delivered_evidence_ids="staff_smoke_report",
        max_raw_output_chars=None,
    )

    with pytest.raises(InvalidOutputContextError) as raised:
        validate_structured_output(load_output_example("final_recommendation"), context)

    assert raised.value.to_dict()["violations"]


# --- raw model text ---------------------------------------------------------------


@pytest.mark.parametrize("encode", [False, True], ids=["str", "bytes"])
def test_valid_raw_text_is_decoded_and_accepted(encode: bool) -> None:
    text = (OUTPUT_EXAMPLES / "human_handoff.json").read_text("utf-8")

    result = validate_structured_output(text.encode("utf-8") if encode else text, CONTEXT)

    assert result.is_valid
    assert result.output is not None and result.output.outcome.status == HUMAN_HANDOFF


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("not json", INVALID_JSON),
        ("", INVALID_JSON),
        (b"\xff\xfe", INVALID_JSON),
        ('{"run_id": "a", "run_id": "b"}', DUPLICATE_JSON_KEY),
        ('{"state_version": NaN}', NON_FINITE_NUMBER),
        ('{"summary": "\\ud800"}', INVALID_UNICODE),
        ("[]", NOT_AN_OBJECT),
        ('"structured_output"', NOT_AN_OBJECT),
    ],
    ids=["text", "empty", "not-utf8", "duplicate-key", "nan", "surrogate", "array", "string"],
)
def test_undecodable_text_is_an_invalid_output_with_the_decoder_code(
    raw: str | bytes, code: str
) -> None:
    result = validate_structured_output(raw, CONTEXT)

    assert result.failure_class == INVALID_OUTPUT_FAILURE_CLASS
    assert found(result) == [(code, ())]


def test_a_non_document_python_value_is_not_an_object() -> None:
    result = validate_structured_output(42, CONTEXT)  # type: ignore[arg-type]  # rejected input

    assert found(result) == [(NOT_AN_OBJECT, ())]


# --- model instances, reader and exporter -------------------------------------------


def _valid_output() -> StructuredOutput:
    result = validate_structured_output(load_output_example("final_recommendation"), CONTEXT)
    assert result.output is not None
    return result.output


def test_a_valid_model_instance_is_accepted() -> None:
    assert validate_structured_output(_valid_output(), CONTEXT).is_valid


def test_copies_that_skip_validation_are_rejected() -> None:
    output = _valid_output()
    constructed = StructuredOutput.model_construct(**{**dict(output), "run_id": "bad id"})
    copied = output.model_copy(update={"recommended_decision": "panic"})

    assert found(validate_structured_output(constructed, CONTEXT)) == [
        ("string_pattern_mismatch", ("run_id",))
    ]
    assert not validate_structured_output(copied, CONTEXT).is_valid
    with pytest.raises(StructuredOutputValidationError) as raised:
        dump_structured_output(constructed)
    assert raised.value.to_dict()["schema_id"] == "report_output"


def test_reader_raises_structured_errors() -> None:
    with pytest.raises(InvalidJsonError):
        load_structured_output_json("{")
    with pytest.raises(StructuredOutputValidationError):
        parse_structured_output({"schema_id": "state_output"})
    with pytest.raises(StructuredOutputValidationError) as raised:
        parse_structured_output(changed("final_recommendation", ("outcome",), DELETE))
    assert [v.code for v in raised.value.violations] == [MISSING_REPLY_OUTCOME]
    text = (OUTPUT_EXAMPLES / "information_required.json").read_text("utf-8")
    assert load_structured_output_json(text).recommended_decision == "request_information"


def test_output_records_cannot_be_changed() -> None:
    output = _valid_output()

    with pytest.raises(ValidationError):
        output.run_id = "run-other"


def test_a_result_has_an_output_exactly_when_it_is_valid() -> None:
    with pytest.raises(ValueError):
        OutputValidationResult(violations=(), output=None)
    invalid = validate_structured_output("{", CONTEXT)
    with pytest.raises(ValueError):
        OutputValidationResult(violations=invalid.violations, output=_valid_output())


# The raw reply size is checked before parsing.


@pytest.mark.parametrize("encode", [False, True], ids=["str", "bytes"])
def test_oversize_raw_text_is_rejected_before_json_parsing(encode: bool) -> None:
    text = (OUTPUT_EXAMPLES / "human_handoff.json").read_text("utf-8")
    context_with_size_limit = CONTEXT.model_copy(update={"max_raw_output_chars": len(text) - 1})
    candidate = text.encode("utf-8") if encode else text

    result = validate_structured_output(candidate, context_with_size_limit)

    assert found(result) == [("OUTPUT_TOO_LARGE", ())]
    exact = CONTEXT.model_copy(update={"max_raw_output_chars": len(candidate)})
    assert validate_structured_output(candidate, exact).is_valid


def test_output_check_requires_an_explicit_text_size_limit() -> None:
    with pytest.raises(ValidationError):
        OutputContext(
            run_id="check_smoke_reports",
            incident_id="smoke_in_supply_room",
            state_version=None,
            delivered_evidence_ids=frozenset(),
        )  # type: ignore[call-arg]  # rejected input
    with pytest.raises(ValidationError):
        CONTEXT.model_validate({**CONTEXT.model_dump(), "max_raw_output_chars": 0})


def test_decoded_output_does_not_use_the_text_size_limit() -> None:
    tiny = CONTEXT.model_copy(update={"max_raw_output_chars": 1})

    assert validate_structured_output(load_output_example("final_recommendation"), tiny).is_valid
