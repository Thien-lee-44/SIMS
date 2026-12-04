from incident_platform.experiments.runs.plan_errors import (
    planning_rejection,
    read_saved_plan_error,
)


def test_raw_input_fields_can_be_saved_without_error_details():
    root = ("basis", "raw_evidence", "scope", "evidence")
    checked = planning_rejection("string_pattern_mismatch", root + (9, "record_sha256"))
    assert checked == {"reason": "string_pattern_mismatch",
                       "path": [*root, "<index>", "record_sha256"]}
    assert read_saved_plan_error(checked) == checked
    hidden = planning_rejection("string_pattern_mismatch", root + (9, "private-field-or-id"))
    assert hidden == {"reason": "schema_constraint", "path": [*root, "<index>", "<field>"]}
