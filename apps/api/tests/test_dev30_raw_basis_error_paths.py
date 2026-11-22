from incident_platform.experiments.observed_planning_diagnostics import (
    planning_rejection, retained_planning_rejection,
)


def test_raw_basis_entry_fixed_fields_are_safe_and_retainable():
    root = ("basis", "raw_evidence", "scope", "evidence")
    checked = planning_rejection("string_pattern_mismatch", root + (9, "retained_record_sha256"))
    assert checked == {"reason": "string_pattern_mismatch",
                       "path": [*root, "<index>", "retained_record_sha256"]}
    assert retained_planning_rejection(checked) == checked
    hidden = planning_rejection("string_pattern_mismatch", root + (9, "private-field-or-id"))
    assert hidden == {"reason": "schema_constraint", "path": [*root, "<index>", "<field>"]}
