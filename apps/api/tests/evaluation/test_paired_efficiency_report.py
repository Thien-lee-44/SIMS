"""Hand-calculable declared arithmetic, not source-approved experimental evidence."""

from incident_platform.experiments.storage.run_records import RUN_FAILURE_CANCELLED
from incident_platform.contracts.baselines import B1, B2
from incident_platform.evaluation.paired_run_stats import (
    MEASURED_ATTEMPT_CANCELLED,
    MEASURED_ATTEMPT_COMPLETED,
    MEASURED_ATTEMPT_FAILED,
    ArmCell,
    Attempt,
    Base,
    Cell,
    Metric,
    PairedInput,
    RetryPolicy,
    Value,
    analyze_paired_runs,
    load_paired_analysis,
    serialize_paired_analysis,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS


def make_paired_score_data() -> PairedInput:
    cells = []
    for index in range(8):
        for condition in EVIDENCE_VARIANTS:
            arms = []
            for side, value in (("left", 0.0), ("right", float(index))):
                arms.append(ArmCell(attempts=(Attempt(
                    run_id=f"{side}-{index}-{condition}", retry_of_run_id=None,
                    status=MEASURED_ATTEMPT_COMPLETED, failure_class=None,
                    measurement=Value(value=value, unavailable_reason=None),
                ),), in_flight=None))
            cells.append(Cell(base_id=f"base-{index}", condition=condition, repetition=1,
                              factor_status="declared_aligned", factor_reason="comparison test data",
                              left=arms[0], right=arms[1]))
    return PairedInput(
        schema_id="paired_case_input",
        measurement_source="provided_measurements", suite_id="fixture",
        batch_id="fixture", left_arm=B1, right_arm=B2,
        metric=Metric(metric_id="actual_llm_calls", kind="usage", unit="calls",
                      direction="lower_is_better"),
        bases=tuple(Base(base_id=f"base-{i}", scenario_input_id="sample_reports") for i in range(8)),
        retry_policy=RetryPolicy(policy_id="sample-retry", max_retries=2,
                                 retryable_failure_classes=("timeout", "provider_error", "cancelled")),
        repetitions=1, cells=tuple(cells),
    )


def test_complete_arithmetic_and_exact_reproduction() -> None:
    result = analyze_paired_runs(make_paired_score_data())
    assert result.mean_effect == 3.5
    assert result.expected_pairs == result.available_pairs == 48
    assert len(result.base_effects) == 8
    assert result.base_effects[0].leave_one_base_out_effect == 4
    assert result.bootstrap is not None and len(result.bootstrap.indices) == 20000
    assert result.bootstrap.low <= result.mean_effect <= result.bootstrap.high
    assert load_paired_analysis(serialize_paired_analysis(result)) == result


def test_missing_cell_is_not_complete_case_estimate() -> None:
    data = make_paired_score_data()
    result = analyze_paired_runs(data.model_copy(update={"cells": data.cells[:-1]}))
    assert result.available_pairs == 47 and result.expected_pairs == 48
    assert result.mean_effect is None and result.bootstrap is None
    assert result.unavailable_reasons == ("missing_cell",)


import json
from copy import deepcopy
from pathlib import Path
from typing import Any  # Nested JSON test data intentionally exercise arbitrary malformed fields.

import pytest
from pydantic import ValidationError

from incident_platform.evaluation import paired_run_stats as paired_run_report
from incident_platform.evaluation.paired_run_stats import load_paired_input


def document() -> dict[str, Any]:
    return make_paired_score_data().model_dump(mode="json")


def first_attempt(doc: dict[str, Any], side: str = "right") -> dict[str, Any]:
    return doc["cells"][0][side]["attempts"][0]


def test_equal_weight_nesting_and_all_leave_one_base_out() -> None:
    doc = document()
    doc["repetitions"] = 3
    cells = []
    for cell in doc["cells"]:
        base = int(cell["base_id"].split("-")[-1])
        condition = EVIDENCE_VARIANTS.index(cell["condition"])
        for repetition in range(1, 4):
            repeated = deepcopy(cell)
            repeated["repetition"] = repetition
            for side in ("left", "right"):
                repeated[side]["attempts"][0]["run_id"] += f"-{repetition}"
            repeated["right"]["attempts"][0]["measurement"]["value"] = (
                10 * base + condition + repetition
            )
            cells.append(repeated)
    doc["cells"] = list(reversed(cells))
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    assert result.expected_pairs == result.available_pairs == 144
    assert result.mean_effect == 39.5
    assert [b.effect for b in result.base_effects] == [10 * b + 4.5 for b in range(8)]
    for i, base in enumerate(result.base_effects):
        assert base.leave_one_base_out_effect == pytest.approx((39.5 * 8 - (10 * i + 4.5)) / 7)
    assert result.bootstrap is not None
    assert all(len(row) == 8 for row in result.bootstrap.indices)


@pytest.mark.parametrize("status", ["unverified", "not_comparable"])
def test_mismatched_or_unknown_factors_block_primary_without_dropping_pair(status: str) -> None:
    doc = document()
    doc["cells"][0]["factor_status"] = status
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    assert result.available_pairs == 47 and result.mean_effect is None
    assert result.bootstrap is None and result.base_effects == ()
    assert result.pairs[0].unavailable_reasons == (status,)
    assert result.input.cells[0].factor_status == status


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("kind", ["content", "usage"])
def test_unknown_content_or_usage_stays_null(side: str, kind: str) -> None:
    doc = document()
    doc["metric"].update(kind=kind, metric_id="content-fixture" if kind == "content" else "actual_llm_calls")
    first_attempt(doc, side)["measurement"] = {"value": None, "unavailable_reason": "not_reported"}
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    assert result.pairs[0].unavailable_reasons == (side + "_missing_measurement",)
    assert result.mean_effect is None and result.bootstrap is None
    assert first_attempt(result.input.model_dump(mode="json"), side)["measurement"] == {
        "value": None, "unavailable_reason": "not_reported", "currency": None, "cost_basis": None,
    }


@pytest.mark.parametrize("side", ["left", "right"])
def test_unexecuted_and_reserved_attempts_are_not_dropped(side: str) -> None:
    doc = document()
    arm = doc["cells"][0][side]
    arm["attempts"] = []
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    assert result.pairs[0].unavailable_reasons == (side + "_unexecuted",)
    arm["in_flight"] = {"run_id": "unfinished-run", "retry_of_run_id": None}
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    assert result.pairs[0].unavailable_reasons == (side + "_in_flight",)
    assert result.input.cells[0].model_dump()[side]["in_flight"]["run_id"] == "unfinished-run"


def binary_document() -> dict[str, Any]:
    doc = document()
    doc["metric"].update(kind="binary_outcome", metric_id="binary-fixture", unit="ratio", direction="higher_is_better")
    for cell in doc["cells"]:
        cell["right"]["attempts"][0]["measurement"]["value"] = 1.0
    return doc


@pytest.mark.parametrize("status,code", [(MEASURED_ATTEMPT_FAILED, "provider_error"), (MEASURED_ATTEMPT_FAILED, "invalid_output"),
                                          (MEASURED_ATTEMPT_FAILED, "timeout"), (MEASURED_ATTEMPT_CANCELLED, RUN_FAILURE_CANCELLED)])
def test_failed_runs_stay_in_the_attempt_count(status: str, code: str) -> None:
    doc = binary_document()
    first_attempt(doc).update(status=status, failure_class=code)
    first_attempt(doc)["measurement"]["value"] = 0.0
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    assert result.available_pairs == 48
    assert result.mean_effect == pytest.approx(47 / 48)
    assert result.input.cells[0].right.attempts[0].failure_class == code


def test_paired_scores_use_the_finished_retry_and_keep_the_original_failure() -> None:
    doc = binary_document()
    arm = doc["cells"][0]["right"]
    original = arm["attempts"][0]
    original.update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
    original["measurement"]["value"] = 0.0
    arm["in_flight"] = {"run_id": "retry", "retry_of_run_id": original["run_id"]}
    unfinished_report = analyze_paired_runs(PairedInput.model_validate(doc))
    assert unfinished_report.mean_effect is None and unfinished_report.pairs[0].right_run_id is None
    retry = deepcopy(original)
    retry.update(run_id="retry", retry_of_run_id=original["run_id"], status=MEASURED_ATTEMPT_COMPLETED,
                 failure_class=None)
    retry["measurement"]["value"] = 1.0
    arm["attempts"].append(retry)
    arm["in_flight"] = None
    complete = analyze_paired_runs(PairedInput.model_validate(doc))
    assert complete.mean_effect == 1
    assert len(complete.input.cells[0].right.attempts) == 2
    assert complete.pairs[0].right_run_id == "retry"
    assert complete.bootstrap is not None
    assert complete.bootstrap.low == complete.bootstrap.high == 1
    assert complete.bootstrap.distribution_status == "degenerate"


@pytest.mark.parametrize("change", ["unknown_base", "repeat", "duplicate_cell", "duplicate_run",
                                    "same_arms", "duplicate_base", "unsorted_bases", "only_seven",
                                    "binary_null", "binary_fraction", "failure_one",
                                    "failure_content", "negative_usage"])
def test_invalid_matrix_or_metric_contracts_reject(change: str) -> None:
    doc = document()
    if change == "unknown_base":
        doc["cells"][0]["base_id"] = "other"
    elif change == "repeat":
        doc["cells"][0]["repetition"] = 2
    elif change == "duplicate_cell":
        doc["cells"].append(deepcopy(doc["cells"][0]))
    elif change == "duplicate_run":
        first_attempt(doc)["run_id"] = first_attempt(doc, "left")["run_id"]
    elif change == "same_arms":
        doc["right_arm"] = doc["left_arm"]
    elif change == "duplicate_base":
        doc["bases"][1] = doc["bases"][0]
    elif change == "unsorted_bases":
        doc["bases"].reverse()
    elif change == "only_seven":
        doc["bases"].pop()
    elif change in ("binary_null", "binary_fraction", "failure_one"):
        doc = binary_document()
        if change == "binary_null":
            first_attempt(doc)["measurement"] = {"value": None, "unavailable_reason": "unknown"}
        elif change == "binary_fraction":
            first_attempt(doc)["measurement"]["value"] = 0.5
        else:
            first_attempt(doc).update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
    elif change == "failure_content":
        doc["metric"].update(kind="content", metric_id="content-fixture")
        first_attempt(doc).update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
    else:
        first_attempt(doc)["measurement"]["value"] = -1
    with pytest.raises(ValidationError):
        analyze_paired_runs(PairedInput.model_validate(doc))


@pytest.mark.parametrize("change", ["orphan", "retry_completed", "reservation_orphan",
                                    "reservation_completed", "duplicate_reservation", "failure_shape",
                                    "value_reason", "null_no_reason", "bool", "nan", "large"])
def test_attempt_and_reservation_contracts_reject(change: str) -> None:
    doc = document()
    arm = doc["cells"][0]["right"]
    attempt = arm["attempts"][0]
    if change == "orphan":
        attempt["retry_of_run_id"] = "missing"
    elif change == "retry_completed":
        retry = deepcopy(attempt)
        retry.update(run_id="retry", retry_of_run_id=attempt["run_id"])
        arm["attempts"].append(retry)
    elif change.startswith("reservation"):
        arm["in_flight"] = {"run_id": "unfinished-run", "retry_of_run_id": (
            "foreign" if change == "reservation_orphan" else attempt["run_id"])}
    elif change == "duplicate_reservation":
        attempt.update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
        arm["in_flight"] = {"run_id": attempt["run_id"], "retry_of_run_id": attempt["run_id"]}
    elif change == "failure_shape":
        attempt["failure_class"] = "timeout"
    elif change == "value_reason":
        attempt["measurement"]["unavailable_reason"] = "unknown"
    elif change == "null_no_reason":
        attempt["measurement"]["value"] = None
    else:
        attempt["measurement"]["value"] = {"bool": True, "nan": float("nan"), "large": 1e13}[change]
    with pytest.raises(ValidationError):
        PairedInput.model_validate(doc)


def test_exact_readers_and_forged_statistics_fail_closed() -> None:
    data = make_paired_score_data()
    assert load_paired_input(data.model_dump_json()) == data
    report = analyze_paired_runs(data)
    raw = report.model_dump(mode="json")
    raw["mean_effect"] = 100
    with pytest.raises(ValueError, match="different values from the saved report"):
        load_paired_analysis(json.dumps(raw))
    with pytest.raises(ValueError, match="different values from the saved report"):
        serialize_paired_analysis(report.model_copy(update={"mean_effect": 100}))
    raw = report.model_dump(mode="json")
    raw["bootstrap"]["indices"][0][0] = (raw["bootstrap"]["indices"][0][0] + 1) % 8
    with pytest.raises(ValueError, match="different values from the saved report"):
        load_paired_analysis(json.dumps(raw))
    raw["schema_version"] = "unexpected_format"
    with pytest.raises(ValidationError, match="extra_forbidden"):
        load_paired_analysis(json.dumps(raw))
    with pytest.raises(ValidationError):
        load_paired_input(report.model_dump_json())
    with pytest.raises(TypeError, match="object"):
        load_paired_input("[]")
    with pytest.raises(ValueError, match="comparison file is too large"):
        load_paired_input(" " * (paired_run_report.MAX_ARTIFACT_BYTES + 1))


def test_type7_interpolation_has_explicit_small_example() -> None:
    assert paired_run_report._type7([0.0, 10.0, 20.0, 30.0], 0.25) == 7.5
    assert paired_run_report._type7([0.0, 10.0], 0.975) == 9.75
    assert paired_run_report._type7([5.0], 0.975) == 5.0


def test_artifact_cannot_claim_actual_source_authority_or_eval() -> None:
    raw = analyze_paired_runs(make_paired_score_data()).model_dump(mode="json")
    raw["source_authority"] = "verified"
    with pytest.raises(ValidationError):
        load_paired_analysis(json.dumps(raw))
    data = document()
    data["measurement_source"] = "source_authorized"
    with pytest.raises(ValidationError):
        load_paired_input(json.dumps(data))


def test_whole_retry_chain_usage_and_unknown_contributor() -> None:
    doc = document()
    original = first_attempt(doc)
    original.update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
    original["measurement"]["value"] = 3
    retry = deepcopy(original)
    retry.update(run_id="retry", retry_of_run_id=original["run_id"], status=MEASURED_ATTEMPT_COMPLETED,
                 failure_class=None)
    retry["measurement"]["value"] = 7
    doc["cells"][0]["right"]["attempts"].append(retry)
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    pair = result.pairs[0]
    assert pair.right_value.value == pair.difference_right_minus_left == 10
    assert pair.right_contributing_attempts == 2 and pair.right_missing_measurements == 0
    original["measurement"] = {"value": None, "unavailable_reason": "not_reported"}
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    pair = result.pairs[0]
    assert pair.right_value.value is None and pair.right_missing_measurements == 1
    assert pair.right_contributing_attempts == 2 and result.mean_effect is None
    assert pair.right_value.unavailable_reason == "missing_contributing_measurement"


@pytest.mark.parametrize("change", ["budget", "failure_class", "metric_id", "unit", "currency",
                                    "cost_kind", "estimated", "missing_basis", "overflow"])
def test_retry_usage_and_actual_cost_guards(change: str) -> None:
    doc = document()
    original = first_attempt(doc)
    original.update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
    retry = deepcopy(original)
    retry.update(run_id="retry", retry_of_run_id=original["run_id"], status=MEASURED_ATTEMPT_COMPLETED,
                 failure_class=None)
    doc["cells"][0]["right"]["attempts"].append(retry)
    if change == "budget":
        doc["retry_policy"]["max_retries"] = 0
    elif change == "failure_class":
        doc["retry_policy"]["retryable_failure_classes"] = []
    elif change == "metric_id":
        doc["metric"]["metric_id"] = "estimated_cost"
    elif change == "unit":
        doc["metric"]["unit"] = "wall_clock_elapsed"
    elif change == "overflow":
        original["measurement"]["value"] = retry["measurement"]["value"] = 1e12
    else:
        doc["metric"].update(metric_id="actual_billed_cost", unit="currency", currency="USD")
        for cell in doc["cells"]:
            for side in ("left", "right"):
                for attempt in cell[side]["attempts"]:
                    attempt["measurement"].update(currency="USD", cost_basis="actual_billed",
                                                  value=str(attempt["measurement"]["value"]))
        if change == "currency":
            original["measurement"]["currency"] = "EUR"
        elif change == "cost_kind":
            doc["metric"]["kind"] = "content"
        elif change == "estimated":
            original["measurement"]["cost_basis"] = "estimated"
        else:
            original["measurement"]["cost_basis"] = None
    with pytest.raises(ValidationError):
        analyze_paired_runs(PairedInput.model_validate(doc))


def test_actual_cost_and_content_failure_and_metadata_guard() -> None:
    doc = document()
    doc["metric"].update(metric_id="actual_billed_cost", unit="currency", currency="USD")
    for cell in doc["cells"]:
        for side in ("left", "right"):
            first = cell[side]["attempts"][0]
            first["measurement"].update(currency="USD", cost_basis="actual_billed",
                                          value=str(first["measurement"]["value"]))
    result = analyze_paired_runs(PairedInput.model_validate(doc))
    assert result.pairs[0].right_value.currency == "USD"
    assert result.mean_effect == 3.5
    doc = document()
    first_attempt(doc)["measurement"].update(currency="USD", cost_basis="actual_billed")
    with pytest.raises(ValidationError):
        PairedInput.model_validate(doc)
    doc = document()
    doc["metric"].update(metric_id="content-fixture", kind="content")
    first_attempt(doc).update(status=MEASURED_ATTEMPT_FAILED, failure_class="invalid_output")
    first_attempt(doc)["measurement"] = {"value": None, "unavailable_reason": "no_accepted_content"}
    assert analyze_paired_runs(PairedInput.model_validate(doc)).mean_effect is None


def test_sampling_repeats_expected_order_without_changing_global_state(monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import random

    before = random.getstate()
    report = analyze_paired_runs(make_paired_score_data())
    assert random.getstate() == before
    assert report.bootstrap is not None
    encoded = bytes(index for draw in report.bootstrap.indices for index in draw)
    assert hashlib.sha256(encoded).hexdigest() == paired_run_report.INDEX_PLAN_SHA256
    assert report.bootstrap.indices[0] == (3, 3, 6, 1, 1, 5, 5, 4)
    monkeypatch.setattr(paired_run_report, "INDEX_PLAN_SHA256", "changed")
    with pytest.raises(ValueError, match="random draw does not match"):
        analyze_paired_runs(make_paired_score_data())


def test_report_command_recreates_results_and_keeps_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from incident_platform.evaluation import paired_run_stats_cli as paired_report_command

    source = tmp_path / "input.json"
    target = tmp_path / "report.json"
    source.write_text(make_paired_score_data().model_dump_json())
    monkeypatch.setattr(sys, "argv", ["compare-saved-runs", "--input", str(source), "--output", str(target)])
    paired_report_command.main()
    assert load_paired_analysis(target.read_bytes()).mean_effect == 3.5
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        paired_report_command.main()
    assert target.read_bytes() == before


def test_unknown_envelope_duplicate_keys_and_report_byte_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.contracts.strict_json import InvalidJsonError

    with pytest.raises(InvalidJsonError):
        load_paired_input('{"schema_id":"one","schema_id":"two"}')
    result = analyze_paired_runs(make_paired_score_data())
    monkeypatch.setattr(paired_run_report, "MAX_ARTIFACT_BYTES", 10)
    with pytest.raises(ValueError, match="comparison file is too large"):
        serialize_paired_analysis(result)


def test_billed_decimal_chain_is_exact_and_mixed_or_unknown_inputs_never_zero_fill() -> None:
    doc = document()
    doc["metric"].update(metric_id="actual_billed_cost", unit="currency", currency="USD")
    for cell in doc["cells"]:
        for side in ("left", "right"):
            cell[side]["attempts"][0]["measurement"].update(
                value="0.0", currency="USD", cost_basis="actual_billed",
            )
    original = first_attempt(doc)
    original.update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
    original["measurement"]["value"] = "0.1"
    retry = deepcopy(original)
    retry.update(run_id="retry", retry_of_run_id=original["run_id"], status=MEASURED_ATTEMPT_COMPLETED,
                 failure_class=None)
    retry["measurement"]["value"] = "0.2"
    doc["cells"][0]["right"]["attempts"].append(retry)
    report = analyze_paired_runs(PairedInput.model_validate(doc))
    assert report.pairs[0].right_value.value == "0.3"
    assert report.pairs[0].difference_right_minus_left == 0.3
    original["measurement"] = {"value": None, "unavailable_reason": "bill_not_available"}
    report = analyze_paired_runs(PairedInput.model_validate(doc))
    assert report.mean_effect is None
    assert report.pairs[0].right_missing_measurements == 1
    assert report.pairs[0].right_value.value is None
    original["measurement"] = {"value": "1000000000000", "unavailable_reason": None,
                               "currency": "USD", "cost_basis": "actual_billed"}
    with pytest.raises(ValueError, match="total billed amount exceeds"):
        analyze_paired_runs(PairedInput.model_validate(doc))


@pytest.mark.parametrize("kind", ["content", "binary_outcome"])
def test_known_final_content_and_outcome_do_not_sum_prior_attempts(kind: str) -> None:
    doc = binary_document()
    doc["metric"]["kind"] = kind
    original = first_attempt(doc)
    original.update(status=MEASURED_ATTEMPT_FAILED, failure_class="timeout")
    original["measurement"] = {"value": None if kind == "content" else 0.0,
                               "unavailable_reason": "unaccepted" if kind == "content" else None}
    retry = deepcopy(original)
    retry.update(run_id="retry", retry_of_run_id=original["run_id"], status=MEASURED_ATTEMPT_COMPLETED,
                 failure_class=None, measurement={"value": 1.0, "unavailable_reason": None})
    doc["cells"][0]["right"]["attempts"].append(retry)
    report = analyze_paired_runs(PairedInput.model_validate(doc))
    assert report.pairs[0].right_contributing_attempts == 1
    assert report.pairs[0].right_missing_measurements == 0
    assert report.mean_effect == 1


def test_invalid_retry_policy_and_numeric_string_and_binary_unit_reject() -> None:
    doc = document()
    doc["retry_policy"]["retryable_failure_classes"].append("timeout")
    with pytest.raises(ValidationError):
        PairedInput.model_validate(doc)
    doc = document()
    first_attempt(doc)["measurement"]["value"] = "3.0"
    with pytest.raises(ValidationError):
        PairedInput.model_validate(doc)
    doc = binary_document()
    doc["metric"]["unit"] = "ms"
    with pytest.raises(ValidationError):
        PairedInput.model_validate(doc)
