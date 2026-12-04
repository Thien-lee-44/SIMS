"""Check evidence records made from scenario test data."""

import copy
from datetime import datetime
from pathlib import Path

import pytest
import scenario_evidence_test_data as case_data
from scenario_evidence_test_data import (
    EvidenceDeliveryCase,
    InvalidEvidenceCase,
    array_evidence_submission,
    evidence_at_and_above_the_depth_limit,
    evidence_delivery_cases,
    evidence_document_with_source,
    invalid_evidence_cases,
    repeated_run_submissions,
)

from incident_platform.contracts.errors import INVALID_JSON_VALUE
from incident_platform.evidence.loader import EvidenceValidationError, dump_evidence, parse_evidence
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.scenario.model import BASE_REPORTS, EvidenceVariant
from incident_platform.scenario.run import LoadedScenario
from incident_platform.scenario.scheduler import EvidenceSubmission
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

RUNS = evidence_delivery_cases()


def _run_id(run: EvidenceDeliveryCase) -> str:
    return f"{run.scenario_id}-{run.condition}"


def _by_evidence_id(
    run: EvidenceDeliveryCase,
) -> dict[str, tuple[EvidenceSubmission, dict[str, object]]]:
    return {
        str(document["evidence_id"]): (submission, document)
        for submission, document in zip(run.submissions, run.documents, strict=True)
    }


def test_evidence_samples_cover_every_incident_and_delivery_condition() -> None:
    cells = {
        (family, run.condition)
        for run in RUNS
        for family in run.incident_families
    }
    assert cells == {
        (family, condition)
        for family in ("fire_smoke", "equipment_utility")
        for condition in EVIDENCE_VARIANTS
    }
    assert len(RUNS) == 12


def test_evidence_sample_builder_rejects_a_different_delivery_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_loader = case_data.load_scenario_run

    def load_clean_variant_instead(
        root: Path,
        scenario_id: str,
        scenario_input_id: str,
        _condition: EvidenceVariant,
    ) -> LoadedScenario:
        return original_loader(root, scenario_id, scenario_input_id, "clean")

    monkeypatch.setattr(case_data, "load_scenario_run", load_clean_variant_instead)
    with pytest.raises(
        AssertionError,
        match="loaded evidence differs from the generated case",
    ):
        case_data.evidence_delivery_cases()


@pytest.mark.parametrize("run", RUNS, ids=_run_id)
def test_case_evidence_keeps_its_values_when_copied(run: EvidenceDeliveryCase) -> None:
    assert len(run.submissions) == len(run.documents)
    for submission, document in zip(run.submissions, run.documents, strict=True):
        record = parse_evidence(copy.deepcopy(document))
        assert isinstance(record, EvidenceWithSource)
        assert dump_evidence(record) == document
        assert record.observed_at == submission.observed_at
        assert record.received_at == submission.received_at
        assert record.observed_at <= record.received_at
        assert record.raw_ref == submission.evidence_input.raw_ref
        assert tuple(step.model_dump(mode="json") for step in record.processing_steps) == tuple(
            step.model_dump(mode="json") for step in submission.evidence_input.processing_steps
        )
        assert record.parent_evidence_ids == ()
        if submission.evidence_input.quality is None:
            assert "quality" not in document
            assert record.quality is None
        else:
            assert record.quality is not None
            assert record.quality.to_dict() == submission.evidence_input.quality


def test_scenario_array_payload_and_quality_reach_wire_documents_as_arrays() -> None:
    submission = array_evidence_submission()
    document = evidence_document_with_source(submission)
    payload = document["payload"]
    quality = document["quality"]
    assert isinstance(payload, dict)
    assert isinstance(quality, dict)
    samples = payload["samples"]
    assert isinstance(samples, list)
    nested_sample = samples[1]
    assert isinstance(nested_sample, dict)
    assert isinstance(nested_sample["labels"], list)
    assert isinstance(quality["checks"], list)
    assert dump_evidence(parse_evidence(document)) == document


def test_evidence_parser_accepts_the_depth_limit_and_rejects_deeper_data() -> None:
    valid, invalid = evidence_at_and_above_the_depth_limit()
    assert dump_evidence(parse_evidence(valid)) == valid
    with pytest.raises(EvidenceValidationError) as caught:
        parse_evidence(invalid)
    assert [(item.code, item.loc) for item in caught.value.violations] == [
        (INVALID_JSON_VALUE, ("payload",))
    ]


def test_repeated_evidence_samples_keep_the_data_with_a_new_run_id() -> None:
    first, second = repeated_run_submissions()
    assert {item.run_id for item in first} == {"original-case-run"}
    assert {item.run_id for item in second} == {"repeated-case-run"}
    assert [item.evidence_input for item in first] == [item.evidence_input for item in second]


@pytest.mark.parametrize("run", RUNS, ids=_run_id)
def test_case_rules_change_delivered_evidence_as_expected(run: EvidenceDeliveryCase) -> None:
    evidence = _by_evidence_id(run)
    if run.condition == BASE_REPORTS:
        assert len(evidence) == len(run.documents)
    elif run.condition == "missing":
        assert all(evidence_id not in evidence for evidence_id in run.expected_changes.missing_evidence_ids)
    elif run.condition == "duplicate":
        for event_id, evidence_id in run.expected_changes.redelivery_events:
            redelivery = next(s for s in run.submissions if s.event_id == event_id)
            original = next(
                s
                for s in run.submissions
                if s.evidence_input.evidence_id == evidence_id and s.event_id != event_id
            )
            assert redelivery.evidence_input == original.evidence_input
    elif run.condition == "conflicting":
        for evidence_id, conflicts_with in run.expected_changes.unresolved_conflicts:
            assert evidence_id in evidence
            assert conflicts_with
            assert evidence[evidence_id][1]["parent_evidence_ids"] == []
    elif run.condition == "stale_irrelevant":
        assert {evidence_id for evidence_id, _ in run.expected_changes.flagged_evidence} <= evidence.keys()


def test_delayed_records_keep_observation_and_reception_distinct() -> None:
    runs_by_key = {(run.scenario_id, run.condition): run for run in RUNS}
    for delayed in (run for run in RUNS if run.condition == "delayed"):
        clean = runs_by_key[(delayed.scenario_id, "clean")]
        clean_by_id = _by_evidence_id(clean)
        delayed_by_id = _by_evidence_id(delayed)
        for evidence_id, delay_ms in delayed.expected_changes.delayed_evidence:
            clean_submission, _ = clean_by_id[evidence_id]
            delayed_submission, _ = delayed_by_id[evidence_id]
            assert clean_submission.observed_at == delayed_submission.observed_at
            received_delta = (
                datetime.fromisoformat(delayed_submission.received_at)
                - datetime.fromisoformat(clean_submission.received_at)
            )
            assert received_delta.total_seconds() * 1000 == delay_ms


@pytest.mark.parametrize("case", invalid_evidence_cases(), ids=lambda case: case.name)
def test_invalid_evidence_samples_return_the_expected_error_codes(
    case: InvalidEvidenceCase,
) -> None:
    for _ in range(2):
        with pytest.raises(EvidenceValidationError) as caught:
            parse_evidence(copy.deepcopy(case.document))
        assert tuple(violation.code for violation in caught.value.violations) == case.expected_codes


def test_unresolved_lineage_is_traceability_not_semantic_support() -> None:
    document = copy.deepcopy(RUNS[0].documents[0])
    document["parent_evidence_ids"] = ["ev-from-another-case"]
    record = parse_evidence(document)
    assert isinstance(record, EvidenceWithSource)
    assert record.parent_evidence_ids == ("ev-from-another-case",)
