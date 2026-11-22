"""DATA-01C validation matrix for reusable EvidenceRecord test fixtures."""

import copy
from datetime import datetime
from pathlib import Path

import evidence_fixtures as fixture_helpers
import pytest
from evidence_fixtures import (
    EvidenceFixtureRun,
    InvalidEvidenceFixture,
    array_evidence_submission,
    depth_boundary_evidence_documents,
    evidence_fixture_runs,
    evidence_v2_document,
    invalid_evidence_fixtures,
    repeated_run_submissions,
)

from incident_platform.evidence.loader import EvidenceValidationError, dump_evidence, parse_evidence
from incident_platform.evidence.model import EvidenceRecordV2
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.run import LoadedScenario
from incident_platform.scenario.scheduler import EvidenceSubmission
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

RUNS = evidence_fixture_runs()


def _run_id(run: EvidenceFixtureRun) -> str:
    return f"{run.scenario_id}-{run.condition}"


def _by_evidence_id(
    run: EvidenceFixtureRun,
) -> dict[str, tuple[EvidenceSubmission, dict[str, object]]]:
    return {
        str(document["evidence_id"]): (submission, document)
        for submission, document in zip(run.submissions, run.documents, strict=True)
    }


def test_fixture_runs_cover_every_committed_family_condition_cell() -> None:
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


def test_fixture_builder_rejects_oracle_loader_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_loader = fixture_helpers.load_scenario_run

    def load_clean_variant_instead(
        root: Path,
        scenario_id: str,
        scenario_version: str,
        _condition: EvidenceVariant,
    ) -> LoadedScenario:
        return original_loader(root, scenario_id, scenario_version, "clean")

    monkeypatch.setattr(fixture_helpers, "load_scenario_run", load_clean_variant_instead)
    with pytest.raises(
        AssertionError,
        match="loaded delivery stream does not match the generated variant oracle",
    ):
        fixture_helpers.evidence_fixture_runs()


@pytest.mark.parametrize("run", RUNS, ids=_run_id)
def test_matrix_projects_all_scenario_evidence_to_v2_losslessly(run: EvidenceFixtureRun) -> None:
    assert len(run.submissions) == len(run.documents)
    for submission, document in zip(run.submissions, run.documents, strict=True):
        record = parse_evidence(copy.deepcopy(document))
        assert isinstance(record, EvidenceRecordV2)
        assert dump_evidence(record) == document
        assert record.observed_at == submission.observed_at
        assert record.received_at == submission.received_at
        assert record.observed_at <= record.received_at
        assert record.raw_ref == submission.evidence_input.raw_ref
        assert tuple(step.model_dump(mode="json") for step in record.provenance) == tuple(
            step.model_dump(mode="json") for step in submission.evidence_input.provenance
        )
        assert record.derived_from_evidence_ids == ()
        if submission.evidence_input.quality is None:
            assert "quality" not in document
            assert record.quality is None
        else:
            assert record.quality is not None
            assert record.quality.to_dict() == submission.evidence_input.quality


def test_scenario_array_payload_and_quality_reach_wire_documents_as_arrays() -> None:
    submission = array_evidence_submission()
    document = evidence_v2_document(submission)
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


def test_depth_boundary_fixtures_cover_both_sides_of_the_limit() -> None:
    valid, invalid = depth_boundary_evidence_documents()
    assert dump_evidence(parse_evidence(valid)) == valid
    with pytest.raises(EvidenceValidationError) as caught:
        parse_evidence(invalid)
    assert [(item.code, item.loc) for item in caught.value.violations] == [
        ("INVALID_JSON_VALUE", ("payload",))
    ]


def test_repeated_run_fixture_preserves_evidence_but_changes_run_identity() -> None:
    first, second = repeated_run_submissions()
    assert {item.run_id for item in first} == {"fixture-repeat-a"}
    assert {item.run_id for item in second} == {"fixture-repeat-b"}
    assert [item.evidence_input for item in first] == [item.evidence_input for item in second]


@pytest.mark.parametrize("run", RUNS, ids=_run_id)
def test_variant_oracles_preserve_evidence_without_implying_semantics(run: EvidenceFixtureRun) -> None:
    evidence = _by_evidence_id(run)
    if run.condition == "clean":
        assert len(evidence) == len(run.documents)
    elif run.condition == "missing":
        assert all(evidence_id not in evidence for evidence_id in run.oracle.omitted_evidence_ids)
    elif run.condition == "duplicate":
        for event_id, evidence_id in run.oracle.redelivery_events:
            redelivery = next(s for s in run.submissions if s.event_id == event_id)
            original = next(
                s
                for s in run.submissions
                if s.evidence_input.evidence_id == evidence_id and s.event_id != event_id
            )
            assert redelivery.evidence_input == original.evidence_input
    elif run.condition == "conflicting":
        for evidence_id, conflicts_with in run.oracle.unresolved_conflicts:
            assert evidence_id in evidence
            assert conflicts_with
            assert evidence[evidence_id][1]["derived_from_evidence_ids"] == []
    elif run.condition == "stale_irrelevant":
        assert {evidence_id for evidence_id, _ in run.oracle.flagged_evidence} <= evidence.keys()


def test_delayed_records_keep_observation_and_reception_distinct() -> None:
    runs_by_key = {(run.scenario_id, run.condition): run for run in RUNS}
    for delayed in (run for run in RUNS if run.condition == "delayed"):
        clean = runs_by_key[(delayed.scenario_id, "clean")]
        clean_by_id = _by_evidence_id(clean)
        delayed_by_id = _by_evidence_id(delayed)
        for evidence_id, delay_ms in delayed.oracle.delayed_evidence:
            clean_submission, _ = clean_by_id[evidence_id]
            delayed_submission, _ = delayed_by_id[evidence_id]
            assert clean_submission.observed_at == delayed_submission.observed_at
            received_delta = (
                datetime.fromisoformat(delayed_submission.received_at)
                - datetime.fromisoformat(clean_submission.received_at)
            )
            assert received_delta.total_seconds() * 1000 == delay_ms


@pytest.mark.parametrize("fixture", invalid_evidence_fixtures(), ids=lambda fixture: fixture.name)
def test_invalid_evidence_fixtures_fail_with_reproducible_structured_codes(
    fixture: InvalidEvidenceFixture,
) -> None:
    for _ in range(2):
        with pytest.raises(EvidenceValidationError) as caught:
            parse_evidence(copy.deepcopy(fixture.document))
        assert tuple(violation.code for violation in caught.value.violations) == fixture.expected_codes


def test_unresolved_lineage_is_traceability_not_semantic_support() -> None:
    document = copy.deepcopy(RUNS[0].documents[0])
    document["derived_from_evidence_ids"] = ["ev-not-in-this-fixture"]
    record = parse_evidence(document)
    assert isinstance(record, EvidenceRecordV2)
    assert record.derived_from_evidence_ids == ("ev-not-in-this-fixture",)
