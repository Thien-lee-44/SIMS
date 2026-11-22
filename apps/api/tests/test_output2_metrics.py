"""Hand-checkable arithmetic and real retained DEV quorum; simulated execution only."""

import json
from pathlib import Path
from typing import Any, Literal

import pytest
import test_draft_gold_metrics as gold
from test_acceptance_archive import acceptance_plan
from test_pinned_output_acceptance import Adapter, Assessor, binding
from test_retained_development_reviews import RETAINED, RetainedSource
from test_source_bound_batch_archive import env

from incident_platform.evaluation.full_output_analysis import (
    ReviewSelection,
    advisor_summary,
    load_output2_analysis,
    score_output2_archive,
    serialize_output2_analysis,
)
from incident_platform.evaluation.gold import gold_case_path
from incident_platform.experiments.acceptance_archive import AcceptanceFileCheckpointStore
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.full_acceptance import FullAcceptanceBinding
from incident_platform.experiments.paired_checkpoint import CommittedCheckpoint
from incident_platform.experiments.paired_execution import execute_frozen_batch
from incident_platform.experiments.paired_plan import FrozenExecutionPlan

# Tests deliberately corrupt heterogeneous input mappings at the public API boundary.
Inputs = dict[str, Any]
Completed = tuple[FrozenExecutionPlan, CommittedCheckpoint, FullAcceptanceBinding]


def reviewed_inputs() -> Inputs:
    return {
        "catalog": gold.CATALOG,
        "gold_sources": {key: (gold.GOLD_ROOT / gold_case_path(case)).read_bytes()
                      for key, case in gold.PACKAGE.cases.items()},
        "scenario_sources": {(s.base.scenario_id, s.base.scenario_version):
                          (gold.REPO / "scenarios" / s.path).read_bytes() for s in gold.CATALOG},
        "selection": ReviewSelection(review_ids=tuple(RETAINED), rubric_version="dev-gold-content-r1",
                                  content_author_ids=frozenset({"lehoangluan1"})),
        "review_source": RetainedSource(), "scope": "simulated_engineering",
    }


@pytest.mark.parametrize("status", ["supported", "uncertain"])
async def test_fresh_scoring_separates_candidate_content_and_effective_handoff(
    tmp_path: Path, status: Literal["supported", "uncertain"],
) -> None:
    frozen, adapter, assessor = acceptance_plan(), Adapter(), Assessor(status)
    acceptance = binding(assessor)
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=AcceptanceFileCheckpointStore(
            tmp_path / "authority", acceptance=acceptance),
        bundle_directory=tmp_path / "bundles", acceptance=acceptance,
    )
    before = len(assessor.calls)
    report = await score_output2_archive(head.directory, acceptance=acceptance,
                                         expected_plan=frozen, **reviewed_inputs())
    assert len(assessor.calls) == before + 2
    assert len(adapter.received) == 2  # Scoring makes no reasoning calls.
    assert len(report.attempts) == 2 and len(report.pairs) == 1
    for row in report.attempts:
        assert row.application_outcome == "human_handoff"
        assert row.effective_decision == "human_handoff"
        assert row.application_outcome_correctness == 0  # clean gold expects action
        assert row.raw_candidate_diagnostics.scores.evidence_precision == 1
        assert row.raw_candidate_diagnostics.scores.evidence_recall == 1
        assert row.record.usage.agent_calls.value == 1
        assert row.record.usage.provider_cost.amount is None
        assert row.gold_review_status == "draft"
        if status == "supported":
            assert row.accepted_content.scores == row.raw_candidate_diagnostics.scores
        else:
            assert row.accepted_content.scores is None
            assert row.accepted_content.unavailable_reason == "no_accepted_output_content"
    summary = report.engineering_summary
    assert summary.handoff_fp == 2 and summary.handoff_tp == summary.handoff_fn == 0
    assert summary.handoff_precision == summary.handoff_f1 == 0
    assert summary.handoff_recall == 1  # no expected handoffs in this subset
    assert summary.paired_mean_difference == summary.paired_median_difference == 0
    assert len(report.review_references) == 2
    assert load_output2_analysis(serialize_output2_analysis(report)) == report
    visible = advisor_summary(report)
    assert visible["model_quality"] == "not_established"
    assert "accuracy" not in json.dumps(visible) and "correctness" not in json.dumps(visible)
    assessor.status = "unsupported" if status == "supported" else "supported"
    with pytest.raises(ExportIntegrityError, match="fresh acceptance"):
        await score_output2_archive(head.directory, acceptance=acceptance, **reviewed_inputs())


async def test_invalid_attempts_are_retained_and_no_candidate_is_promoted(tmp_path: Path) -> None:
    frozen, adapter, acceptance = acceptance_plan(), Adapter(invalid=True), binding()
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=AcceptanceFileCheckpointStore(
            tmp_path / "authority", acceptance=acceptance),
        bundle_directory=tmp_path / "bundles", acceptance=acceptance,
    )
    report = await score_output2_archive(head.directory, acceptance=acceptance, **reviewed_inputs())
    assert report.engineering_summary.final_executed_attempts == 2
    assert report.engineering_summary.application_outcome_correctness == 0
    for row in report.attempts:
        assert row.record.failure_class == "invalid_output"
        assert row.effective_decision is None
        assert row.raw_candidate_diagnostics.scores is row.accepted_content.scores is None


@pytest.fixture
async def completed(tmp_path: Path) -> Completed:
    frozen, adapter, acceptance = acceptance_plan(), Adapter(), binding()
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=AcceptanceFileCheckpointStore(
            tmp_path / "authority", acceptance=acceptance),
        bundle_directory=tmp_path / "bundles", acceptance=acceptance,
    )
    return frozen, head, acceptance


@pytest.mark.parametrize("source", ["gold_sources", "scenario_sources", "review"])
async def test_reviewed_bytes_must_still_match(completed: Completed, source: str) -> None:
    from incident_platform.evaluation.development_review import ReviewInputError
    _, head, acceptance = completed
    inputs = reviewed_inputs()
    if source == "review":
        inputs["selection"] = inputs["selection"].model_copy(update={"review_ids": ("absent-a", "absent-b")})
    else:
        mapping = inputs[source]
        mapping[next(iter(mapping))] += b"\n"
    with pytest.raises(ReviewInputError, match="REVIEW_UNAVAILABLE|REVIEW_SOURCE_DIGEST"):
        await score_output2_archive(head.directory, acceptance=acceptance, **inputs)


@pytest.mark.parametrize("count", [0, 1])
async def test_unexecuted_matrix_retained_without_fabricating_scores(
    tmp_path: Path, completed: Completed, count: int,
) -> None:
    from incident_platform.experiments.acceptance_archive import write_acceptance_export
    frozen, head, acceptance = completed
    partial = tmp_path / "partial"
    await write_acceptance_export(
        partial, acceptance=acceptance, plan=frozen, catalog=gold.CATALOG,
        attempts=head.verified.attempts[:count], export_id="partial",
        created_at="2026-01-01T00:00:00Z",
    )
    report = await score_output2_archive(partial, acceptance=acceptance, **reviewed_inputs())
    assert len(report.attempts) == count
    assert len(report.missing_or_unexecuted) == 2 - count
    assert report.engineering_summary.paired_mean_difference is None
    assert report.pairs[0].application_outcome_difference_b2_minus_b1 is None
    if not count:
        assert report.engineering_summary.application_outcome_correctness is None
        assert report.engineering_summary.handoff_precision is None


async def test_retry_lineage_and_uncommitted_retry_not_final(tmp_path: Path) -> None:
    from incident_platform.experiments.acceptance_archive import write_acceptance_export
    from incident_platform.experiments.paired_execution import _unknown_usage
    from incident_platform.experiments.paired_plan import FrozenExecutionPlan, ReservedAttempt
    from incident_platform.experiments.records import RetryPolicy
    from incident_platform.inference import FakeInferenceAdapter, FakeReply, ProviderError

    document = acceptance_plan().model_dump(mode="python", exclude_unset=True)
    document["pilot_plan"]["common_factors"]["inference"]["retry"] = RetryPolicy(
        policy_version="fixture-retry-r1", max_attempts=2, retry_on=("provider_error",),
    ).model_dump()
    frozen, acceptance = FrozenExecutionPlan.model_validate(document), binding()
    adapter = FakeInferenceAdapter([
        FakeReply(error=ProviderError(provider_code="fixture")),
        FakeReply(completion_text="{}"), FakeReply(completion_text="{}"),
    ])
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=AcceptanceFileCheckpointStore(
            tmp_path / "authority", acceptance=acceptance),
        bundle_directory=tmp_path / "bundles", acceptance=acceptance,
    )
    report = await score_output2_archive(head.directory, acceptance=acceptance, **reviewed_inputs())
    assert len(report.attempts) == 3
    assert sum(r.final_retry_tip for r in report.attempts) == 2
    assert sum(r.record.usage.llm_calls.value for r in report.attempts) == 3
    assert {r.record.failure_class for r in report.attempts} == {"provider_error", "invalid_output"}
    assert report.offline_check_usage == "not_measured_not_in_historical_usage"
    parent = head.verified.attempts[0]
    pending = tmp_path / "pending"
    await write_acceptance_export(
        pending, acceptance=acceptance, plan=frozen, catalog=gold.CATALOG, attempts=(parent,),
        export_id="pending", created_at="2026-01-01T00:00:00Z",
        in_flight=ReservedAttempt(
            run_id="pending-retry", trace_id="pending-trace", config_id=parent.record.config_id,
            retry_of_run_id=parent.record.run_id, usage=_unknown_usage(),
        ),
    )
    waiting = await score_output2_archive(pending, acceptance=acceptance, **reviewed_inputs())
    assert waiting.in_flight is not None
    assert waiting.engineering_summary.final_executed_attempts == 0
    assert not waiting.attempts[0].final_retry_tip
    assert waiting.engineering_summary.paired_mean_difference is None


async def test_hand_calculable_content_matching_and_candidate_decision(completed: Completed) -> None:
    """Synthetic formula fixtures are not new reviewed gold or accepted runtime outputs."""
    from dataclasses import replace

    from incident_platform.evaluation.full_output_analysis import _attempt_score, _content_scores
    from incident_platform.evaluation.gold import GoldConflict
    from incident_platform.output.full_io import parse_full_output
    _, head, _ = completed
    attempt = head.verified.attempts[0]
    original = attempt.acceptance.result.output
    case = gold.PACKAGE.case_for("fire-smoke-room-01.clean", "r2")
    ids = case.required_evidence_ids[:3]
    assert len(ids) == 3
    document = original.model_dump(mode="json", exclude_unset=True)
    reference = document["assessment"]["claims"][0]["evidence_refs"][0]
    document["assessment"]["claims"][0]["evidence_refs"] = []
    document["unresolved_conflicts"] = [
        {"conflict_id": f"synthetic-{index}", "propositions": ["a", "b"],
         "evidence_refs": [{**reference, "evidence_id": eid} for eid in selected]}
        for index, selected in enumerate((ids, ids[:2]))
    ]
    oracle = case.model_copy(update={
        "expected_conflicts": (
            GoldConflict(conflict_id="gold-a", evidence_ids_a=(ids[0],), evidence_ids_b=(ids[1],)),
            GoldConflict(conflict_id="gold-b", evidence_ids_a=(ids[0],), evidence_ids_b=(ids[2],)),
        ),
    })
    scored = _content_scores(parse_full_output(document), oracle)
    assert scored.conflict_precision == scored.conflict_recall == 1
    assert scored.evidence_precision == 1
    assert scored.evidence_recall == 3 / len(case.required_evidence_ids)
    document["unresolved_conflicts"].append(document["unresolved_conflicts"][0] | {"conflict_id": "extra"})
    assert _content_scores(parse_full_output(document), oracle).conflict_precision == 2 / 3
    document["unresolved_conflicts"] = []
    assert _content_scores(parse_full_output(document), oracle).conflict_recall == 0
    assert _content_scores(parse_full_output(document), case).evidence_precision == 0
    assert _content_scores(parse_full_output(document), case).conflict_precision == 1
    document["recommended_decision"] = "request_information"
    document["terminal"]["status"] = "information_required"
    document["terminal"]["operator_decision_requested"] = None
    document["mandatory_missing_information"] = [{
        "missing_information_id": "arithmetic-only", "question": "fixture?",
        "required_by": "arithmetic-only", "evidence_refs": [],
    }]
    candidate = parse_full_output(document)
    fallback = replace(attempt.acceptance.result, outcome="human_handoff", output=None)
    arithmetic_attempt = replace(
        attempt, acceptance=replace(attempt.acceptance, result=fallback),
        artifacts=replace(attempt.artifacts, raw_output=candidate.model_dump_json()),
    )
    row = _attempt_score(arithmetic_attempt, case, "0" * 64, final=True)
    assert row.effective_decision == "human_handoff"
    assert row.raw_candidate_diagnostics.scores.candidate_decision == "request_information"
    assert row.raw_candidate_diagnostics.scores.missing_information_detected
    assert row.accepted_content.scores is None
    information = replace(fallback, outcome="information_required", output=candidate)
    arithmetic_attempt = replace(arithmetic_attempt,
                                 acceptance=replace(attempt.acceptance, result=information))
    assert _attempt_score(arithmetic_attempt, case, "0" * 64, final=True).effective_decision == "request_information"


@pytest.mark.parametrize("change", ["shared", "seed", "observed", "unresolved", "missing", "duplicate"])
async def test_pair_values_not_hashes_and_unknown_not_comparable(
    completed: Completed, change: str,
) -> None:
    """Hand fixtures exercise pairing; only public scorer can establish source validation."""
    from incident_platform.evaluation.development_review import ReviewInputError
    from incident_platform.evaluation.full_output_analysis import _pairs
    from incident_platform.experiments.records import FactorReference
    _, head, acceptance = completed
    report = await score_output2_archive(head.directory, acceptance=acceptance, **reviewed_inputs())
    left, right = report.configs
    rows = report.attempts
    if change == "shared":
        right = right.model_copy(update={"common_factors": right.common_factors.model_copy(update={
            "tool_registry": FactorReference.resolved("changed", "r1"),
        })})
    elif change == "seed":
        right = right.model_copy(update={"randomness": right.randomness.model_copy(update={
            "seed_policy": "changed",
        })})
    elif change == "observed":
        rows = tuple(row.model_copy(update={"record": row.record.model_copy(update={
            "seed_support": "unknown" if row.record.configuration == "B2" else "supported",
        })}) for row in rows)
    elif change == "unresolved":
        factor = FactorReference(status="unresolved", identity=None, version=None, reason="not selected")
        left, right = (c.model_copy(update={"common_factors": c.common_factors.model_copy(update={
            "tool_registry": factor,
        })}) for c in (left, right))
    elif change == "missing":
        pair = _pairs((left,), rows)[0]
        assert pair.factor_status == "missing_cell"
        assert pair.b2_config_id is pair.b2_run_id is None
        return
    elif change == "duplicate":
        with pytest.raises(ReviewInputError, match="ANALYSIS_DUPLICATE_CELL"):
            _pairs((left, right, left), rows)
        return
    pair = _pairs((left, right), rows)[0]
    if change == "unresolved":
        assert pair.factor_status == "unverified"
        assert pair.application_outcome_difference_b2_minus_b1 == 0
    else:
        assert pair.factor_status == "not_comparable"
        assert pair.application_outcome_difference_b2_minus_b1 is None


@pytest.mark.parametrize("mutation", ["version", "family", "not_object", "duplicate_key"])
async def test_exact_analysis_envelope(completed: Completed, mutation: str) -> None:
    from incident_platform.contracts.envelope import EnvelopeError
    from incident_platform.contracts.strict_json import InvalidJsonError
    from incident_platform.evaluation.development_review import ReviewInputError
    _, head, acceptance = completed
    report = await score_output2_archive(head.directory, acceptance=acceptance, **reviewed_inputs())
    document = json.loads(serialize_output2_analysis(report))
    if mutation == "version":
        document["schema_version"] = "1.1.0"
    elif mutation == "family":
        document["schema_id"] = "pilot_analysis"
    elif mutation == "not_object":
        document = []
    raw = json.dumps(document)
    if mutation == "duplicate_key":
        raw = '{"schema_id":"output2_dev_analysis","schema_id":"output2_dev_analysis"}'
    with pytest.raises((EnvelopeError, InvalidJsonError, ReviewInputError)):
        load_output2_analysis(raw)


async def test_duplicate_equivalence_and_source_binding(completed: Completed) -> None:
    from dataclasses import replace

    from pydantic import ValidationError

    from incident_platform.evaluation.development_review import ReviewInputError
    from incident_platform.evaluation.full_output_analysis import (
        ContentLane,
        _bind_reviewed_sources,
        _content_scores,
    )
    from incident_platform.output.full_io import parse_full_output

    _, head, acceptance = completed
    inputs = reviewed_inputs()
    bad = dict(inputs)
    bad["gold_sources"] = dict(inputs["gold_sources"])
    key = next(iter(bad["gold_sources"]))
    bad["gold_sources"][key] = bytearray(bad["gold_sources"][key])
    with pytest.raises(TypeError, match="original bytes"):
        await score_output2_archive(head.directory, acceptance=acceptance, **bad)
    with pytest.raises(ValidationError, match="unavailable content"):
        ContentLane(scores=None, unavailable_reason=None)
    with pytest.raises(ReviewInputError, match="REVIEW_ATTEMPT_CASE"):
        _bind_reviewed_sources(head.verified, gold.CATALOG, {})
    changed = dict(head.verified.content)
    source_path = f"sources/{head.verified.configs[0].config_id}.json"
    source = json.loads(changed[source_path])
    # Valid source shape and evidence identity, but a different source difficulty.
    source["difficulty"] = "complex"
    changed[source_path] = json.dumps(source).encode()
    with pytest.raises(ReviewInputError, match="ANALYSIS_SCENARIO_SOURCE"):
        _bind_reviewed_sources(replace(head.verified, content=changed), gold.CATALOG, gold.PACKAGE.cases)
    case = gold.PACKAGE.case_for("fire-smoke-room-01.duplicate", "r2")
    equivalence = next(group for group in case.evidence_equivalence_groups if len(group) > 1)
    output = head.verified.attempts[0].acceptance.result.output
    document = output.model_dump(mode="json", exclude_unset=True)
    ref = document["assessment"]["claims"][0]["evidence_refs"][0]
    document["assessment"]["claims"][0]["evidence_refs"] = [{**ref, "evidence_id": equivalence[0]}]
    one = _content_scores(parse_full_output(document), case)
    document["assessment"]["claims"][0]["evidence_refs"].append({**ref, "evidence_id": equivalence[1]})
    assert _content_scores(parse_full_output(document), case) == one


async def test_hand_calculable_summary_and_nonzero_paired_effect(completed: Completed) -> None:
    from incident_platform.evaluation.full_output_analysis import _summary

    _, head, acceptance = completed
    report = await score_output2_archive(head.directory, acceptance=acceptance, **reviewed_inputs())
    prototype = report.attempts[0]
    # Arithmetic-only population with all four confusion cells; never a run archive.
    rows = tuple(prototype.model_copy(update={
        "effective_decision": "human_handoff" if predicts else None,
        "expected_handoff": expected,
        "application_outcome_correctness": float(predicts == expected),
    }) for predicts, expected in ((True, True), (True, False), (False, True), (False, False)))
    pairs = tuple(report.pairs[0].model_copy(update={
        "application_outcome_difference_b2_minus_b1": value,
    }) for value in (1.0, -1.0, 1.0))
    summary = _summary(rows, pairs)
    assert (summary.handoff_tp, summary.handoff_fp, summary.handoff_fn, summary.handoff_tn) == (1, 1, 1, 1)
    assert summary.application_outcome_correctness == 0.5
    assert summary.handoff_precision == summary.handoff_recall == summary.handoff_f1 == 0.5
    assert summary.complete_declared_equal_pairs == 3
    assert summary.paired_mean_difference == pytest.approx(1 / 3)
    assert summary.paired_median_difference == 1


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
@pytest.mark.parametrize("raw_output", ["retained", "malformed"])
async def test_historical_failure_verification_never_scores_candidate_content(
    completed: Completed, outcome: Literal["failed", "cancelled"], raw_output: str,
) -> None:
    """Direct observation regression, not a fabricated or rehashed archive."""
    from dataclasses import replace

    from incident_platform.evaluation.full_output_analysis import _attempt_score, _summary
    from incident_platform.experiments.paired_records import RunRecordV3

    _, head, _ = completed
    original = head.verified.attempts[0]
    observed = original.acceptance
    assert observed is not None and observed.result is not None
    assert observed.result.verification is not None
    historical = replace(observed.result, outcome=outcome, output=None)
    fields = original.record.model_dump(mode="python", exclude_unset=True)
    fields.update(
        execution_status=outcome, terminal_outcome=None,
        failure_class="cancelled" if outcome == "cancelled" else "runner_error",
        failure_details={"reason": "synthetic historical observation"},
    )
    attempt = replace(
        original, record=RunRecordV3.model_validate(fields),
        acceptance=replace(observed, result=historical),
        artifacts=replace(original.artifacts, raw_output=(
            original.artifacts.raw_output if raw_output == "retained" else "not JSON"
        )),
    )
    case = gold.PACKAGE.case_for("fire-smoke-room-01.clean", "r2")
    row = _attempt_score(attempt, case, "0" * 64, final=True)
    assert row.application_outcome == outcome and row.effective_decision is None
    assert row.application_outcome_correctness == 0
    assert row.raw_candidate_diagnostics.scores is row.accepted_content.scores is None
    assert row.raw_candidate_diagnostics.unavailable_reason == "no_freshly_validated_candidate"
    assert row.accepted_content.unavailable_reason == "no_accepted_output_content"
    assert _summary((row,), ()).final_executed_attempts == 1
    assert _summary((row,), ()).application_outcome_correctness == 0
    assert attempt.acceptance.result.verification == observed.result.verification
    assert row.record.usage == original.record.usage
