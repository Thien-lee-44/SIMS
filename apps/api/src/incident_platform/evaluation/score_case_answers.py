"""Check run decisions and evidence against the selected case answers."""

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from io import StringIO

from incident_platform.evaluation.case_answer_files import (
    CASE_ANSWER_KIND,
    DRAFT_ANSWER,
    SourceCheckedCaseAnswer,
    case_answer_source_issues,
)
from incident_platform.evaluation.metrics import (
    ANSWER_ATTEMPT_MISMATCH,
    EMPTY_COMPLETION_CODE,
    VALID_OUTCOME,
    RunToScore,
    ScoringInputError,
    _availability,
    _cell,
    _matched_conflicts,
    _ratio,
    _recall,
    _Scores,
)
from incident_platform.evaluation.read_expected_answers import ExpectedAnswerError
from incident_platform.output import (
    OutputContext,
    StructuredOutput,
    validate_structured_output,
)
from incident_platform.output.validator import (
    BASIC_OUTPUT_CHECK_ID,
    INVALID_OUTPUT_FAILURE_CLASS,
)
from incident_platform.scenario.catalog import ValidatedCatalog

CASE_ANSWER_METRIC_RULE = "case_answer_scoring"
DECISION_SCORE_SCOPE = "decision_type"


@dataclass(frozen=True, slots=True)
class CaseAnswerScore:
    """One CSV row per executed attempt, scorable or not."""

    run_id: str
    retry_of_run_id: str | None
    suite_id: str
    batch_id: str
    config_id: str
    configuration: str
    config_hash: str | None
    comparison_inputs_hash: str | None
    scenario_id: str
    scenario_input_id: str
    scenario_instance_id: str
    evidence_variant: str
    repetition_index: int
    incident_id: str
    delivered_evidence_ids: str  # sorted, ";"-separated: the attempt's input identity
    answer_kind: str
    annotation_status: str
    score_scope: str
    scoring_rule: str
    validator_id: str | None
    output_kind: str | None
    expected_decision: str  # used to score handoffs
    outcome: str  # "valid" or the attempt's failure class
    violation_codes: str  # sorted, ";"-separated, for invalid_output
    scorable: bool
    recommended_decision: str | None
    run_status: str | None
    decision_correctness: float | None
    evidence_grounding_precision: float | None
    evidence_grounding_recall: float | None
    conflict_precision: float | None
    conflict_recall: float | None
    missing_information_detected: bool | None
    missing_information_detection_correct: float | None
    duration_ms: int | None
    duration_availability: str
    provider_latency_ms: int | None
    provider_latency_availability: str
    input_tokens: int | None
    input_tokens_availability: str
    output_tokens: int | None
    output_tokens_availability: str
    agent_calls: int | None
    agent_calls_availability: str
    llm_calls: int | None
    llm_calls_availability: str
    tool_calls: int | None
    tool_calls_availability: str
    retrieval_calls: int | None
    retrieval_calls_availability: str


def score_extended_case_attempt(
    case_answer: SourceCheckedCaseAnswer,
    scored_attempt: RunToScore,
    *,
    catalog: ValidatedCatalog | None = None,
) -> CaseAnswerScore:
    """Score one run against the expected answer for the same case.

    Keep failed runs in the report with their failure class. Reject conflicting inputs.
    """
    # Revalidated: model_construct/model_copy results skip validation.
    expected_answer = SourceCheckedCaseAnswer.model_validate(case_answer.model_dump())
    attempt = RunToScore.model_validate(scored_attempt)
    _require_same_instance(expected_answer, attempt)
    if catalog is None:
        raise ScoringInputError("ANSWER_CONTEXT_REQUIRED", "Scoring requires the catalog for the extended test cases.")
    violations = case_answer_source_issues(expected_answer, catalog)
    if violations:
        raise ExpectedAnswerError(tuple(violations))
    if attempt.failure_class is not None and attempt.failure_class != INVALID_OUTPUT_FAILURE_CLASS:
        return _row(expected_answer, attempt, outcome=attempt.failure_class, validated=False)
    if attempt.raw_output is None:  # invalid_output without text (RunToScore guarantees)
        return _row(
            expected_answer,
            attempt,
            outcome=INVALID_OUTPUT_FAILURE_CLASS,
            validated=False,
            codes=EMPTY_COMPLETION_CODE,
        )
    context = OutputContext(
        run_id=attempt.run_id,
        incident_id=attempt.incident_id,
        state_version=attempt.state_version,
        delivered_evidence_ids=attempt.delivered_evidence_ids,
        max_raw_output_chars=attempt.max_raw_output_chars,
    )
    result = validate_structured_output(attempt.raw_output, context)
    if result.is_valid != (attempt.failure_class is None):
        raise ScoringInputError(
            "VALIDATION_DISAGREEMENT",
            "the RunRecord's validation outcome differs from the scorer's validator",
        )
    if result.output is None:
        codes = ";".join(sorted({violation.code for violation in result.violations}))
        return _row(
            expected_answer, attempt, outcome=INVALID_OUTPUT_FAILURE_CLASS, validated=True, codes=codes
        )
    return _row(
        expected_answer,
        attempt,
        outcome=VALID_OUTCOME,
        validated=True,
        output=result.output,
        scores=_scores(expected_answer, result.output),
    )


def _require_same_instance(expected_answer: SourceCheckedCaseAnswer, attempt: RunToScore) -> None:
    for field in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(expected_answer, field) != getattr(attempt, field):
            raise ScoringInputError(
                ANSWER_ATTEMPT_MISMATCH, f"The expected answer and run differ in {field}."
            )


def _scores(expected_answer: SourceCheckedCaseAnswer, output: StructuredOutput) -> _Scores:
    cited = {citation.evidence_id for _, citation in output.cited_evidence()}
    matched = _matched_conflicts(output, expected_answer.expected_conflicts)
    detected = bool(output.mandatory_missing_information)
    grounding_precision, grounding_recall = _grounding_metrics(expected_answer, cited)
    return _Scores(
        recommended_decision=output.recommended_decision,
        run_status=output.outcome.status,
        decision_correctness=float(
            output.recommended_decision == expected_answer.expected_decision
            and output.outcome.status == expected_answer.expected_end_status
        ),
        evidence_grounding_precision=grounding_precision,
        evidence_grounding_recall=grounding_recall,
        conflict_precision=_ratio(
            matched, len(output.unresolved_conflicts), expected=len(expected_answer.expected_conflicts)
        ),
        conflict_recall=_recall(matched, len(expected_answer.expected_conflicts)),
        missing_information_detected=detected,
        missing_information_detection_correct=float(detected == expected_answer.expects_missing_information),
    )


def _grounding_metrics(
    expected_answer: SourceCheckedCaseAnswer,
    cited: set[str],
) -> tuple[float, float]:
    group_for = {
        evidence_id: index
        for index, group in enumerate(expected_answer.evidence_equivalence_groups)
        for evidence_id in group
    }
    if not cited <= group_for.keys():
        raise ScoringInputError(
            "ANSWER_EQUIVALENCE_CITATION_UNKNOWN",
            "A cited evidence ID is missing from the expected answer groups.",
        )
    cited_groups = {group_for[evidence_id] for evidence_id in cited}
    relevant_groups = {group_for[evidence_id] for evidence_id in expected_answer.relevant_evidence_ids}
    required_groups = {group_for[evidence_id] for evidence_id in expected_answer.required_evidence_ids}
    return (
        _ratio(
            len(cited_groups & relevant_groups),
            len(cited_groups),
            expected=len(relevant_groups),
        ),
        _recall(len(cited_groups & required_groups), len(required_groups)),
    )


def _row(
    expected_answer: SourceCheckedCaseAnswer,
    attempt: RunToScore,
    *,
    outcome: str,
    validated: bool,
    codes: str = "",
    output: StructuredOutput | None = None,
    scores: _Scores | None = None,
) -> CaseAnswerScore:
    scores = scores or _Scores()
    return CaseAnswerScore(
        run_id=attempt.run_id,
        retry_of_run_id=attempt.retry_of_run_id,
        suite_id=attempt.suite_id,
        batch_id=attempt.batch_id,
        config_id=attempt.config_id,
        configuration=attempt.configuration,
        config_hash=attempt.config_hash,
        comparison_inputs_hash=attempt.comparison_inputs_hash,
        scenario_id=attempt.scenario_id,
        scenario_input_id=attempt.scenario_input_id,
        scenario_instance_id=attempt.scenario_instance_id,
        evidence_variant=attempt.evidence_variant,
        repetition_index=attempt.repetition_index,
        incident_id=attempt.incident_id,
        delivered_evidence_ids=";".join(sorted(attempt.delivered_evidence_ids)),
        answer_kind=expected_answer.schema_id,
        annotation_status=expected_answer.annotation_status,
        score_scope=DECISION_SCORE_SCOPE,
        scoring_rule=CASE_ANSWER_METRIC_RULE,
        validator_id=BASIC_OUTPUT_CHECK_ID if validated else None,
        output_kind=output.schema_id if output is not None else None,
        expected_decision=expected_answer.expected_decision,
        outcome=outcome,
        violation_codes=codes,
        scorable=output is not None,
        recommended_decision=scores.recommended_decision,
        run_status=scores.run_status,
        decision_correctness=scores.decision_correctness,
        evidence_grounding_precision=scores.evidence_grounding_precision,
        evidence_grounding_recall=scores.evidence_grounding_recall,
        conflict_precision=scores.conflict_precision,
        conflict_recall=scores.conflict_recall,
        missing_information_detected=scores.missing_information_detected,
        missing_information_detection_correct=scores.missing_information_detection_correct,
        duration_ms=attempt.duration_ms,
        duration_availability=_availability(attempt.duration_ms),
        provider_latency_ms=attempt.provider_latency_ms,
        provider_latency_availability=_availability(attempt.provider_latency_ms),
        input_tokens=attempt.input_tokens,
        input_tokens_availability=_availability(attempt.input_tokens),
        output_tokens=attempt.output_tokens,
        output_tokens_availability=_availability(attempt.output_tokens),
        agent_calls=attempt.agent_calls,
        agent_calls_availability=_availability(attempt.agent_calls),
        llm_calls=attempt.llm_calls,
        llm_calls_availability=_availability(attempt.llm_calls),
        tool_calls=attempt.tool_calls,
        tool_calls_availability=_availability(attempt.tool_calls),
        retrieval_calls=attempt.retrieval_calls,
        retrieval_calls_availability=_availability(attempt.retrieval_calls),
    )


def format_draft_scores_csv(
    rows: Iterable[CaseAnswerScore], *, include_draft_annotations: bool
) -> str:
    """Internal arithmetic export only; actual reporting uses the installed review gate."""
    checked = tuple(rows)
    if not include_draft_annotations:
        raise ScoringInputError(
            "DRAFT_SCORES_NOT_REPORTABLE", "Use the checked answer review to score these rows."
        )
    if any(
        type(row) is not CaseAnswerScore
        or row.scoring_rule != CASE_ANSWER_METRIC_RULE
        or row.answer_kind != CASE_ANSWER_KIND
        or row.score_scope != DECISION_SCORE_SCOPE
        or row.annotation_status != DRAFT_ANSWER
        for row in checked
    ):
        raise ScoringInputError(
            "ANSWER_METRIC_RULE_MISMATCH", "Export requires rows scored against the checked answers."
        )
    if len({row.run_id for row in checked}) != len(checked):
        raise ScoringInputError("DUPLICATE_RUN_ID", "an attempt must not be counted twice")
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(CaseAnswerScore)])
    writer.writeheader()
    for row in sorted(checked, key=lambda row: row.run_id):
        writer.writerow({key: _cell(value) for key, value in asdict(row).items()})
    return output.getvalue()
