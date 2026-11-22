"""ADR0022 explicit output1 pilot scoring for exact Gold3. Not an output2 adapter."""

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from io import StringIO

from incident_platform.evaluation.pilot_gold import DevelopmentGoldCaseV3, gold_catalog_violations_v3
from incident_platform.evaluation.gold import DevelopmentGoldValidationError
from incident_platform.evaluation.metrics import (
    EMPTY_COMPLETION_CODE,
    VALID_OUTCOME,
    PilotAttempt,
    ScoringInputError,
    _availability,
    _cell,
    _matched_conflicts,
    _ratio,
    _recall,
    _Scores,
)
from incident_platform.output import (
    INVALID_OUTPUT_FAILURE_CLASS,
    STRUCTURED_OUTPUT_VALIDATOR_VERSION,
    OutputContext,
    StructuredOutput,
    validate_structured_output,
)
from incident_platform.scenario.catalog import ValidatedCatalog

PILOT_METRIC_VERSION_V3 = "dev-pilot-metrics-r3"


@dataclass(frozen=True, slots=True)
class PilotMetricRowV3:
    """One CSV row per executed attempt, scorable or not."""

    run_id: str
    retry_of_run_id: str | None
    suite_id: str
    batch_id: str
    config_id: str
    configuration: str
    config_hash: str | None
    shared_factors_fingerprint: str | None
    scenario_id: str
    scenario_version: str
    scenario_instance_id: str
    evidence_variant: str
    repetition_index: int
    incident_id: str
    delivered_evidence_ids: str  # sorted, ";"-separated: the attempt's input identity
    gold_version: str
    annotation_status: str
    task_profile: str
    gold_schema_version: str
    metric_version: str
    validator_version: str | None
    output_schema_version: str | None
    expected_decision: str  # the gold's, for handoff precision/recall
    outcome: str  # "valid" or the attempt's failure class
    violation_codes: str  # sorted, ";"-separated, for invalid_output
    scorable: bool
    recommended_decision: str | None
    terminal_status: str | None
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


def score_attempt_v3(
    gold_case: DevelopmentGoldCaseV3,
    scored_attempt: PilotAttempt,
    *,
    metric_version: str | None = None,
    catalog: ValidatedCatalog | None = None,
) -> PilotMetricRowV3:
    """Score one attempt against the gold of its own scenario instance.

    A failed or invalid attempt is a non-scorable row with its failure class, never
    dropped (#77). Inputs that contradict each other raise `ScoringInputError`.
    """
    # Revalidated: model_construct/model_copy results skip validation.
    gold = DevelopmentGoldCaseV3.model_validate(gold_case)
    attempt = PilotAttempt.model_validate(scored_attempt)
    _require_same_instance(gold, attempt)
    expected_metric = _metric_revision(gold)
    if metric_version is not None and metric_version != expected_metric:
        raise ScoringInputError(
            "UNSUPPORTED_GOLD_METRIC_PAIR", "metric revision must match the exact gold model"
        )
    if catalog is None:
        raise ScoringInputError("GOLD_CONTEXT_REQUIRED", "v3 requires the explicit DEV8 catalog")
    violations = gold_catalog_violations_v3(gold, catalog)
    if violations:
        raise DevelopmentGoldValidationError(tuple(violations))
    if attempt.failure_class is not None and attempt.failure_class != INVALID_OUTPUT_FAILURE_CLASS:
        return _row(gold, attempt, outcome=attempt.failure_class, validated=False)
    if attempt.raw_output is None:  # invalid_output without text (PilotAttempt guarantees)
        return _row(
            gold,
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
            gold, attempt, outcome=INVALID_OUTPUT_FAILURE_CLASS, validated=True, codes=codes
        )
    return _row(
        gold,
        attempt,
        outcome=VALID_OUTCOME,
        validated=True,
        output=result.output,
        scores=_scores(gold, result.output),
    )


def _require_same_instance(gold: DevelopmentGoldCaseV3, attempt: PilotAttempt) -> None:
    for field in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(gold, field) != getattr(attempt, field):
            raise ScoringInputError(
                "GOLD_ATTEMPT_MISMATCH", f"the gold case and the attempt differ in {field}"
            )


def _scores(gold: DevelopmentGoldCaseV3, output: StructuredOutput) -> _Scores:
    cited = {citation.evidence_id for _, citation in output.cited_evidence()}
    matched = _matched_conflicts(output, gold.expected_conflicts)
    detected = bool(output.mandatory_missing_information)
    grounding_precision, grounding_recall = _grounding_metrics(gold, cited)
    return _Scores(
        recommended_decision=output.recommended_decision,
        terminal_status=output.terminal.status,
        decision_correctness=float(
            output.recommended_decision == gold.expected_decision
            and output.terminal.status == gold.expected_terminal_status
        ),
        evidence_grounding_precision=grounding_precision,
        evidence_grounding_recall=grounding_recall,
        conflict_precision=_ratio(
            matched, len(output.unresolved_conflicts), expected=len(gold.expected_conflicts)
        ),
        conflict_recall=_recall(matched, len(gold.expected_conflicts)),
        missing_information_detected=detected,
        missing_information_detection_correct=float(detected == gold.expects_missing_information),
    )


def _metric_revision(gold: DevelopmentGoldCaseV3) -> str:
    return PILOT_METRIC_VERSION_V3


def _grounding_metrics(
    gold: DevelopmentGoldCaseV3,
    cited: set[str],
) -> tuple[float, float]:
    group_for = {
        evidence_id: index
        for index, group in enumerate(gold.evidence_equivalence_groups)
        for evidence_id in group
    }
    if not cited <= group_for.keys():
        raise ScoringInputError(
            "GOLD_EQUIVALENCE_CITATION_UNKNOWN",
            "a cited delivered ID is outside the source-bound gold partition",
        )
    cited_groups = {group_for[evidence_id] for evidence_id in cited}
    relevant_groups = {group_for[evidence_id] for evidence_id in gold.relevant_evidence_ids}
    required_groups = {group_for[evidence_id] for evidence_id in gold.required_evidence_ids}
    return (
        _ratio(
            len(cited_groups & relevant_groups),
            len(cited_groups),
            expected=len(relevant_groups),
        ),
        _recall(len(cited_groups & required_groups), len(required_groups)),
    )


def _row(
    gold: DevelopmentGoldCaseV3,
    attempt: PilotAttempt,
    *,
    outcome: str,
    validated: bool,
    codes: str = "",
    output: StructuredOutput | None = None,
    scores: _Scores | None = None,
) -> PilotMetricRowV3:
    scores = scores or _Scores()
    return PilotMetricRowV3(
        run_id=attempt.run_id,
        retry_of_run_id=attempt.retry_of_run_id,
        suite_id=attempt.suite_id,
        batch_id=attempt.batch_id,
        config_id=attempt.config_id,
        configuration=attempt.configuration,
        config_hash=attempt.config_hash,
        shared_factors_fingerprint=attempt.shared_factors_fingerprint,
        scenario_id=attempt.scenario_id,
        scenario_version=attempt.scenario_version,
        scenario_instance_id=attempt.scenario_instance_id,
        evidence_variant=attempt.evidence_variant,
        repetition_index=attempt.repetition_index,
        incident_id=attempt.incident_id,
        delivered_evidence_ids=";".join(sorted(attempt.delivered_evidence_ids)),
        gold_version=gold.gold_version,
        annotation_status=gold.annotation_status,
        task_profile=gold.task_profile,
        gold_schema_version=gold.schema_version,
        metric_version=_metric_revision(gold),
        validator_version=STRUCTURED_OUTPUT_VALIDATOR_VERSION if validated else None,
        output_schema_version=output.schema_version if output is not None else None,
        expected_decision=gold.expected_decision,
        outcome=outcome,
        violation_codes=codes,
        scorable=output is not None,
        recommended_decision=scores.recommended_decision,
        terminal_status=scores.terminal_status,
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


def serialize_pilot_scores_v3_csv(
    rows: Iterable[PilotMetricRowV3], *, include_draft_annotations: bool
) -> str:
    """Internal arithmetic export only; actual reporting uses the installed review gate."""
    checked = tuple(rows)
    if not include_draft_annotations:
        raise ScoringInputError(
            "DRAFT_GOLD_NOT_REPORTABLE", "use the explicit automated DEV8 review entrypoint"
        )
    if any(
        type(row) is not PilotMetricRowV3
        or row.metric_version != PILOT_METRIC_VERSION_V3
        or row.gold_version != "dev-gold-r3"
        or row.gold_schema_version != "3.0.0"
        or row.task_profile != "pilot-decision-class-r1"
        or row.annotation_status != "draft"
        for row in checked
    ):
        raise ScoringInputError(
            "UNSUPPORTED_GOLD_METRIC_PAIR", "export requires exact v3 pilot rows"
        )
    if len({row.run_id for row in checked}) != len(checked):
        raise ScoringInputError("DUPLICATE_RUN_ID", "an attempt must not be counted twice")
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(PilotMetricRowV3)])
    writer.writeheader()
    for row in sorted(checked, key=lambda row: row.run_id):
        writer.writerow({key: _cell(value) for key, value in asdict(row).items()})
    return output.getvalue()
