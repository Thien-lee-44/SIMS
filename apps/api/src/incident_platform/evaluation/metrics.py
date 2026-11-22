"""Deterministic DEV-pilot scoring and CSV export (EVAL-05 pilot slice, issue #77).

Rows are built from trusted run metadata (a RunRecord), never from model output, and
the scorer runs the shared OUT-01 validator itself, so validation is the scoring gate
by construction (D6). Formulas: docs/evaluation/development-gold-and-pilot-metrics.md.
"""

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import astuple, dataclass, fields
from io import StringIO
from statistics import pvariance
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.evaluation.gold import (
    DevelopmentGoldCase,
    DevelopmentGoldCaseV2,
    DevelopmentGoldValidationError,
    GoldConflict,
    gold_catalog_violations_v2,
)
from incident_platform.output import (
    INVALID_OUTPUT_FAILURE_CLASS,
    STRUCTURED_OUTPUT_VALIDATOR_VERSION,
    OutputContext,
    StructuredOutput,
    validate_structured_output,
)
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.model import EvidenceVariant

PILOT_METRIC_VERSION = "dev-pilot-metrics-r1"
PILOT_METRIC_VERSION_V2 = "dev-pilot-metrics-r2"
Configuration = Literal["B1", "B2", "B3", "B4"]
NonNegativeInt = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]
PositiveInt = Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]
VALID_OUTCOME = "valid"
# Whether a stability group's attempts provably share their shared factors
# (experiment contract §4): one fingerprint for all of them, none recorded yet, or a
# mix, which is not comparable and is excluded from the aggregate (review of #89).
Comparability = Literal["comparable", "unverified", "not_comparable"]
# The B1 runner's violation code for a completed call without text: there is no raw
# output to validate, so the attempt is an unvalidated invalid_output row (review of
# #87/#89 integration). Must match experiments/runner.py.
EMPTY_COMPLETION_CODE = "EMPTY_COMPLETION"


class PilotAttempt(BaseModel):
    """Trusted facts about one executed attempt, taken from its RunRecord and trace."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    run_id: StableId
    retry_of_run_id: StableId | None
    # The batch and frozen configuration the attempt ran under (ExperimentConfig).
    suite_id: StableId
    batch_id: StableId
    config_id: StableId
    configuration: Configuration
    config_hash: StableId | None
    # RunRecord.shared_factors_fingerprint: every factor fixed across the batch
    # (§5.4, without the per-repetition seed). None while it is unavailable.
    shared_factors_fingerprint: StableId | None
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    repetition_index: PositiveInt
    incident_id: StableId
    state_version: StateVersion | None
    delivered_evidence_ids: Annotated[frozenset[StableId], Field(strict=True)]
    # RunRecord.failure_class; None for a completed attempt.
    failure_class: StableId | None
    # The completion text as the provider returned it; None when there was none.
    raw_output: StrictStr | None
    # The frozen InferenceLimits.max_output_chars of the attempt's configuration. The
    # scorer re-applies it, because raw output loaded after the run is not proven to
    # be the text the bounded port passed on (review of #89).
    max_raw_output_chars: PositiveInt
    # Experiment contract §5.1 keeps these apart: the measured wall-clock duration of
    # the attempt (RunRecord.duration_ms) and the provider-reported latency
    # (RunRecord.usage.provider_latency_ms). Neither stands in for the other.
    duration_ms: NonNegativeInt | None
    provider_latency_ms: NonNegativeInt | None
    input_tokens: NonNegativeInt | None
    output_tokens: NonNegativeInt | None
    # RunRecord.usage call counts (SDP §7.4 efficiency: agent and LLM calls). They are
    # outcomes, not drift (experiment contract §4); None when not reported.
    agent_calls: NonNegativeInt | None
    llm_calls: NonNegativeInt | None
    tool_calls: NonNegativeInt | None
    retrieval_calls: NonNegativeInt | None

    @model_validator(mode="after")
    def _check_attempt(self) -> Self:
        violations: list[ContractViolation] = []
        # An invalid_output attempt may have no text (an empty completion).
        if self.failure_class is None and self.raw_output is None:
            violations.append(
                ContractViolation(
                    "MISSING_RAW_OUTPUT", ("raw_output",), "a completed attempt keeps its output"
                )
            )
        if self.retry_of_run_id == self.run_id:
            violations.append(
                ContractViolation("SELF_RETRY", ("retry_of_run_id",), "a run cannot retry itself")
            )
        raise_violations(violations)
        return self


class ScoringInputError(ValueError):
    """The scorer's inputs disagree with each other; no score is produced."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class PilotMetricRow:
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
    gold_review_status: str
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


@dataclass(frozen=True, slots=True)
class _Scores:
    recommended_decision: str | None = None
    terminal_status: str | None = None
    decision_correctness: float | None = None
    evidence_grounding_precision: float | None = None
    evidence_grounding_recall: float | None = None
    conflict_precision: float | None = None
    conflict_recall: float | None = None
    missing_information_detected: bool | None = None
    missing_information_detection_correct: float | None = None


def score_attempt(
    gold_case: DevelopmentGoldCase | DevelopmentGoldCaseV2,
    scored_attempt: PilotAttempt,
    *,
    metric_version: str | None = None,
    catalog: ValidatedCatalog | None = None,
) -> PilotMetricRow:
    """Score one attempt against the gold of its own scenario instance.

    A failed or invalid attempt is a non-scorable row with its failure class, never
    dropped (#77). Inputs that contradict each other raise `ScoringInputError`.
    """
    # Revalidated: model_construct/model_copy results skip validation.
    gold: DevelopmentGoldCase | DevelopmentGoldCaseV2
    if isinstance(gold_case, DevelopmentGoldCaseV2):
        gold = DevelopmentGoldCaseV2.model_validate(gold_case)
    else:
        gold = DevelopmentGoldCase.model_validate(gold_case)
    attempt = PilotAttempt.model_validate(scored_attempt)
    _require_same_instance(gold, attempt)
    expected_metric = _metric_revision(gold)
    if metric_version is not None and metric_version != expected_metric:
        raise ScoringInputError(
            "UNSUPPORTED_GOLD_METRIC_PAIR", "metric revision must match the exact gold model"
        )
    if isinstance(gold, DevelopmentGoldCaseV2):
        if catalog is None:
            raise ScoringInputError(
                "GOLD_CONTEXT_REQUIRED", "v2 scoring requires the explicit selected catalog"
            )
        violations = gold_catalog_violations_v2(gold, catalog)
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


def _require_same_instance(
    gold: DevelopmentGoldCase | DevelopmentGoldCaseV2, attempt: PilotAttempt
) -> None:
    for field in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(gold, field) != getattr(attempt, field):
            raise ScoringInputError(
                "GOLD_ATTEMPT_MISMATCH", f"the gold case and the attempt differ in {field}"
            )


def _scores(gold: DevelopmentGoldCase | DevelopmentGoldCaseV2, output: StructuredOutput) -> _Scores:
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


def _metric_revision(gold: DevelopmentGoldCase | DevelopmentGoldCaseV2) -> str:
    return (
        PILOT_METRIC_VERSION_V2 if isinstance(gold, DevelopmentGoldCaseV2) else PILOT_METRIC_VERSION
    )


def _grounding_metrics(
    gold: DevelopmentGoldCase | DevelopmentGoldCaseV2,
    cited: set[str],
) -> tuple[float, float]:
    if isinstance(gold, DevelopmentGoldCaseV2):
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
    return (
        _ratio(
            len(cited & set(gold.relevant_evidence_ids)),
            len(cited),
            expected=len(gold.relevant_evidence_ids),
        ),
        _recall(len(cited & set(gold.required_evidence_ids)), len(gold.required_evidence_ids)),
    )


def _matched_conflicts(output: StructuredOutput, expected: tuple[GoldConflict, ...]) -> int:
    """One-to-one matching by evidence sides (D2): an output conflict can match a gold
    conflict when it cites at least one ID from each side. The size of a maximum
    matching is counted, so neither the order of the output conflicts nor their IDs
    changes the score (a greedy first-fit could miss a pairing)."""
    candidates = [
        [
            index
            for index, gold in enumerate(expected)
            if cited & set(gold.evidence_ids_a) and cited & set(gold.evidence_ids_b)
        ]
        for cited in (
            {citation.evidence_id for citation in conflict.evidence_refs}
            for conflict in output.unresolved_conflicts
        )
    ]
    owner: dict[int, int] = {}  # gold index -> output index

    def augment(output_index: int, seen: set[int]) -> bool:
        # Kuhn's augmenting path; the sizes here are a handful of conflicts.
        for gold_index in candidates[output_index]:
            if gold_index in seen:
                continue
            seen.add(gold_index)
            if gold_index not in owner or augment(owner[gold_index], seen):
                owner[gold_index] = output_index
                return True
        return False

    return sum(augment(index, set()) for index in range(len(candidates)))


def _ratio(hits: int, total: int, *, expected: int) -> float:
    # Precision: an empty answer is right only when nothing was expected.
    if total == 0:
        return 1.0 if expected == 0 else 0.0
    return hits / total


def _recall(hits: int, expected: int) -> float:
    return 1.0 if expected == 0 else hits / expected


def _row(
    gold: DevelopmentGoldCase | DevelopmentGoldCaseV2,
    attempt: PilotAttempt,
    *,
    outcome: str,
    validated: bool,
    codes: str = "",
    output: StructuredOutput | None = None,
    scores: _Scores | None = None,
) -> PilotMetricRow:
    scores = scores or _Scores()
    return PilotMetricRow(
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
        gold_review_status=gold.review_status,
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


def _availability(value: int | None) -> str:
    # Null means not reported; it is never turned into zero (contract §5.1).
    return "reported" if value is not None else "not_reported"


@dataclass(frozen=True, slots=True)
class StabilityRow:
    """Repeat stability of one (batch, configuration, scenario instance) group (D4)."""

    suite_id: str
    batch_id: str
    configuration: str
    scenario_id: str
    scenario_version: str
    scenario_instance_id: str
    evidence_variant: str
    gold_version: str
    gold_review_status: str
    metric_version: str
    # The OUT-01 rule version shared by the group's validated attempts; null when
    # none was validated.
    validator_version: str | None
    # The group's one shared-factors fingerprint; null unless `comparable`.
    shared_factors_fingerprint: str | None
    comparability: Comparability
    expected_repetitions: int
    attempts: int
    scorable_attempts: int
    complete: bool
    # Null for a `not_comparable` group: its attempts did not run under one set of
    # shared factors, so no stability or accuracy is aggregated from them.
    terminal_equivalence: float | None
    terminal_equivalence_valid_only: float | None
    decision_accuracy: float | None
    decision_correctness_variance: float | None


def summarize_stability(
    rows: Iterable[PilotMetricRow], *, expected_repetitions: int
) -> tuple[StabilityRow, ...]:
    """Summarize the final attempt of each repetition; retried attempts are superseded.

    Every final attempt counts: an invalid or failed one is its own outcome and is
    never correct, so a failure cannot raise stability or accuracy (D4).
    """
    if isinstance(expected_repetitions, bool) or expected_repetitions < 1:
        raise ValueError("expected_repetitions must be a positive integer")
    all_rows = tuple(rows)
    superseded = _validated_retry_targets(all_rows)
    groups: dict[tuple[str, ...], list[PilotMetricRow]] = defaultdict(list)
    for row in all_rows:
        if row.run_id not in superseded:
            # Rows from two batches never share a group, even with equal scenario and
            # repetition identities (experiment contract §4: the batch is part of the key).
            key = (
                row.suite_id,
                row.batch_id,
                row.configuration,
                row.scenario_id,
                row.scenario_version,
                row.scenario_instance_id,
            )
            groups[key].append(row)
    return tuple(
        _stability_row(group, expected_repetitions) for _, group in sorted(groups.items())
    )


def _stability_row(group: Sequence[PilotMetricRow], expected_repetitions: int) -> StabilityRow:
    first = group[0]
    for field in ("gold_version", "gold_review_status", "metric_version", "evidence_variant"):
        if len({getattr(row, field) for row in group}) != 1:
            raise ScoringInputError("MIXED_GROUP", f"one group mixes {field} values")
    validator_versions = {row.validator_version for row in group if row.validator_version}
    if len(validator_versions) > 1:
        raise ScoringInputError("MIXED_GROUP", "one group mixes validator_version values")
    repetitions = [row.repetition_index for row in group]
    if len(set(repetitions)) != len(repetitions):
        raise ScoringInputError(
            "DUPLICATE_REPETITION", "a repetition has more than one final attempt"
        )
    outcomes = [
        (row.recommended_decision, row.terminal_status) if row.scorable else (row.outcome,)
        for row in group
    ]
    valid_outcomes = [
        outcome for outcome, row in zip(outcomes, group, strict=True) if row.scorable
    ]
    correctness = [row.decision_correctness or 0.0 for row in group]
    comparability, fingerprint = _comparability(group)
    aggregated = comparability != "not_comparable"
    return StabilityRow(
        suite_id=first.suite_id,
        batch_id=first.batch_id,
        configuration=first.configuration,
        scenario_id=first.scenario_id,
        scenario_version=first.scenario_version,
        scenario_instance_id=first.scenario_instance_id,
        evidence_variant=first.evidence_variant,
        gold_version=first.gold_version,
        gold_review_status=first.gold_review_status,
        metric_version=first.metric_version,
        validator_version=next(iter(validator_versions), None),
        shared_factors_fingerprint=fingerprint,
        comparability=comparability,
        expected_repetitions=expected_repetitions,
        attempts=len(group),
        scorable_attempts=len(valid_outcomes),
        complete=sorted(repetitions) == list(range(1, expected_repetitions + 1)),
        terminal_equivalence=_modal_share(outcomes) if aggregated else None,
        terminal_equivalence_valid_only=(
            _modal_share(valid_outcomes) if aggregated and valid_outcomes else None
        ),
        decision_accuracy=sum(correctness) / len(group) if aggregated else None,
        decision_correctness_variance=pvariance(correctness) if aggregated else None,
    )


def _comparability(group: Sequence[PilotMetricRow]) -> tuple[Comparability, str | None]:
    """Two missing fingerprints prove nothing, so a group with none is `unverified`,
    never `comparable`; any mix of values, or of values and gaps, is `not_comparable`.
    (The B1 batch derives every configuration from one frozen plan, so its factor
    values cannot drift within the batch.)"""
    fingerprints = {row.shared_factors_fingerprint for row in group}
    if fingerprints == {None}:
        return "unverified", None
    if len(fingerprints) == 1:
        return "comparable", next(iter(fingerprints))
    return "not_comparable", None


def _modal_share(outcomes: Sequence[tuple[str | None, ...]]) -> float:
    return max(Counter(outcomes).values()) / len(outcomes)


HANDOFF_DECISION = "human_handoff"


@dataclass(frozen=True, slots=True)
class HandoffRow:
    """Handoff precision/recall/F1 of one (batch, configuration) (SDP §7.4, D8).

    A final attempt predicts a handoff when its valid output recommends
    `human_handoff`; a failed or invalid one handed nothing over, so it predicts no
    handoff. The gold case decides whether a handoff was expected.
    """

    suite_id: str
    batch_id: str
    configuration: str
    gold_version: str
    gold_review_status: str  # "reviewed" only when every case in the batch is
    metric_version: str
    final_attempts: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    handoff_precision: float
    handoff_recall: float
    handoff_f1: float


def summarize_handoff(rows: Iterable[PilotMetricRow]) -> tuple[HandoffRow, ...]:
    """Handoff precision/recall/F1 over the final attempts of each batch and
    configuration; retried attempts are superseded exactly as for stability."""
    all_rows = tuple(rows)
    superseded = _validated_retry_targets(all_rows)
    groups: dict[tuple[str, str, str], list[PilotMetricRow]] = defaultdict(list)
    for row in all_rows:
        if row.run_id not in superseded:
            groups[(row.suite_id, row.batch_id, row.configuration)].append(row)
    return tuple(_handoff_row(group) for _, group in sorted(groups.items()))


def _handoff_row(group: Sequence[PilotMetricRow]) -> HandoffRow:
    first = group[0]
    for field in ("gold_version", "metric_version"):
        if len({getattr(row, field) for row in group}) != 1:
            raise ScoringInputError("MIXED_GROUP", f"one group mixes {field} values")
    counts: Counter[tuple[bool, bool]] = Counter(
        (
            row.expected_decision == HANDOFF_DECISION,
            row.scorable and row.recommended_decision == HANDOFF_DECISION,
        )
        for row in group
    )
    tp, fp = counts[(True, True)], counts[(False, True)]
    fn, tn = counts[(True, False)], counts[(False, False)]
    precision = _ratio(tp, tp + fp, expected=tp + fn)
    recall = _recall(tp, tp + fn)
    return HandoffRow(
        suite_id=first.suite_id,
        batch_id=first.batch_id,
        configuration=first.configuration,
        gold_version=first.gold_version,
        gold_review_status=(
            "reviewed" if all(row.gold_review_status == "reviewed" for row in group) else "draft"
        ),
        metric_version=first.metric_version,
        final_attempts=len(group),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        handoff_precision=precision,
        handoff_recall=recall,
        handoff_f1=(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ),
    )


def serialize_pilot_scores_csv(
    rows: Iterable[PilotMetricRow], *, include_draft_gold: bool
) -> str:
    """Byte-stable CSV of every attempt, in (configuration, instance, repetition, run) order.

    Rows scored against draft gold must not back reported results, so including them
    is an explicit choice (`include_draft_gold=True` for internal DEV-pilot analysis).
    """
    ordered = sorted(
        _reportable(rows, include_draft_gold),
        key=lambda row: (
            row.suite_id,
            row.batch_id,
            row.configuration,
            row.scenario_instance_id,
            row.repetition_index,
            row.run_id,
        ),
    )
    return _csv(PilotMetricRow, ordered)


def serialize_stability_csv(rows: Iterable[StabilityRow], *, include_draft_gold: bool) -> str:
    ordered = sorted(
        _reportable(rows, include_draft_gold),
        key=lambda row: (
            row.suite_id,
            row.batch_id,
            row.configuration,
            row.scenario_instance_id,
            row.scenario_version,
        ),
    )
    return _csv(StabilityRow, ordered)


def serialize_handoff_csv(rows: Iterable[HandoffRow], *, include_draft_gold: bool) -> str:
    ordered = sorted(
        _reportable(rows, include_draft_gold),
        key=lambda row: (row.suite_id, row.batch_id, row.configuration),
    )
    return _csv(HandoffRow, ordered)


def _reportable[R: (PilotMetricRow, StabilityRow, HandoffRow)](
    rows: Iterable[R], include_draft_gold: bool
) -> list[R]:
    checked = list(rows)
    if not include_draft_gold and any(row.gold_review_status != "reviewed" for row in checked):
        raise ScoringInputError(
            "DRAFT_GOLD_NOT_REPORTABLE",
            "rows scored against draft gold need include_draft_gold=True",
        )
    return checked


def _validated_retry_targets(rows: tuple[PilotMetricRow, ...]) -> set[str]:
    """The run IDs superseded by a retry, after checking every retry link.

    Experiment contract §4.6/§5.1: a retry is a new attempt of the same frozen
    configuration and input, linked to the failed attempt it replaces. A link to a
    missing, unrelated, successful or already-retried run, or a cycle, is refused
    instead of silently removing a run from its group (review of #89).
    """
    by_id: dict[str, PilotMetricRow] = {}
    for row in rows:
        if row.run_id in by_id:
            raise ScoringInputError("DUPLICATE_RUN_ID", f"run {row.run_id!r} appears twice")
        by_id[row.run_id] = row
    targets: set[str] = set()
    for row in rows:
        target_id = row.retry_of_run_id
        if target_id is None:
            continue
        target = by_id.get(target_id)
        if target is None:
            raise ScoringInputError(
                "RETRY_TARGET_MISSING", f"{row.run_id!r} retries an unknown run"
            )
        if _lineage_key(target) != _lineage_key(row):
            raise ScoringInputError(
                "CROSS_GROUP_RETRY", f"{row.run_id!r} retries a run of another configuration"
            )
        if target.scorable:
            raise ScoringInputError(
                "RETRY_OF_VALID_ATTEMPT", f"{row.run_id!r} retries a valid attempt"
            )
        if target_id in targets:
            raise ScoringInputError("RETRY_FORK", f"run {target_id!r} is retried twice")
        targets.add(target_id)
    for row in rows:
        _require_acyclic(row, by_id)
    return targets


def _lineage_key(row: PilotMetricRow) -> tuple[object, ...]:
    # A retry reuses its run's frozen configuration and input (§4.6), so the batch,
    # config ID, incident and delivered evidence must match too: config_hash is often
    # unavailable, and two null hashes prove nothing (review of #89).
    return (
        row.suite_id,
        row.batch_id,
        row.config_id,
        row.incident_id,
        row.delivered_evidence_ids,
        row.configuration,
        row.config_hash,
        row.shared_factors_fingerprint,
        row.scenario_id,
        row.scenario_version,
        row.scenario_instance_id,
        row.evidence_variant,
        row.repetition_index,
        row.gold_version,
        row.metric_version,
    )


def _require_acyclic(row: PilotMetricRow, by_id: dict[str, PilotMetricRow]) -> None:
    seen = {row.run_id}
    current = row
    while current.retry_of_run_id is not None:
        if current.retry_of_run_id in seen:
            raise ScoringInputError("RETRY_CYCLE", f"the retries of {row.run_id!r} form a cycle")
        seen.add(current.retry_of_run_id)
        current = by_id[current.retry_of_run_id]


def _csv(
    row_type: type[PilotMetricRow] | type[StabilityRow] | type[HandoffRow],
    rows: Sequence[PilotMetricRow] | Sequence[StabilityRow] | Sequence[HandoffRow],
) -> str:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(field.name for field in fields(row_type))
    for row in rows:
        writer.writerow(_cell(value) for value in astuple(row))
    return buffer.getvalue()


def _cell(value: object) -> str:
    # Explicit, locale-independent text: null is empty, booleans are lowercase.
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
