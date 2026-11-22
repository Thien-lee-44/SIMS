"""ADR 0020: offline, freshly verified output2 DEV engineering analysis.

No output1 adapter, runtime gold import, archive mutation or statistical inference.
The public entry consumes archive bytes and installed authority, never a verdict.
"""

from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from typing import Annotated, Literal

import rfc8785
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.development_review import (
    DevelopmentReviewSource,
    Digest,
    ReviewInputError,
    _gold_sources,
    _verified_reviews,
)
from incident_platform.evaluation.gold import DevelopmentGoldCaseV2, InstanceKey
from incident_platform.evaluation.metrics import _grounding_metrics, _ratio, _recall
from incident_platform.experiments.acceptance_archive import verify_acceptance_export
from incident_platform.experiments.full_acceptance import FullAcceptanceBinding
from incident_platform.experiments.identities import _shared_bytes
from incident_platform.experiments.paired_archive import VerifiedV3Export
from incident_platform.experiments.paired_plan import FrozenExecutionPlan, ReservedAttempt
from incident_platform.experiments.paired_records import ExperimentConfigV3, RunRecordV3
from incident_platform.experiments.paired_runner import AttemptResultV3
from incident_platform.experiments.records import MissingRun
from incident_platform.experiments.source_archive import SourceArchiveDependencies
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.output.acceptance import AcceptanceOutcome
from incident_platform.output.full_io import load_full_output_json
from incident_platform.output.full_model import (
    FullAction,
    FullClaim,
    FullConflict,
    FullMissingInformation,
    FullStructuredOutput,
)
from incident_platform.output.model import DECISION_TERMINAL_STATUS, RecommendedDecision
from incident_platform.persistence import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.loader import load_scenario_json
from incident_platform.scenario.variants import generate_variant

METRIC_VERSION: Literal["output2-dev-descriptive-r1"] = "output2-dev-descriptive-r1"
Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Difference = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
Scope = Literal["simulated_engineering", "execution_unverified"]
CONFIGURATIONS: tuple[Literal["B1", "B2"], ...] = ("B1", "B2")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ReviewSelection(_Model):
    """Installed application selection, not a run-controlled approval declaration."""

    review_ids: tuple[StableId, ...]
    rubric_version: StableId
    content_author_ids: frozenset[StableId]


class ContentScores(_Model):
    candidate_decision: RecommendedDecision
    evidence_precision: Ratio
    evidence_recall: Ratio
    conflict_precision: Ratio
    conflict_recall: Ratio
    missing_information_detected: bool
    missing_detection_correctness: Ratio


class ContentLane(_Model):
    scores: ContentScores | None
    unavailable_reason: str | None

    @model_validator(mode="after")
    def _availability(self) -> "ContentLane":
        if (self.scores is None) != bool(self.unavailable_reason):
            raise ValueError("unavailable content needs a reason, available content has none")
        return self


class AttemptScore(_Model):
    record: RunRecordV3  # Original runtime measurements, including null/reason; never offline work.
    gold_sha256: Digest
    gold_review_status: Literal["draft", "reviewed"]
    final_retry_tip: bool
    application_outcome: AcceptanceOutcome | None
    effective_decision: RecommendedDecision | None
    application_outcome_correctness: Ratio
    expected_handoff: bool
    raw_candidate_diagnostics: ContentLane
    accepted_content: ContentLane


class PairRow(_Model):
    suite_id: str
    batch_id: str
    scenario_instance_id: str
    scenario_version: str
    repetition_index: PositiveInt
    b1_config_id: str | None
    b2_config_id: str | None
    b1_run_id: str | None
    b2_run_id: str | None
    factor_status: Literal["declared_aligned", "unverified", "not_comparable", "missing_cell"]
    reason: str
    # Arithmetic only, not a scientific comparison or provider-authenticity verdict.
    application_outcome_difference_b2_minus_b1: Difference | None


class DescriptiveSummary(_Model):
    configuration: Literal["B1", "B2", "all"]
    final_executed_attempts: NonNegativeInt
    correct_application_outcomes: NonNegativeInt
    application_outcome_correctness: Ratio | None
    handoff_tp: NonNegativeInt
    handoff_fp: NonNegativeInt
    handoff_fn: NonNegativeInt
    handoff_tn: NonNegativeInt
    handoff_precision: Ratio | None
    handoff_recall: Ratio | None
    handoff_f1: Ratio | None
    complete_declared_equal_pairs: NonNegativeInt
    paired_mean_difference: Difference | None
    paired_median_difference: Difference | None


class Output2Analysis(_Model):
    schema_id: Literal["output2_dev_analysis"]
    schema_version: Literal["1.0.0"]
    metric_version: Literal["output2-dev-descriptive-r1"]
    scope: Scope
    review_basis: Literal["automated_dev"]
    report_scope: Literal["provisional_dev_not_expert_or_eval"]
    model_quality_claim: Literal["not_established"]
    source_manifest_canonical_sha256: Digest
    manifest_hash_algorithm: Literal["sha-256"]
    manifest_canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    review_references: tuple[tuple[StableId, Digest], ...]
    review_policy_version: Literal["automated-dev-review-r1"]
    review_rubric_version: StableId
    content_author_ids: tuple[StableId, ...]
    configs: tuple[ExperimentConfigV3, ...]
    attempts: tuple[AttemptScore, ...]
    pairs: tuple[PairRow, ...]
    engineering_summary: DescriptiveSummary
    configuration_summaries: tuple[DescriptiveSummary, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    in_flight: ReservedAttempt | None
    offline_checks: Literal["fresh_acceptance_revalidation_not_historical_usage"]
    offline_check_usage: Literal["not_measured_not_in_historical_usage"]
    inferential_statistics: Literal["not_computed_no_versioned_policy"]
    unavailable_metrics: tuple[str, ...]


def _content_scores(output: FullStructuredOutput, gold: DevelopmentGoldCaseV2) -> ContentScores:
    components: tuple[FullClaim | FullAction | FullConflict | FullMissingInformation, ...] = (
                  *output.assessment.claims, *output.proposed_actions,
                  *output.unresolved_conflicts, *output.mandatory_missing_information)
    cited = {ref.evidence_id for item in components for ref in item.evidence_refs}
    precision, recall = _grounding_metrics(gold, cited)
    # Same maximum one-to-one evidence-side matching as pilot r2; output2 stays output2.
    candidates = [
        [index for index, expected in enumerate(gold.expected_conflicts)
         if {r.evidence_id for r in conflict.evidence_refs} & set(expected.evidence_ids_a)
         and {r.evidence_id for r in conflict.evidence_refs} & set(expected.evidence_ids_b)]
        for conflict in output.unresolved_conflicts
    ]
    owner: dict[int, int] = {}

    def augment(index: int, seen: set[int]) -> bool:
        for target in candidates[index]:
            if target not in seen:
                seen.add(target)
                if target not in owner or augment(owner[target], seen):
                    owner[target] = index
                    return True
        return False

    matched = sum(augment(index, set()) for index in range(len(candidates)))
    missing = bool(output.mandatory_missing_information)
    return ContentScores(
        candidate_decision=output.recommended_decision,
        evidence_precision=precision, evidence_recall=recall,
        conflict_precision=_ratio(matched, len(candidates), expected=len(gold.expected_conflicts)),
        conflict_recall=_recall(matched, len(gold.expected_conflicts)),
        missing_information_detected=missing,
        missing_detection_correctness=float(missing == gold.expects_missing_information),
    )


def _attempt_score(
    attempt: AttemptResultV3, gold: DevelopmentGoldCaseV2, digest: str, *, final: bool,
) -> AttemptScore:
    observation = attempt.acceptance
    result = None if observation is None else observation.result
    outcome = None if result is None else result.outcome
    decisions: dict[str, RecommendedDecision] = {
        "accepted_recommendation": "recommend_action", "information_required": "request_information",
        "human_handoff": "human_handoff",
    }
    decision = decisions.get(outcome or "")
    if attempt.record.execution_status != "completed":
        decision = None
    candidate = ContentLane(scores=None, unavailable_reason="no_freshly_validated_candidate")
    accepted = ContentLane(scores=None, unavailable_reason="no_accepted_output_content")
    # Only completed effective outcomes were freshly revalidated. Failed/cancelled
    # observations may retain verification metadata but are historical only.
    # Neither that metadata nor parsing raw content proves current source validity.
    if decision is not None and result is not None and result.verification is not None:
        raw = attempt.artifacts.raw_output
        assert raw is not None  # guaranteed by fresh acceptance archive verification
        candidate = ContentLane(scores=_content_scores(load_full_output_json(raw), gold),
                                unavailable_reason=None)
    if result is not None and result.output is not None and decision is not None:
        accepted = ContentLane(scores=_content_scores(result.output, gold), unavailable_reason=None)
    return AttemptScore(
        record=attempt.record, gold_sha256=digest, gold_review_status=gold.review_status,
        final_retry_tip=final, application_outcome=outcome, effective_decision=decision,
        application_outcome_correctness=float(
            decision is not None and decision == gold.expected_decision
            and DECISION_TERMINAL_STATUS[decision] == gold.expected_terminal_status
        ), expected_handoff=gold.expected_decision == "human_handoff",
        raw_candidate_diagnostics=candidate, accepted_content=accepted,
    )


def _pairs(configs: tuple[ExperimentConfigV3, ...], rows: tuple[AttemptScore, ...]) -> tuple[PairRow, ...]:
    groups: dict[tuple[str, str, str, str, int], dict[str, ExperimentConfigV3]] = {}
    final = {row.record.config_id: row for row in rows if row.final_retry_tip}
    for config in configs:
        key = (config.suite_id, config.batch_id, config.scenario.scenario_instance_id,
               config.scenario.scenario_version, config.repetition_index)
        group = groups.setdefault(key, {})
        if config.configuration in group:
            raise ReviewInputError("ANALYSIS_DUPLICATE_CELL", "ambiguous configuration cell")
        group[config.configuration] = config
    pairs = []
    for key, group in sorted(groups.items()):
        b1, b2 = group.get("B1"), group.get("B2")
        left = None if b1 is None else final.get(b1.config_id)
        right = None if b2 is None else final.get(b2.config_id)
        status: Literal["declared_aligned", "unverified", "not_comparable", "missing_cell"]
        difference = None
        if b1 is None or b2 is None:
            status, reason = "missing_cell", "one configuration is not planned"
        elif _shared_bytes(b1) != _shared_bytes(b2) or b1.randomness != b2.randomness:
            status, reason = "not_comparable", "shared values or requested randomness differ"
        elif left is not None and right is not None and (
            left.record.seed != right.record.seed
            or left.record.seed_support != right.record.seed_support
        ):
            status, reason = "not_comparable", "observed seed or support differs"
        else:
            factors = b1.common_factors
            unresolved = any(f.status == "unresolved" for f in (
                factors.tool_registry, factors.sop, factors.digital_twin, factors.output,
                factors.validator, factors.evaluation,
            ))
            unresolved = unresolved or any(
                row is not None and row.record.seed_support == "unknown" for row in (left, right)
            )
            status = "unverified" if unresolved else "declared_aligned"
            reason = ("equal declarations only; full resource/provider comparability not established"
                      if not unresolved else "equal declarations include unresolved factors or unknown observed seed support")
            if left is not None and right is not None:
                difference = (right.application_outcome_correctness
                              - left.application_outcome_correctness)
        if left is None or right is None:
            reason += "; final executed attempt unavailable"
        pairs.append(PairRow(
            suite_id=key[0], batch_id=key[1], scenario_instance_id=key[2], scenario_version=key[3],
            repetition_index=key[4], b1_config_id=None if b1 is None else b1.config_id,
            b2_config_id=None if b2 is None else b2.config_id,
            b1_run_id=None if left is None else left.record.run_id,
            b2_run_id=None if right is None else right.record.run_id,
            factor_status=status, reason=reason,
            application_outcome_difference_b2_minus_b1=difference,
        ))
    return tuple(pairs)


def _summary(
    rows: tuple[AttemptScore, ...], pairs: tuple[PairRow, ...],
    configuration: Literal["B1", "B2", "all"] = "all",
) -> DescriptiveSummary:
    final = [row for row in rows if row.final_retry_tip]
    tp = sum(r.effective_decision == "human_handoff" and r.expected_handoff for r in final)
    fp = sum(r.effective_decision == "human_handoff" and not r.expected_handoff for r in final)
    fn = sum(r.effective_decision != "human_handoff" and r.expected_handoff for r in final)
    tn = len(final) - tp - fp - fn
    precision = _ratio(tp, tp + fp, expected=tp + fn)
    recall = _recall(tp, tp + fn)
    differences = [p.application_outcome_difference_b2_minus_b1 for p in pairs
                   if p.application_outcome_difference_b2_minus_b1 is not None]
    correct = sum(int(r.application_outcome_correctness) for r in final)
    return DescriptiveSummary(
        configuration=configuration,
        final_executed_attempts=len(final), correct_application_outcomes=correct,
        application_outcome_correctness=correct / len(final) if final else None,
        handoff_tp=tp, handoff_fp=fp, handoff_fn=fn, handoff_tn=tn,
        handoff_precision=precision if final else None, handoff_recall=recall if final else None,
        handoff_f1=(2 * precision * recall / (precision + recall) if precision + recall else 0)
        if final else None,
        complete_declared_equal_pairs=len(differences),
        paired_mean_difference=mean(differences) if differences else None,
        paired_median_difference=median(differences) if differences else None,
    )


async def score_output2_archive(
    directory: Path, *, acceptance: FullAcceptanceBinding, catalog: ValidatedCatalog,
    gold_sources: Mapping[InstanceKey, bytes], scenario_sources: Mapping[tuple[str, str], bytes],
    selection: ReviewSelection, review_source: DevelopmentReviewSource,
    scope: Scope, expected_plan: FrozenExecutionPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None, store: PostgresStore | None = None,
) -> Output2Analysis:
    """Freshly validate inputs and return provisional engineering analysis, never model quality."""
    selected = ReviewSelection.model_validate(selection)
    gold_bytes, scenario_bytes = dict(gold_sources), dict(scenario_sources)
    if any(type(raw) is not bytes for raw in (*gold_bytes.values(), *scenario_bytes.values())):
        raise TypeError("reviewed sources must be original bytes")
    cases = _gold_sources(catalog, gold_bytes, scenario_bytes)
    references = _verified_reviews(
        review_ids=selected.review_ids, source=review_source, rubric_version=selected.rubric_version,
        content_author_ids=selected.content_author_ids, cases=cases,
        gold_sources=gold_bytes, scenario_sources=scenario_bytes,
    )
    verified = await verify_acceptance_export(
        directory, acceptance=acceptance, expected_plan=expected_plan,
        source_dependencies=source_dependencies, store=store,
    )
    _bind_reviewed_sources(verified, catalog, cases)
    parents = {a.record.retry_of_run_id for a in verified.attempts}
    if verified.manifest.in_flight is not None:
        parents.add(verified.manifest.in_flight.retry_of_run_id)
    rows = tuple(_attempt_score(
        a, cases[(a.record.scenario_instance_id, a.record.scenario_version)],
        sha256(gold_bytes[(a.record.scenario_instance_id, a.record.scenario_version)]).hexdigest(),
        final=a.record.run_id not in parents,
    ) for a in sorted(verified.attempts, key=lambda a: a.record.run_id))
    pairs = _pairs(verified.configs, rows)
    return Output2Analysis(
        schema_id="output2_dev_analysis", schema_version="1.0.0", metric_version=METRIC_VERSION,
        scope=scope, review_basis="automated_dev", report_scope="provisional_dev_not_expert_or_eval",
        model_quality_claim="not_established",
        source_manifest_canonical_sha256=sha256(rfc8785.dumps(verified.manifest.model_dump(
            mode="json", exclude_unset=True))).hexdigest(),
        manifest_hash_algorithm="sha-256",
        manifest_canonicalization_id="plan04-jcs-rfc8785-v1",
        review_references=references, review_policy_version="automated-dev-review-r1",
        review_rubric_version=selected.rubric_version,
        content_author_ids=tuple(sorted(selected.content_author_ids)),
        configs=verified.configs, attempts=rows, pairs=pairs,
        engineering_summary=_summary(rows, pairs),
        configuration_summaries=tuple(
            _summary(tuple(r for r in rows if r.record.configuration == flag), (), flag)
            for flag in CONFIGURATIONS
        ),
        missing_or_unexecuted=verified.manifest.missing_or_unexecuted,
        in_flight=verified.manifest.in_flight,
        offline_checks="fresh_acceptance_revalidation_not_historical_usage",
        offline_check_usage="not_measured_not_in_historical_usage",
        inferential_statistics="not_computed_no_versioned_policy",
        unavailable_metrics=("canonical_terminal_VDCR", "SOP_compliance_full_denominator",
                             "SOP_DT_traceability_oracle", "missing_item_recall_oracle",
                             "action_validity_coverage_oracle", "semantic_resolution_basis_oracle"),
    )


def _bind_reviewed_sources(
    verified: VerifiedV3Export, catalog: ValidatedCatalog,
    cases: Mapping[InstanceKey, DevelopmentGoldCaseV2],
) -> None:
    for config in verified.configs:
        key = (config.scenario.scenario_instance_id, config.scenario.scenario_version)
        if key not in cases:
            raise ReviewInputError("REVIEW_ATTEMPT_CASE", "planned cell is outside reviewed matrix")
        seed = catalog.find(config.scenario.scenario_id, config.scenario.scenario_version)
        assert seed is not None  # reviewed gold/catalog coverage already checked
        expected = generate_variant(seed.base, config.scenario.evidence_variant).instance
        source = load_scenario_json(verified.content[f"sources/{config.config_id}.json"])
        if rfc8785.dumps(expected.model_dump(mode="json", exclude_unset=True)) != rfc8785.dumps(
            source.model_dump(mode="json", exclude_unset=True),
        ):
            raise ReviewInputError("ANALYSIS_SCENARIO_SOURCE", "archive differs from reviewed source")


def serialize_output2_analysis(report: Output2Analysis) -> str:
    """Separate analysis artifact only; never insert into immutable archive result_refs."""
    return Output2Analysis.model_validate(report).model_dump_json(indent=2, exclude_unset=True) + "\n"


def load_output2_analysis(raw: str | bytes) -> Output2Analysis:
    """An analysis reader is not a scoring/acceptance authority."""
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise ReviewInputError("ANALYSIS_NOT_OBJECT", "analysis must be an object")
    check_envelope(document, "output2_dev_analysis", frozenset({"1.0.0"}))
    return Output2Analysis.model_validate(document)


def advisor_summary(report: Output2Analysis) -> dict[str, JsonValue]:
    """Default-facing view intentionally omits simulated/unverified accuracy numbers."""
    checked = Output2Analysis.model_validate(report)
    return {
        "scope": checked.scope, "report_scope": checked.report_scope,
        "model_quality": checked.model_quality_claim,
        "notice": "Engineering diagnostics only; not real model quality or final evaluation.",
        "executed_attempts": len(checked.attempts),
        "missing_or_unexecuted_cells": len(checked.missing_or_unexecuted),
        "in_flight": checked.in_flight is not None,
        "inferential_statistics": checked.inferential_statistics,
    }
