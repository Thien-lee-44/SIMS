"""ADR 0018: explicit, source-bound automated DEV review and reporting.

The application installs the review source and selected IDs independently of the
artifact. Parsing and hashes establish consistency, not reviewer authenticity.
"""

import csv
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from io import StringIO
from typing import Annotated, Literal, Protocol, Self

import rfc8785
from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.gold import (
    DevelopmentGoldCaseV2,
    InstanceKey,
    gold_catalog_violations_v2,
    load_development_gold_v2_json,
)
from incident_platform.evaluation.metrics import (
    PilotAttempt,
    ScoringInputError,
    score_attempt,
    serialize_pilot_scores_csv,
)
from incident_platform.scenario.catalog import ValidatedCatalog, coverage_matrix
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, instance_id

REVIEW_SCHEMA_ID = "development_review"
REVIEW_SCHEMA_VERSION = "1.0.0"
REVIEW_POLICY_VERSION = "automated-dev-review-r1"
_STABLE_ID = TypeAdapter(StableId)
Digest = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
Rationale = Annotated[StrictStr, Field(min_length=1, max_length=4000)]
RubricCheck = Literal[
    "evidence_support", "decision_terminal", "conflict_missing", "equivalence", "scope_limits"
]
REQUIRED_CHECKS = frozenset(
    {"evidence_support", "decision_terminal", "conflict_missing", "equivalence", "scope_limits"}
)


class ReviewInputError(ScoringInputError):
    """Review provenance, retained inputs or selected cases do not agree."""


class _ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class DevelopmentCaseReview(_ReviewModel):
    scenario_instance_id: StableId
    scenario_version: StableId
    gold_sha256: Digest
    scenario_sha256: Digest
    verdict: Literal["accepted", "changes_required", "rejected"]
    checks: tuple[RubricCheck, ...]
    rationale: Rationale

    @model_validator(mode="after")
    def _complete_rubric(self) -> Self:
        if len(self.checks) != len(REQUIRED_CHECKS) or set(self.checks) != REQUIRED_CHECKS:
            raise ValueError("every rubric check must occur exactly once")
        if not self.rationale.strip():
            raise ValueError("a review rationale cannot be blank")
        return self


class DevelopmentReview(_ReviewModel):
    schema_id: Literal["development_review"]
    schema_version: Literal["1.0.0"]
    review_id: StableId
    review_policy_version: Literal["automated-dev-review-r1"]
    review_basis: Literal["automated_dev"]
    split: Literal["development"]
    reviewer_id: StableId
    reviewer_kind: Literal["automated"]
    execution_ref: StableId
    rubric_version: StableId
    cases: Annotated[tuple[DevelopmentCaseReview, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_cases(self) -> Self:
        keys = {(case.scenario_instance_id, case.scenario_version) for case in self.cases}
        if len(keys) != len(self.cases):
            raise ValueError("a review must not repeat a case")
        return self


class DevelopmentReviewSource(Protocol):
    """Application-installed retained decisions from actual independent review.

    Return original bytes for the selected ID, or None if unavailable. The source
    owns reviewer identity/execution provenance; request data cannot install it.
    """

    def read_review(self, review_id: str) -> bytes | None: ...


def load_development_review_json(raw: str | bytes) -> DevelopmentReview:
    artifact = strict_json_loads(raw)
    if not isinstance(artifact, dict):
        raise ReviewInputError("REVIEW_NOT_OBJECT", "review must be an object")
    check_envelope(artifact, REVIEW_SCHEMA_ID, frozenset({REVIEW_SCHEMA_VERSION}))
    return DevelopmentReview.model_validate(artifact)


def _gold_sources(
    catalog: ValidatedCatalog,
    gold_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
) -> dict[InstanceKey, DevelopmentGoldCaseV2]:
    coverage_matrix(catalog)
    if any(seed.base.split != "development" for seed in catalog):
        raise ReviewInputError("REVIEW_NON_DEV", "only DEV scenarios may use automated DEV review")
    expected = {
        (instance_id(seed.base.scenario_id, condition), seed.base.scenario_version)
        for seed in catalog
        for condition in EVIDENCE_VARIANTS
    }
    if not expected or set(gold_sources) != expected:
        raise ReviewInputError(
            "REVIEW_GOLD_COVERAGE", "gold must cover the exact selected DEV matrix"
        )
    if set(scenario_sources) != {
        (seed.base.scenario_id, seed.base.scenario_version) for seed in catalog
    }:
        raise ReviewInputError("REVIEW_SCENARIO_COVERAGE", "retain each selected scenario source")
    for seed in catalog:
        source = load_scenario_base_json(
            scenario_sources[(seed.base.scenario_id, seed.base.scenario_version)]
        )
        # Compare declared values including absence, not Pydantic's default-filled view.
        selected = rfc8785.dumps(seed.base.model_dump(mode="json", exclude_unset=True))
        retained = rfc8785.dumps(source.model_dump(mode="json", exclude_unset=True))
        if selected != retained:
            raise ReviewInputError(
                "REVIEW_SCENARIO_MISMATCH", "retained source differs from selection"
            )
    cases: dict[InstanceKey, DevelopmentGoldCaseV2] = {}
    for key, raw in gold_sources.items():
        case = load_development_gold_v2_json(raw)
        if key != (case.scenario_instance_id, case.scenario_version):
            raise ReviewInputError("REVIEW_GOLD_KEY", "gold key differs from its source")
        if gold_catalog_violations_v2(case, catalog):
            raise ReviewInputError(
                "REVIEW_GOLD_SOURCE", "gold does not match the selected scenario"
            )
        cases[key] = case
    return cases


class _ReviewCaseIdentity(Protocol):
    """Pure quorum inputs; exact gold admission remains the caller's versioned gate."""

    @property
    def author_id(self) -> str: ...

    @property
    def scenario_id(self) -> str: ...

    @property
    def scenario_version(self) -> str: ...


def _verified_reviews(
    *,
    review_ids: tuple[str, ...],
    source: DevelopmentReviewSource,
    rubric_version: str,
    content_author_ids: frozenset[str],
    cases: Mapping[InstanceKey, _ReviewCaseIdentity],
    gold_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
) -> tuple[tuple[str, str], ...]:
    if len(review_ids) < 2 or len(set(review_ids)) != len(review_ids):
        raise ReviewInputError("REVIEW_INDEPENDENCE", "at least two distinct reviews are required")
    if not content_author_ids:
        raise ReviewInputError("REVIEW_AUTHOR_REQUIRED", "content author identities are required")
    excluded = content_author_ids | {case.author_id for case in cases.values()}
    reviewer_ids: set[str] = set()
    execution_refs: set[str] = set()
    references: list[tuple[str, str]] = []
    for review_id in review_ids:
        raw = source.read_review(review_id)
        if raw is None:
            raise ReviewInputError("REVIEW_UNAVAILABLE", "selected review is not retained")
        review = load_development_review_json(raw)
        if review.review_id != review_id or review.rubric_version != rubric_version:
            raise ReviewInputError("REVIEW_IDENTITY", "review identity or rubric differs")
        if review.reviewer_id in excluded | reviewer_ids or review.execution_ref in execution_refs:
            raise ReviewInputError(
                "REVIEW_INDEPENDENCE", "reviewers and executions must be independent"
            )
        reviewer_ids.add(review.reviewer_id)
        execution_refs.add(review.execution_ref)
        if {(c.scenario_instance_id, c.scenario_version) for c in review.cases} != set(cases):
            raise ReviewInputError(
                "REVIEW_CASE_COVERAGE", "review must cover the exact selected matrix"
            )
        for reviewed in review.cases:
            key = (reviewed.scenario_instance_id, reviewed.scenario_version)
            case = cases[key]
            if reviewed.verdict != "accepted":
                raise ReviewInputError(
                    "REVIEW_NOT_ACCEPTED", "all selected cases require acceptance"
                )
            if reviewed.gold_sha256 != sha256(gold_sources[key]).hexdigest() or (
                reviewed.scenario_sha256
                != sha256(scenario_sources[(case.scenario_id, case.scenario_version)]).hexdigest()
            ):
                raise ReviewInputError(
                    "REVIEW_SOURCE_DIGEST", "review is not bound to the retained bytes"
                )
        references.append((review_id, sha256(raw).hexdigest()))
    if len(references) < 2 or {key for key, _ in references} != set(review_ids):
        raise ReviewInputError("REVIEW_INDEPENDENCE", "retain every selected independent review")
    return tuple(sorted(references))


def serialize_automated_dev_scores(
    attempts: Iterable[PilotAttempt],
    *,
    catalog: ValidatedCatalog,
    gold_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
    review_ids: Sequence[str],
    review_source: DevelopmentReviewSource,
    rubric_version: str,
    content_author_ids: frozenset[str],
) -> str:
    """Score retained v2 gold under separate automated DEV acceptance.

    Run facts must come from verified run/trace metadata, as for score_attempt.
    This grants neither provider authenticity nor expert/final-EVAL certification.
    Original gold review_status and legacy CSV/report gates remain unchanged.
    """
    # Snapshot selection and attempts before any installed source callback can mutate
    # caller-owned collections. Identity elements remain strict, never string-coerced.
    if isinstance(review_ids, (str, bytes)) or not isinstance(review_ids, Sequence):
        raise TypeError("review_ids must be a sequence of stable identities")
    selected_ids = tuple(_STABLE_ID.validate_python(value) for value in review_ids)
    if not isinstance(content_author_ids, (set, frozenset)):
        raise TypeError("content_author_ids must be a set of stable identities")
    selected_authors = frozenset(_STABLE_ID.validate_python(value) for value in content_author_ids)
    selected_rubric = _STABLE_ID.validate_python(rubric_version)
    selected_attempts = tuple(attempts)
    # Detach caller mappings before source callbacks; bytes remain immutable.
    gold_bytes, scenario_bytes = dict(gold_sources), dict(scenario_sources)
    if any(type(raw) is not bytes for raw in (*gold_bytes.values(), *scenario_bytes.values())):
        raise TypeError("reviewed gold and scenario sources must be original bytes")
    cases = _gold_sources(catalog, gold_bytes, scenario_bytes)
    references = _verified_reviews(
        review_ids=selected_ids,
        source=review_source,
        rubric_version=selected_rubric,
        content_author_ids=selected_authors,
        cases=cases,
        gold_sources=gold_bytes,
        scenario_sources=scenario_bytes,
    )
    rows = []
    run_ids: set[str] = set()
    for attempt in selected_attempts:
        key = (attempt.scenario_instance_id, attempt.scenario_version)
        if key not in cases:
            raise ReviewInputError("REVIEW_ATTEMPT_CASE", "attempt is outside the reviewed matrix")
        if attempt.run_id in run_ids:
            raise ReviewInputError("REVIEW_DUPLICATE_RUN", "an attempt must not be counted twice")
        run_ids.add(attempt.run_id)
        rows.append(score_attempt(cases[key], attempt, catalog=catalog))
    if not rows:
        raise ReviewInputError("REVIEW_NO_ATTEMPTS", "a report requires executed attempts")
    base = csv.DictReader(StringIO(serialize_pilot_scores_csv(rows, include_draft_gold=True)))
    metadata = {
        "review_basis": "automated_dev",
        "review_policy_version": REVIEW_POLICY_VERSION,
        "review_rubric_version": selected_rubric,
        "review_references": ";".join(f"{key}:{digest}" for key, digest in references),
        "report_scope": "provisional_dev_not_expert_or_eval",
    }
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[*(base.fieldnames or ()), *metadata])
    writer.writeheader()
    for row in base:
        writer.writerow({**row, **metadata})
    return output.getvalue()
