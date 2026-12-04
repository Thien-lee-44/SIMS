"""Check which saved case results belong in a review."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.metrics import REVIEW_SOURCE_DIGEST, ScoringInputError
from incident_platform.evaluation.read_expected_answers import InstanceKey

REVIEW_POLICY = "case_answer_checks"
_STABLE_ID = TypeAdapter(StableId)
Digest = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
Rationale = Annotated[StrictStr, Field(min_length=1, max_length=4000)]
RubricCheck = Literal[
    "evidence_support", "decision_and_status", "conflict_missing", "equivalence", "scope_limits"
]
REQUIRED_CHECKS = frozenset(
    {"evidence_support", "decision_and_status", "conflict_missing", "equivalence", "scope_limits"}
)


class ReviewInputError(ScoringInputError):
    """The review and its expected sources disagree."""


class _ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


ANSWER_REVIEW_ACCEPTED: Final = "accepted"


class CaseAnswerReview(_ReviewModel):
    case_id: StableId
    answer_sha256: Digest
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


class AnswerReviewReport(_ReviewModel):
    schema_id: Literal["case_answer_review"]
    review_id: StableId
    review_policy: Literal["case_answer_checks"]
    reviewer_id: StableId
    reviewer_kind: Literal["automated"]
    execution_ref: StableId
    rubric_id: StableId
    cases: Annotated[tuple[CaseAnswerReview, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_cases(self) -> Self:
        keys = {case.case_id for case in self.cases}
        if len(keys) != len(self.cases):
            raise ValueError("a review must not repeat a case")
        return self


class ReviewedAnswerSource(Protocol):
    """Read saved decisions from independent reviewers.

    Return original bytes for the selected ID, or None if unavailable. The source
    checks the reviewer and run behind those bytes.
    """

    def read_review(self, review_id: str) -> bytes | None: ...


def load_answer_review(raw: str | bytes) -> AnswerReviewReport:
    artifact = strict_json_loads(raw)
    if not isinstance(artifact, dict):
        raise ReviewInputError("REVIEW_NOT_OBJECT", "review must be an object")
    return AnswerReviewReport.model_validate(artifact)


class _ReviewCaseIdentity(Protocol):
    """Check the saved answers before passing them to review."""

    @property
    def author_id(self) -> str: ...

    @property
    def case_id(self) -> str: ...

    @property
    def scenario_id(self) -> str: ...

    @property
    def scenario_input_id(self) -> str: ...


def _verified_reviews(
    *,
    review_ids: tuple[str, ...],
    source: ReviewedAnswerSource,
    rubric_id: str,
    content_author_ids: frozenset[str],
    cases: Mapping[InstanceKey, _ReviewCaseIdentity],
    answer_sources: Mapping[InstanceKey, bytes],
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
    case_keys = {case.case_id: key for key, case in cases.items()}
    if len(case_keys) != len(cases):
        raise ReviewInputError("REVIEW_CASE_COVERAGE", "Case names must be unique.")
    for review_id in review_ids:
        raw = source.read_review(review_id)
        if raw is None:
            raise ReviewInputError("REVIEW_UNAVAILABLE", "The selected review file is missing.")
        review = load_answer_review(raw)
        if review.review_id != review_id or review.rubric_id != rubric_id:
            raise ReviewInputError("REVIEW_IDENTITY", "review identity or rubric differs")
        if review.reviewer_id in excluded | reviewer_ids or review.execution_ref in execution_refs:
            raise ReviewInputError(
                "REVIEW_INDEPENDENCE", "reviewers and executions must be independent"
            )
        reviewer_ids.add(review.reviewer_id)
        execution_refs.add(review.execution_ref)
        if {c.case_id for c in review.cases} != case_keys.keys():
            raise ReviewInputError(
                "REVIEW_CASE_COVERAGE", "review must cover the exact selected matrix"
            )
        for reviewed in review.cases:
            key = case_keys[reviewed.case_id]
            case = cases[key]
            if reviewed.verdict != ANSWER_REVIEW_ACCEPTED:
                raise ReviewInputError(
                    "REVIEW_NOT_ACCEPTED", "all selected cases require acceptance"
                )
            if reviewed.answer_sha256 != hash_bytes(answer_sources[key]) or (
                reviewed.scenario_sha256
                != hash_bytes(scenario_sources[(case.scenario_id, case.scenario_input_id)])
            ):
                raise ReviewInputError(
                    REVIEW_SOURCE_DIGEST, "The review digest differs from the saved source."
                )
        references.append((review_id, hash_bytes(raw)))
    if len(references) < 2 or {key for key, _ in references} != set(review_ids):
        raise ReviewInputError("REVIEW_INDEPENDENCE", "Provide both independent reviews.")
    return tuple(sorted(references))
