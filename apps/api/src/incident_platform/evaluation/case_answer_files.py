"""Load and check expected answers for the comparison cases."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self

from pydantic import Field, StrictBool, StrictStr, ValidationError, model_validator

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.evaluation.read_expected_answers import (
    UNEXPECTED_ANSWER_FILE,
    AnswerFileProblem,
    AnswerSetError,
    EvidenceEquivalenceGroup,
    EvidenceIdSet,
    ExpectedAnswerError,
    ExpectedConflict,
    InstanceKey,
    _duplicate_conflict_ids,
    _duplicate_conflict_sides,
    _package_files,
    _SavedAnswerModel,
)
from incident_platform.output.model import (
    STATUS_FOR_RECOMMENDED_DECISION,
    RecommendedDecision,
    ReplyStatus,
)
from incident_platform.scenario.case_sets import (
    EXTENDED_CASE_SET,
    case_set_sources,
    comparison_case_id,
)
from incident_platform.scenario.catalog import ValidatedCatalog, coverage_matrix
from incident_platform.scenario.model import BASE_REPORTS, SAMPLE_CASE_GROUP, EvidenceVariant
from incident_platform.scenario.variants import (
    EVIDENCE_VARIANTS,
    ExpectedEvidenceCopies,
    ScenarioWithCopyRule,
    generate_variant,
    instance_id,
)

CASE_ANSWER_KIND: Final = "case_answer_with_sources"
DRAFT_ANSWER: Final = "draft"
Digest = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]

_ANSWER_FILE_NAMES: Mapping[EvidenceVariant, str] = MappingProxyType({
    BASE_REPORTS: "all_reports.json",
    "conflicting": "conflicting_reports.json",
    "duplicate": "copied_reports.json",
    "delayed": "late_reports.json",
    "missing": "missing_reports.json",
    "stale_irrelevant": "old_and_unrelated_reports.json",
})


class SourceCheckedCaseAnswer(_SavedAnswerModel):
    """An expected answer and its evidence groups."""

    schema_id: Literal["case_answer_with_sources"]
    scenario_id: StableId
    scenario_input_id: StableId
    case_id: StableId
    evidence_variant: EvidenceVariant
    split: Literal["sample"]
    author_id: StableId
    author_kind: Literal["automated"]
    authoring_ref: StableId
    annotation_status: Literal["draft"]
    source_scenario_sha256: Digest
    answer_reason: Annotated[StrictStr, Field(min_length=1, max_length=4000)]
    # Evidence needed to support the expected outcome.
    required_evidence_ids: EvidenceIdSet
    # All evidence that bears on the outcome. Other citations lower precision.
    relevant_evidence_ids: EvidenceIdSet
    expected_conflicts: tuple[ExpectedConflict, ...]
    # Whether the case is expected to lack information it needs.
    expects_missing_information: StrictBool
    expected_decision: RecommendedDecision
    expected_end_status: ReplyStatus

    evidence_equivalence_groups: Annotated[
        tuple[EvidenceEquivalenceGroup, ...], Field(min_length=1)
    ]

    @property
    def scenario_instance_id(self) -> str:
        """Return the ID used by the original scenario event stream."""
        return instance_id(self.scenario_id, self.evidence_variant)

    @model_validator(mode="after")
    def _check_equivalence(self) -> Self:
        self._check_semantics()
        violations: list[ContractViolation] = []
        seen: set[str] = set()
        pair_count = 0
        for index, group in enumerate(self.evidence_equivalence_groups):
            overlap = seen.intersection(group)
            if overlap:
                violations.append(
                    ContractViolation(
                        "ANSWER_EQUIVALENCE_OVERLAP",
                        ("evidence_equivalence_groups", index),
                        "an evidence ID may belong to exactly one group",
                    )
                )
            seen.update(group)
            pair_count += len(group) == 2
        if pair_count != (1 if self.evidence_variant == "duplicate" else 0):
            violations.append(
                ContractViolation(
                    "ANSWER_EQUIVALENCE_PAIR_COUNT",
                    ("evidence_equivalence_groups",),
                    "only the duplicate condition has one authored exact-copy pair",
                )
            )
        if not set(self.required_evidence_ids).union(self.relevant_evidence_ids) <= seen:
            violations.append(
                ContractViolation(
                    "ANSWER_EQUIVALENCE_MISSING_REFERENCE",
                    ("evidence_equivalence_groups",),
                    "every required and relevant evidence ID must have a group",
                )
            )
        raise_violations(violations)
        return self

    def _check_semantics(self) -> Self:
        violations: list[ContractViolation] = []
        if (
            (self.scenario_id, self.scenario_input_id) not in case_set_sources(EXTENDED_CASE_SET)
            or self.case_id != comparison_case_id(self.scenario_id, self.evidence_variant)
        ):
            violations.append(
                ContractViolation(
                    "ANSWER_CASE_ID_MISMATCH",
                    ("case_id",),
                    "the case name must match the selected scenario and evidence",
                )
            )
        if not self.answer_reason.strip():
            violations.append(
                ContractViolation(
                    "ANSWER_BLANK_RATIONALE",
                    ("answer_reason",),
                    "authored rationale cannot be blank",
                )
            )
        relevant = set(self.relevant_evidence_ids)
        if not set(self.required_evidence_ids) <= relevant:
            violations.append(
                ContractViolation(
                    "REQUIRED_EVIDENCE_NOT_RELEVANT",
                    ("required_evidence_ids",),
                    "required evidence must be part of the relevant evidence",
                )
            )
        for index, conflict in enumerate(self.expected_conflicts):
            if not conflict.evidence_ids() <= relevant:
                violations.append(
                    ContractViolation(
                        "CONFLICT_EVIDENCE_NOT_RELEVANT",
                        ("expected_conflicts", index),
                        "conflict evidence must be part of the relevant evidence",
                    )
                )
        violations.extend(_duplicate_conflict_ids(self.expected_conflicts))
        violations.extend(_duplicate_conflict_sides(self.expected_conflicts))
        violations.extend(self._outcome_violations())
        raise_violations(violations)
        return self

    def _outcome_violations(self) -> list[ContractViolation]:
        # Use the same decision status as the output validator.
        violations: list[ContractViolation] = []
        if self.expected_end_status != STATUS_FOR_RECOMMENDED_DECISION[self.expected_decision]:
            violations.append(
                ContractViolation(
                    "ANSWER_END_STATUS_MISMATCH",
                    ("expected_end_status",),
                    "The end status must match the expected decision.",
                )
            )
        if self.expected_decision == "recommend_action" and (
            self.expected_conflicts or self.expects_missing_information
        ):
            violations.append(
                ContractViolation(
                    "ANSWER_FINAL_WITH_UNRESOLVED_ITEMS",
                    ("expected_decision",),
                    "a final recommendation cannot leave conflicts or missing information",
                )
            )
        if self.expected_decision == "request_information" and not (
            self.expects_missing_information
        ):
            violations.append(
                ContractViolation(
                    "ANSWER_REQUEST_WITHOUT_MISSING_INFORMATION",
                    ("expects_missing_information",),
                    "an information request expects missing information",
                )
            )
        return violations


def parse_source_checked_answer(artifact: object) -> SourceCheckedCaseAnswer:
    if not isinstance(artifact, Mapping):
        raise ExpectedAnswerError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    try:
        return SourceCheckedCaseAnswer.model_validate(artifact)
    except ValidationError as exc:
        raise ExpectedAnswerError(tuple(violations_from_pydantic(exc))) from exc


def load_source_checked_answer_json(raw: str | bytes) -> SourceCheckedCaseAnswer:
    return parse_source_checked_answer(strict_json_loads(raw))


def require_extended_case_set(catalog: ValidatedCatalog) -> None:
    """Check that the catalog contains the full extended set of test cases."""
    coverage_matrix(catalog)
    actual = {(seed.base.scenario_id, seed.base.scenario_input_id) for seed in catalog}
    if actual != set(case_set_sources(EXTENDED_CASE_SET)):
        raise ExpectedAnswerError(
            (ContractViolation("ANSWER_CASE_SET_MISMATCH", (), "Use the full extended set of test cases."),)
        )
    if any(seed.base.split != SAMPLE_CASE_GROUP for seed in catalog):
        raise ExpectedAnswerError(
            (ContractViolation("ANSWER_CASE_SPLIT_MISMATCH", ("split",), "Use cases from the test split."),)
        )
    if any(not isinstance(seed.base, ScenarioWithCopyRule) for seed in catalog):
        raise ExpectedAnswerError(
            (ContractViolation(
                "ANSWER_SCENARIO_FORMAT_MISMATCH", ("variants", "duplicate"),
                "Use test cases that give copied evidence a separate ID.",
            ),)
        )


def case_answer_source_issues(
    expected_answer: SourceCheckedCaseAnswer, catalog: ValidatedCatalog
) -> list[ContractViolation]:
    require_extended_case_set(catalog)
    seed = catalog.find(expected_answer.scenario_id, expected_answer.scenario_input_id)
    if seed is None:
        return [
            ContractViolation(
                "ANSWER_INSTANCE_MISMATCH",
                ("scenario_input_id",),
                "The expected answer names a scenario outside the selected case set.",
            )
        ]
    generated = generate_variant(seed.base, expected_answer.evidence_variant)
    instance = generated.instance
    violations: list[ContractViolation] = []
    for field in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(expected_answer, field) != getattr(instance, field):
            violations.append(
                ContractViolation("ANSWER_INSTANCE_MISMATCH", (field,), f"{field} differs")
            )
    if expected_answer.case_id != comparison_case_id(instance.scenario_id, instance.evidence_variant):
        violations.append(ContractViolation(
            "ANSWER_CASE_ID_MISMATCH", ("case_id",), "The answer names a different case.",
        ))
    delivered = {event.evidence_input.evidence_id for event in instance.events}
    cited = set(expected_answer.required_evidence_ids) | set(expected_answer.relevant_evidence_ids)
    for conflict in expected_answer.expected_conflicts:
        cited.update(conflict.evidence_ids())
    if not cited <= delivered:
        violations.append(
            ContractViolation(
                "ANSWER_EVIDENCE_NOT_DELIVERED",
                (),
                "The expected answer cites evidence the case did not supply.",
            )
        )
    expected = {frozenset((eid,)) for eid in delivered}
    if isinstance(generated.expected_changes, ExpectedEvidenceCopies):
        for copy_id, original_id in generated.expected_changes.duplicate_pairs:
            expected.difference_update((frozenset((copy_id,)), frozenset((original_id,))))
            expected.add(frozenset((copy_id, original_id)))
    if {frozenset(group) for group in expected_answer.evidence_equivalence_groups} != expected:
        violations.append(
            ContractViolation(
                "ANSWER_EQUIVALENCE_PARTITION_MISMATCH",
                ("evidence_equivalence_groups",),
                "Group only evidence supplied by the case and keep copies with their original.",
            )
        )
    return violations


@dataclass(frozen=True)
class SourceCheckedAnswerSet:
    cases: Mapping[InstanceKey, SourceCheckedCaseAnswer]
    case_bytes: Mapping[InstanceKey, bytes]

    def case_for(self, scenario_instance_id: str, scenario_input_id: str) -> SourceCheckedCaseAnswer:
        return self.cases[(scenario_instance_id, scenario_input_id)]


def expected_answer_path(case: SourceCheckedCaseAnswer) -> str:
    return f"{case.scenario_id}/{_ANSWER_FILE_NAMES[case.evidence_variant]}"


def load_source_checked_answers(
    root: Path, catalog: ValidatedCatalog
) -> SourceCheckedAnswerSet:
    """Check every answer against the selected scenarios and keep its original bytes."""
    require_extended_case_set(catalog)
    if root.is_symlink() or not root.is_dir():
        raise AnswerSetError((AnswerFileProblem(".", "ANSWER_ROOT_NOT_FOUND"),))
    expected = {
        (instance_id(seed.base.scenario_id, condition), seed.base.scenario_input_id)
        for seed in catalog
        for condition in EVIDENCE_VARIANTS
    }
    problems: list[AnswerFileProblem] = []
    cases: dict[InstanceKey, SourceCheckedCaseAnswer] = {}
    case_bytes: dict[InstanceKey, bytes] = {}
    for relative, path in _package_files(root, problems):
        if path.name not in _ANSWER_FILE_NAMES.values():
            problems.append(AnswerFileProblem(relative, UNEXPECTED_ANSWER_FILE))
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            problems.append(AnswerFileProblem(relative, "UNREADABLE_FILE", type(exc).__name__))
            continue
        try:
            case = load_source_checked_answer_json(raw)
        except (InvalidJsonError, ExpectedAnswerError) as exc:
            problems.append(AnswerFileProblem(relative, "INVALID_ARTIFACT", exc.to_dict()))
            continue
        key = (case.scenario_instance_id, case.scenario_input_id)
        if key not in expected:
            problems.append(AnswerFileProblem(relative, "UNKNOWN_SCENARIO_INSTANCE"))
            continue
        if relative != expected_answer_path(case):
            problems.append(AnswerFileProblem(relative, "PATH_IDENTITY_MISMATCH"))
            continue
        violations = case_answer_source_issues(case, catalog)
        if violations:
            problems.append(
                AnswerFileProblem(
                    relative, "ANSWER_INSTANCE_MISMATCH", [v.to_dict() for v in violations]
                )
            )
            continue
        cases[key] = case
        case_bytes[key] = raw
    problems.extend(
        AnswerFileProblem(".", "MISSING_CASE_ANSWER", f"{sid}@{version}")
        for sid, version in sorted(expected - set(cases))
    )
    if problems:
        raise AnswerSetError(tuple(problems))
    return SourceCheckedAnswerSet(
        MappingProxyType(dict(sorted(cases.items()))),
        MappingProxyType(dict(sorted(case_bytes.items()))),
    )
