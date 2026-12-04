"""Check expected answer files and define their fields."""

import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.reply_check_codes import DUPLICATE_COMPONENT_ID

UNEXPECTED_ANSWER_FILE: Final = "UNEXPECTED_FILE"


SAVED_ANSWER_SCHEMA_ID = "expected_case_answer"


EvidenceIdSet = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


NonEmptyEvidenceIdSet = Annotated[
    tuple[StableId, ...], Field(min_length=1), AfterValidator(reject_duplicates)
]


class _SavedAnswerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ExpectedConflict(_SavedAnswerModel):
    """An expected unresolved conflict, identified by the evidence on each side (D2).

    An output conflict matches when its citations include at least one ID from each
    side; match conflicts by their evidence instead of model IDs.
    """

    conflict_id: StableId
    evidence_ids_a: NonEmptyEvidenceIdSet
    evidence_ids_b: NonEmptyEvidenceIdSet

    @model_validator(mode="after")
    def _require_disjoint_sides(self) -> Self:
        if set(self.evidence_ids_a) & set(self.evidence_ids_b):
            raise_violations(
                [
                    ContractViolation(
                        "CONFLICT_SIDES_OVERLAP",
                        ("evidence_ids_b",),
                        "an evidence ID cannot be on both sides of a conflict",
                    )
                ]
            )
        return self

    def evidence_ids(self) -> frozenset[str]:
        return frozenset(self.evidence_ids_a) | frozenset(self.evidence_ids_b)


EvidenceEquivalenceGroup = Annotated[
    tuple[StableId, ...], Field(min_length=1, max_length=2), AfterValidator(reject_duplicates)
]


class ExpectedAnswerError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} expected answer check failures")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": SAVED_ANSWER_SCHEMA_ID,
            "violations": [violation.to_dict() for violation in self.violations],
        }


@dataclass(frozen=True, slots=True)
class AnswerFileProblem:
    path: str  # relative to the package root, "/" separators; "." is the root
    code: str
    detail: object = None

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, "code": self.code, "detail": self.detail}


class AnswerSetError(ArtifactRejectedError):
    def __init__(self, problems: tuple[AnswerFileProblem, ...]) -> None:
        super().__init__(f"{len(problems)} expected answer file problems")
        self.problems = problems

    def to_dict(self) -> dict[str, object]:
        return {"problems": [problem.to_dict() for problem in self.problems]}


InstanceKey = tuple[str, str]  # (scenario_instance_id, scenario_input_id)


def _package_files(root: Path, problems: list[AnswerFileProblem]) -> list[tuple[str, Path]]:
    """Regular files under `root`, as "/"-separated relative paths; links are reported,
    never followed."""
    found: list[tuple[str, Path]] = []
    folders_to_read = [root]
    while folders_to_read:
        directory = folders_to_read.pop()
        for path in sorted(directory.iterdir()):
            relative = path.relative_to(root).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                problems.append(AnswerFileProblem(relative, "SYMLINK_NOT_ALLOWED"))
            elif stat.S_ISDIR(mode):
                folders_to_read.append(path)
            elif not stat.S_ISREG(mode):
                problems.append(AnswerFileProblem(relative, UNEXPECTED_ANSWER_FILE))
            elif relative != "README.md":
                found.append((relative, path))
    return sorted(found)


def _duplicate_conflict_sides(conflicts: tuple[ExpectedConflict, ...]) -> list[ContractViolation]:
    """Conflicts with the same two sides count as one. The score
    matches one output conflict to one expected conflict, so recall could never reach 1."""
    seen: set[frozenset[frozenset[str]]] = set()
    violations: list[ContractViolation] = []
    for index, conflict in enumerate(conflicts):
        sides = frozenset((frozenset(conflict.evidence_ids_a), frozenset(conflict.evidence_ids_b)))
        if sides in seen:
            violations.append(
                ContractViolation(
                    "DUPLICATE_CONFLICT_EVIDENCE_SET",
                    ("expected_conflicts", index),
                    "another conflict already has the same two evidence sides",
                )
            )
        seen.add(sides)
    return violations


def _duplicate_conflict_ids(conflicts: tuple[ExpectedConflict, ...]) -> list[ContractViolation]:
    seen: set[str] = set()
    violations: list[ContractViolation] = []
    for index, conflict in enumerate(conflicts):
        if conflict.conflict_id in seen:
            violations.append(
                ContractViolation(
                    DUPLICATE_COMPONENT_ID,
                    ("expected_conflicts", index, "conflict_id"),
                    "conflict_id is already used",
                )
            )
        seen.add(conflict.conflict_id)
    return violations
