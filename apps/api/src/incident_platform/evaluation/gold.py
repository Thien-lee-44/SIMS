"""DEV-only gold cases (EVAL-03 pilot slice, issue #77).

Gold is read only by `incident_platform.evaluation`. It is never a scenario field,
ingestion input or agent input (scenario contract §4), and no runtime package
imports this module (tested). The decisions behind the shape are D1–D7 in
docs/evaluation/development-gold-and-pilot-metrics.md.
"""

import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    model_validator,
)

from incident_platform.contracts.envelope import EnvelopeError, check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.output.model import (
    DECISION_TERMINAL_STATUS,
    RecommendedDecision,
    TerminalStatus,
)
from incident_platform.scenario.catalog import ValidatedCatalog, coverage_matrix
from incident_platform.scenario.model import EvidenceVariant, ScenarioDefinition
from incident_platform.scenario.variants import (
    EVIDENCE_VARIANTS,
    DuplicateVariantOracleV2,
    GeneratedVariant,
    generate_variant,
    instance_id,
)

DEVELOPMENT_GOLD_SCHEMA_ID = "development_gold"
DEVELOPMENT_GOLD_SCHEMA_VERSION = "1.0.0"
SUPPORTED_DEVELOPMENT_GOLD_SCHEMA_VERSIONS = frozenset({DEVELOPMENT_GOLD_SCHEMA_VERSION})
DEVELOPMENT_GOLD_SCHEMA_VERSION_V2 = "2.0.0"
DEVELOPMENT_GOLD_REVISION_V1 = "dev-gold-r1"
DEVELOPMENT_GOLD_REVISION_V2 = "dev-gold-r2"

EvidenceIdSet = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
NonEmptyEvidenceIdSet = Annotated[
    tuple[StableId, ...], Field(min_length=1), AfterValidator(reject_duplicates)
]


class _FrozenGoldModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class GoldConflict(_FrozenGoldModel):
    """An expected unresolved conflict, identified by the evidence on each side (D2).

    An output conflict matches when its citations include at least one ID from each
    side; the model never sees gold, so its conflict IDs are not compared.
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


class DevelopmentGoldCase(_FrozenGoldModel):
    """The draft or reviewed expectation for one DEV scenario instance."""

    schema_id: Literal["development_gold"]
    schema_version: Literal["1.0.0"]
    gold_version: StableId
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    split: Literal["development"]
    author_id: StableId
    reviewer_id: StableId
    review_status: Literal["draft", "reviewed"]
    # Evidence an output should cite to support the expected outcome (recall, D5)...
    required_evidence_ids: EvidenceIdSet
    # ...and every evidence ID that bears on it; citing anything else lowers precision.
    relevant_evidence_ids: EvidenceIdSet
    expected_conflicts: tuple[GoldConflict, ...]
    # Detection only (D3): whether mandatory information is expected to be missing.
    expects_missing_information: StrictBool
    expected_decision: RecommendedDecision
    expected_terminal_status: TerminalStatus

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        violations: list[ContractViolation] = []
        if self.scenario_instance_id != instance_id(self.scenario_id, self.evidence_variant):
            violations.append(
                ContractViolation(
                    "GOLD_INSTANCE_ID_MISMATCH",
                    ("scenario_instance_id",),
                    "the instance ID must be {scenario_id}.{evidence_variant}",
                )
            )
        if self.author_id == self.reviewer_id:
            violations.append(
                ContractViolation(
                    "GOLD_SELF_REVIEW", ("reviewer_id",), "the reviewer must not be the author"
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
        # The same terminal rules as structured_output@1.0.0 (#75 D1–D3), so gold never
        # expects an outcome that the validator would reject.
        violations: list[ContractViolation] = []
        if self.expected_terminal_status != DECISION_TERMINAL_STATUS[self.expected_decision]:
            violations.append(
                ContractViolation(
                    "GOLD_DECISION_TERMINAL_MISMATCH",
                    ("expected_terminal_status",),
                    "the terminal status must match the expected decision",
                )
            )
        if self.expected_decision == "recommend_action" and (
            self.expected_conflicts or self.expects_missing_information
        ):
            violations.append(
                ContractViolation(
                    "GOLD_FINAL_WITH_UNRESOLVED_ITEMS",
                    ("expected_decision",),
                    "a final recommendation cannot leave conflicts or missing information",
                )
            )
        if self.expected_decision == "request_information" and not (
            self.expects_missing_information
        ):
            violations.append(
                ContractViolation(
                    "GOLD_REQUEST_WITHOUT_MISSING_INFORMATION",
                    ("expects_missing_information",),
                    "an information request expects missing information",
                )
            )
        return violations


EvidenceEquivalenceGroup = Annotated[
    tuple[StableId, ...], Field(min_length=1, max_length=2), AfterValidator(reject_duplicates)
]


class DevelopmentGoldCaseV2(_FrozenGoldModel):
    """Exact v2 DEV gold; equivalence is authored metadata, never runtime input."""

    schema_id: Literal["development_gold"]
    schema_version: Literal["2.0.0"]
    gold_version: Literal["dev-gold-r2"]
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    split: Literal["development"]
    author_id: StableId
    reviewer_id: StableId
    review_status: Literal["draft", "reviewed"]
    # Evidence an output should cite to support the expected outcome (recall, D5)...
    required_evidence_ids: EvidenceIdSet
    # ...and every evidence ID that bears on it; citing anything else lowers precision.
    relevant_evidence_ids: EvidenceIdSet
    expected_conflicts: tuple[GoldConflict, ...]
    # Detection only (D3): whether mandatory information is expected to be missing.
    expects_missing_information: StrictBool
    expected_decision: RecommendedDecision
    expected_terminal_status: TerminalStatus

    evidence_equivalence_groups: Annotated[
        tuple[EvidenceEquivalenceGroup, ...], Field(min_length=1)
    ]

    def _legacy_validation_view(self) -> DevelopmentGoldCase:
        # Only an internal common-field validation view: never persisted, exported,
        # scored as r1 or substituted for the v2 artifact (ADR 0011).
        fields = self.model_dump(mode="python", exclude={"evidence_equivalence_groups"})
        fields["schema_version"] = DEVELOPMENT_GOLD_SCHEMA_VERSION
        return DevelopmentGoldCase.model_validate(fields)

    @model_validator(mode="after")
    def _check_equivalence(self) -> Self:
        self._legacy_validation_view()
        violations: list[ContractViolation] = []
        seen: set[str] = set()
        pair_count = 0
        for index, group in enumerate(self.evidence_equivalence_groups):
            overlap = seen.intersection(group)
            if overlap:
                violations.append(
                    ContractViolation(
                        "GOLD_EQUIVALENCE_OVERLAP",
                        ("evidence_equivalence_groups", index),
                        "an evidence ID may belong to exactly one group",
                    )
                )
            seen.update(group)
            pair_count += len(group) == 2
        if pair_count != (1 if self.evidence_variant == "duplicate" else 0):
            violations.append(
                ContractViolation(
                    "GOLD_EQUIVALENCE_PAIR_COUNT",
                    ("evidence_equivalence_groups",),
                    "only the duplicate condition has one authored exact-copy pair",
                )
            )
        if not set(self.required_evidence_ids).union(self.relevant_evidence_ids) <= seen:
            violations.append(
                ContractViolation(
                    "GOLD_EQUIVALENCE_MISSING_REFERENCE",
                    ("evidence_equivalence_groups",),
                    "every required and relevant evidence ID must have a group",
                )
            )
        raise_violations(violations)
        return self


class DevelopmentGoldValidationError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} development-gold violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": DEVELOPMENT_GOLD_SCHEMA_ID,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_development_gold(artifact: object) -> DevelopmentGoldCase:
    if not isinstance(artifact, Mapping):
        raise DevelopmentGoldValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(
        artifact, DEVELOPMENT_GOLD_SCHEMA_ID, SUPPORTED_DEVELOPMENT_GOLD_SCHEMA_VERSIONS
    )
    try:
        return DevelopmentGoldCase.model_validate(artifact)
    except ValidationError as exc:
        raise DevelopmentGoldValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_development_gold_json(raw: str | bytes) -> DevelopmentGoldCase:
    return parse_development_gold(strict_json_loads(raw))


def parse_development_gold_v2(artifact: object) -> DevelopmentGoldCaseV2:
    if not isinstance(artifact, Mapping):
        raise DevelopmentGoldValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(
        artifact, DEVELOPMENT_GOLD_SCHEMA_ID, frozenset({DEVELOPMENT_GOLD_SCHEMA_VERSION_V2})
    )
    try:
        return DevelopmentGoldCaseV2.model_validate(artifact)
    except ValidationError as exc:
        raise DevelopmentGoldValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_development_gold_v2_json(raw: str | bytes) -> DevelopmentGoldCaseV2:
    return parse_development_gold_v2(strict_json_loads(raw))


def gold_instance_violations(
    gold: DevelopmentGoldCase, instance: ScenarioDefinition
) -> list[ContractViolation]:
    """Gold must describe exactly this instance and cite only evidence it delivers."""
    violations: list[ContractViolation] = []
    for field in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(gold, field) != getattr(instance, field):
            violations.append(
                ContractViolation("GOLD_INSTANCE_MISMATCH", (field,), f"{field} differs")
            )
    if instance.split != "development":
        violations.append(
            ContractViolation(
                "GOLD_FOR_NON_DEVELOPMENT_INSTANCE", ("split",), "DEV gold needs a DEV instance"
            )
        )
    delivered = {event.evidence_input.evidence_id for event in instance.events}
    cited: list[tuple[tuple[str | int, ...], str]] = [
        *((("required_evidence_ids", i), e) for i, e in enumerate(gold.required_evidence_ids)),
        *((("relevant_evidence_ids", i), e) for i, e in enumerate(gold.relevant_evidence_ids)),
    ]
    for index, conflict in enumerate(gold.expected_conflicts):
        for side in ("evidence_ids_a", "evidence_ids_b"):
            cited.extend(
                (("expected_conflicts", index, side, i), evidence_id)
                for i, evidence_id in enumerate(getattr(conflict, side))
            )
    violations.extend(
        ContractViolation(
            "GOLD_EVIDENCE_NOT_DELIVERED", loc, f"{evidence_id!r} is not delivered by the instance"
        )
        for loc, evidence_id in cited
        if evidence_id not in delivered
    )
    return violations


@dataclass(frozen=True, slots=True)
class GoldPackageProblem:
    path: str  # relative to the package root, "/" separators; "." is the root
    code: str
    detail: object = None

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, "code": self.code, "detail": self.detail}


class DevelopmentGoldPackageError(ArtifactRejectedError):
    def __init__(self, problems: tuple[GoldPackageProblem, ...]) -> None:
        super().__init__(f"{len(problems)} development-gold package problem(s)")
        self.problems = problems

    def to_dict(self) -> dict[str, object]:
        return {"problems": [problem.to_dict() for problem in self.problems]}


InstanceKey = tuple[str, str]  # (scenario_instance_id, scenario_version)


@dataclass(frozen=True)
class DevelopmentGoldPackage:
    """One gold case per DEV instance *and scenario version* of a validated catalog,
    all of one gold version (a catalog may hold several versions of one scenario)."""

    gold_version: str
    cases: Mapping[InstanceKey, DevelopmentGoldCase]

    def case_for(self, scenario_instance_id: str, scenario_version: str) -> DevelopmentGoldCase:
        return self.cases[(scenario_instance_id, scenario_version)]


def gold_case_path(case: DevelopmentGoldCase | DevelopmentGoldCaseV2) -> str:
    """`<scenario_id>/<scenario_version>/<evidence_variant>.<gold_version>.json`, the
    same version-aware layout as the scenario catalog."""
    return (
        f"{case.scenario_id}/{case.scenario_version}/"
        f"{case.evidence_variant}.{case.gold_version}.json"
    )


def load_development_gold_package(
    root: Path, catalog: ValidatedCatalog, *, gold_version: str
) -> DevelopmentGoldPackage:
    """Load the case of every DEV instance and scenario version of `catalog`.

    Every problem is reported at once. Nothing is read through a symbolic link, so a
    package cannot pull in data from outside its root.
    """
    if not root.is_dir() or _is_link(root):
        raise DevelopmentGoldPackageError((GoldPackageProblem(".", "GOLD_ROOT_NOT_FOUND"),))
    problems: list[GoldPackageProblem] = []
    instances = _development_instances(catalog)
    cases: dict[InstanceKey, DevelopmentGoldCase] = {}
    for relative, path in _package_files(root, problems):
        if gold_version != DEVELOPMENT_GOLD_REVISION_V2 and relative.endswith(
            f".{DEVELOPMENT_GOLD_REVISION_V2}.json"
        ):
            # Retained registered foreign revisions are validated, never blindly skipped.
            foreign = _read_case_v2(relative, path, problems)
            if foreign is not None and relative != gold_case_path(foreign):
                problems.append(GoldPackageProblem(relative, "PATH_IDENTITY_MISMATCH"))
            continue
        if not relative.endswith(f".{gold_version}.json"):
            problems.append(GoldPackageProblem(relative, "UNEXPECTED_FILE"))
            continue
        case = _read_case(relative, path, problems)
        if case is None:
            continue
        if case.gold_version != gold_version or relative != gold_case_path(case):
            problems.append(GoldPackageProblem(relative, "PATH_IDENTITY_MISMATCH"))
            continue
        key = (case.scenario_instance_id, case.scenario_version)
        instance = instances.get(key)
        if instance is None:
            problems.append(GoldPackageProblem(relative, "UNKNOWN_SCENARIO_INSTANCE"))
            continue
        violations = gold_instance_violations(case, instance)
        if violations:
            detail = [violation.to_dict() for violation in violations]
            problems.append(GoldPackageProblem(relative, "GOLD_INSTANCE_MISMATCH", detail))
            continue
        cases[key] = case
    problems.extend(
        GoldPackageProblem(".", "MISSING_GOLD_CASE", f"{instance_id}@{version}")
        for instance_id, version in sorted(set(instances) - set(cases))
    )
    if problems:
        raise DevelopmentGoldPackageError(tuple(problems))
    return DevelopmentGoldPackage(gold_version, MappingProxyType(dict(sorted(cases.items()))))


@dataclass(frozen=True)
class DevelopmentGoldPackageV2:
    gold_version: str
    cases: Mapping[InstanceKey, DevelopmentGoldCaseV2]

    def case_for(self, scenario_instance_id: str, scenario_version: str) -> DevelopmentGoldCaseV2:
        return self.cases[(scenario_instance_id, scenario_version)]


def _gold_v2_generated_violations(
    gold: DevelopmentGoldCaseV2,
    generated: GeneratedVariant,
) -> list[ContractViolation]:
    violations = gold_instance_violations(gold._legacy_validation_view(), generated.instance)
    expected = {
        frozenset((event.evidence_input.evidence_id,)) for event in generated.instance.events
    }
    if isinstance(generated.oracle, DuplicateVariantOracleV2):
        for copy_id, original_id in generated.oracle.duplicate_pairs:
            expected.difference_update((frozenset((copy_id,)), frozenset((original_id,))))
            expected.add(frozenset((copy_id, original_id)))
    actual = {frozenset(group) for group in gold.evidence_equivalence_groups}
    if actual != expected:
        violations.append(
            ContractViolation(
                "GOLD_EQUIVALENCE_PARTITION_MISMATCH",
                ("evidence_equivalence_groups",),
                "authored groups must exactly match delivered singletons and the source copy oracle",
            )
        )
    return violations


def gold_catalog_violations_v2(
    gold: DevelopmentGoldCaseV2,
    catalog: ValidatedCatalog,
) -> list[ContractViolation]:
    # The selector guarantees one revision per base and preserves full-history validation.
    coverage_matrix(catalog)
    seed = catalog.find(gold.scenario_id, gold.scenario_version)
    if seed is None:
        return [
            ContractViolation(
                "GOLD_INSTANCE_MISMATCH",
                ("scenario_version",),
                "gold does not name a selected scenario revision",
            )
        ]
    return _gold_v2_generated_violations(gold, generate_variant(seed.base, gold.evidence_variant))


def load_development_gold_package_v2(
    root: Path,
    catalog: ValidatedCatalog,
) -> DevelopmentGoldPackageV2:
    """Read exact r2 cases for an explicit release; validate retained registered files."""
    coverage_matrix(catalog)
    if not root.is_dir() or _is_link(root):
        raise DevelopmentGoldPackageError((GoldPackageProblem(".", "GOLD_ROOT_NOT_FOUND"),))
    problems: list[GoldPackageProblem] = []
    generated = {
        (
            instance_id(seed.base.scenario_id, condition),
            seed.base.scenario_version,
        ): generate_variant(seed.base, condition)
        for seed in catalog
        if seed.base.split == "development"
        for condition in EVIDENCE_VARIANTS
    }
    cases: dict[InstanceKey, DevelopmentGoldCaseV2] = {}
    for relative, path in _package_files(root, problems):
        if relative.endswith(f".{DEVELOPMENT_GOLD_REVISION_V1}.json"):
            foreign = _read_case(relative, path, problems)
            if foreign is not None and relative != gold_case_path(foreign):
                problems.append(GoldPackageProblem(relative, "PATH_IDENTITY_MISMATCH"))
            continue
        if not relative.endswith(f".{DEVELOPMENT_GOLD_REVISION_V2}.json"):
            problems.append(GoldPackageProblem(relative, "UNEXPECTED_FILE"))
            continue
        case = _read_case_v2(relative, path, problems)
        if case is None:
            continue
        if relative != gold_case_path(case):
            problems.append(GoldPackageProblem(relative, "PATH_IDENTITY_MISMATCH"))
            continue
        key = (case.scenario_instance_id, case.scenario_version)
        source = generated.get(key)
        if source is None:
            problems.append(GoldPackageProblem(relative, "UNKNOWN_SCENARIO_INSTANCE"))
            continue
        violations = _gold_v2_generated_violations(case, source)
        if violations:
            problems.append(
                GoldPackageProblem(
                    relative, "GOLD_INSTANCE_MISMATCH", [v.to_dict() for v in violations]
                )
            )
            continue
        cases[key] = case
    problems.extend(
        GoldPackageProblem(".", "MISSING_GOLD_CASE", f"{sid}@{version}")
        for sid, version in sorted(set(generated) - set(cases))
    )
    if problems:
        raise DevelopmentGoldPackageError(tuple(problems))
    return DevelopmentGoldPackageV2(
        DEVELOPMENT_GOLD_REVISION_V2, MappingProxyType(dict(sorted(cases.items())))
    )


def _read_case_v2(
    relative: str,
    path: Path,
    problems: list[GoldPackageProblem],
) -> DevelopmentGoldCaseV2 | None:
    try:
        data = path.read_bytes()
    except OSError as exc:
        problems.append(GoldPackageProblem(relative, "UNREADABLE_FILE", type(exc).__name__))
        return None
    try:
        return load_development_gold_v2_json(data)
    except (InvalidJsonError, EnvelopeError, DevelopmentGoldValidationError) as exc:
        problems.append(GoldPackageProblem(relative, "INVALID_ARTIFACT", exc.to_dict()))
        return None


def _package_files(root: Path, problems: list[GoldPackageProblem]) -> list[tuple[str, Path]]:
    """Regular files under `root`, as "/"-separated relative paths; links are reported,
    never followed."""
    found: list[tuple[str, Path]] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        for path in sorted(directory.iterdir()):
            relative = path.relative_to(root).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode) or path.is_junction():
                problems.append(GoldPackageProblem(relative, "SYMLINK_NOT_ALLOWED"))
            elif stat.S_ISDIR(mode):
                pending.append(path)
            elif not stat.S_ISREG(mode):
                problems.append(GoldPackageProblem(relative, "UNEXPECTED_FILE"))
            elif relative != "README.md":
                found.append((relative, path))
    return sorted(found)


def _is_link(path: Path) -> bool:
    # A Windows junction is not a symbolic link to `is_symlink`, but it is followed
    # all the same (review of #85).
    return path.is_symlink() or path.is_junction()


def _development_instances(catalog: ValidatedCatalog) -> dict[InstanceKey, ScenarioDefinition]:
    instances: dict[InstanceKey, ScenarioDefinition] = {}
    for seed in catalog.seeds:
        if seed.base.split != "development":
            continue
        for condition in EVIDENCE_VARIANTS:
            generated = generate_variant(seed.base, condition).instance
            instances[(generated.scenario_instance_id, generated.scenario_version)] = generated
    return instances


def _read_case(
    relative: str, path: Path, problems: list[GoldPackageProblem]
) -> DevelopmentGoldCase | None:
    try:
        data = path.read_bytes()
    except OSError as exc:
        # Unreadable or removed while loading: one more problem in the aggregate
        # report, not an abort of it (review of #89). Only the exception type is kept.
        problems.append(GoldPackageProblem(relative, "UNREADABLE_FILE", type(exc).__name__))
        return None
    try:
        return load_development_gold_json(data)
    except (InvalidJsonError, EnvelopeError, DevelopmentGoldValidationError) as exc:
        problems.append(GoldPackageProblem(relative, "INVALID_ARTIFACT", exc.to_dict()))
        return None


def _duplicate_conflict_sides(conflicts: tuple[GoldConflict, ...]) -> list[ContractViolation]:
    """Two gold conflicts over the same two sides are one conflict counted twice; D2
    matches one output conflict to one gold conflict, so recall could never reach 1."""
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


def _duplicate_conflict_ids(conflicts: tuple[GoldConflict, ...]) -> list[ContractViolation]:
    seen: set[str] = set()
    violations: list[ContractViolation] = []
    for index, conflict in enumerate(conflicts):
        if conflict.conflict_id in seen:
            violations.append(
                ContractViolation(
                    "DUPLICATE_COMPONENT_ID",
                    ("expected_conflicts", index, "conflict_id"),
                    "conflict_id is already used",
                )
            )
        seen.add(conflict.conflict_id)
    return violations
