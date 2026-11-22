"""ADR 0022: exact DEV8 pilot gold, isolated from legacy readers and runtime."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, StrictStr, ValidationError, model_validator

from incident_platform.contracts.envelope import EnvelopeError, check_envelope
from incident_platform.contracts.errors import (
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.evaluation.gold import (
    DEVELOPMENT_GOLD_SCHEMA_ID,
    DevelopmentGoldPackageError,
    DevelopmentGoldValidationError,
    EvidenceEquivalenceGroup,
    EvidenceIdSet,
    GoldConflict,
    GoldPackageProblem,
    InstanceKey,
    _duplicate_conflict_ids,
    _duplicate_conflict_sides,
    _FrozenGoldModel,
    _is_link,
    _package_files,
)
from incident_platform.output.model import (
    DECISION_TERMINAL_STATUS,
    RecommendedDecision,
    TerminalStatus,
)
from incident_platform.scenario.catalog import ValidatedCatalog, coverage_matrix
from incident_platform.scenario.development_release import DEVELOPMENT_RELEASES
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.variants import (
    EVIDENCE_VARIANTS,
    DuplicateVariantOracleV2,
    generate_variant,
    instance_id,
)

DEVELOPMENT_GOLD_SCHEMA_VERSION_V3 = "3.0.0"
DEVELOPMENT_GOLD_REVISION_V3 = "dev-gold-r3"
PILOT_TASK_PROFILE = "pilot-decision-class-r1"
Digest = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]


class DevelopmentGoldCaseV3(_FrozenGoldModel):
    """Exact v3 DEV8 pilot gold; equivalence is authored metadata, never runtime input."""

    schema_id: Literal["development_gold"]
    schema_version: Literal["3.0.0"]
    gold_version: Literal["dev-gold-r3"]
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    split: Literal["development"]
    author_id: StableId
    author_kind: Literal["automated"]
    authoring_ref: StableId
    annotation_status: Literal["draft"]
    task_profile: Literal["pilot-decision-class-r1"]
    source_scenario_sha256: Digest
    derived_from_gold_sha256: Digest | None
    annotation_rationale: Annotated[StrictStr, Field(min_length=1, max_length=4000)]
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

    def _check_semantics(self) -> Self:
        violations: list[ContractViolation] = []
        if self.scenario_instance_id != instance_id(self.scenario_id, self.evidence_variant):
            violations.append(
                ContractViolation(
                    "GOLD_INSTANCE_ID_MISMATCH",
                    ("scenario_instance_id",),
                    "the instance ID must be {scenario_id}.{evidence_variant}",
                )
            )
        if not self.annotation_rationale.strip():
            violations.append(
                ContractViolation(
                    "GOLD_BLANK_RATIONALE",
                    ("annotation_rationale",),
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


def parse_development_gold_v3(artifact: object) -> DevelopmentGoldCaseV3:
    if not isinstance(artifact, Mapping):
        raise DevelopmentGoldValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(
        artifact, DEVELOPMENT_GOLD_SCHEMA_ID, frozenset({DEVELOPMENT_GOLD_SCHEMA_VERSION_V3})
    )
    try:
        return DevelopmentGoldCaseV3.model_validate(artifact)
    except ValidationError as exc:
        raise DevelopmentGoldValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_development_gold_v3_json(raw: str | bytes) -> DevelopmentGoldCaseV3:
    return parse_development_gold_v3(strict_json_loads(raw))


def require_dev8_catalog(catalog: ValidatedCatalog) -> None:
    """A release choice is explicit, never inferred from a convenient partial package."""
    coverage_matrix(catalog)
    actual = {(seed.base.scenario_id, seed.base.scenario_version) for seed in catalog}
    if actual != set(DEVELOPMENT_RELEASES["dev8-r1"]):
        raise DevelopmentGoldValidationError(
            (ContractViolation("GOLD_DEV8_SELECTION", (), "v3 requires the exact DEV8 release"),)
        )
    if any(
        seed.base.split != "development" or seed.base.schema_version != "2.0.0" for seed in catalog
    ):
        raise DevelopmentGoldValidationError(
            (
                ContractViolation(
                    "GOLD_DEV8_SOURCE_VERSION", (), "DEV8 requires development scenario_base2"
                ),
            )
        )


def gold_catalog_violations_v3(
    gold: DevelopmentGoldCaseV3, catalog: ValidatedCatalog
) -> list[ContractViolation]:
    require_dev8_catalog(catalog)
    seed = catalog.find(gold.scenario_id, gold.scenario_version)
    if seed is None:
        return [
            ContractViolation(
                "GOLD_INSTANCE_MISMATCH",
                ("scenario_version",),
                "gold does not name a selected scenario revision",
            )
        ]
    generated = generate_variant(seed.base, gold.evidence_variant)
    instance = generated.instance
    violations: list[ContractViolation] = []
    for field in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(gold, field) != getattr(instance, field):
            violations.append(
                ContractViolation("GOLD_INSTANCE_MISMATCH", (field,), f"{field} differs")
            )
    delivered = {event.evidence_input.evidence_id for event in instance.events}
    cited = set(gold.required_evidence_ids) | set(gold.relevant_evidence_ids)
    for conflict in gold.expected_conflicts:
        cited.update(conflict.evidence_ids())
    if not cited <= delivered:
        violations.append(
            ContractViolation(
                "GOLD_EVIDENCE_NOT_DELIVERED",
                (),
                "gold cites evidence not delivered by the instance",
            )
        )
    expected = {frozenset((eid,)) for eid in delivered}
    if isinstance(generated.oracle, DuplicateVariantOracleV2):
        for copy_id, original_id in generated.oracle.duplicate_pairs:
            expected.difference_update((frozenset((copy_id,)), frozenset((original_id,))))
            expected.add(frozenset((copy_id, original_id)))
    if {frozenset(group) for group in gold.evidence_equivalence_groups} != expected:
        violations.append(
            ContractViolation(
                "GOLD_EQUIVALENCE_PARTITION_MISMATCH",
                ("evidence_equivalence_groups",),
                "authored partition must match exact delivered evidence and source copy oracle",
            )
        )
    return violations


@dataclass(frozen=True)
class DevelopmentGoldPackageV3:
    gold_version: str
    cases: Mapping[InstanceKey, DevelopmentGoldCaseV3]

    def case_for(self, scenario_instance_id: str, scenario_version: str) -> DevelopmentGoldCaseV3:
        return self.cases[(scenario_instance_id, scenario_version)]


def gold_case_path_v3(case: DevelopmentGoldCaseV3) -> str:
    return f"{case.scenario_id}/{case.scenario_version}/{case.evidence_variant}.{case.gold_version}.json"


def load_development_gold_package_v3(
    root: Path, catalog: ValidatedCatalog
) -> DevelopmentGoldPackageV3:
    """Homogeneous48-case package. Foreign revisions are rejected, never adapted."""
    require_dev8_catalog(catalog)
    if not root.is_dir() or _is_link(root):
        raise DevelopmentGoldPackageError((GoldPackageProblem(".", "GOLD_ROOT_NOT_FOUND"),))
    expected = {
        (instance_id(seed.base.scenario_id, condition), seed.base.scenario_version)
        for seed in catalog
        for condition in EVIDENCE_VARIANTS
    }
    problems: list[GoldPackageProblem] = []
    cases: dict[InstanceKey, DevelopmentGoldCaseV3] = {}
    for relative, path in _package_files(root, problems):
        if not relative.endswith(f".{DEVELOPMENT_GOLD_REVISION_V3}.json"):
            problems.append(GoldPackageProblem(relative, "UNEXPECTED_FILE"))
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            problems.append(GoldPackageProblem(relative, "UNREADABLE_FILE", type(exc).__name__))
            continue
        try:
            case = load_development_gold_v3_json(raw)
        except (InvalidJsonError, EnvelopeError, DevelopmentGoldValidationError) as exc:
            problems.append(GoldPackageProblem(relative, "INVALID_ARTIFACT", exc.to_dict()))
            continue
        if relative != gold_case_path_v3(case):
            problems.append(GoldPackageProblem(relative, "PATH_IDENTITY_MISMATCH"))
            continue
        key = (case.scenario_instance_id, case.scenario_version)
        if key not in expected:
            problems.append(GoldPackageProblem(relative, "UNKNOWN_SCENARIO_INSTANCE"))
            continue
        violations = gold_catalog_violations_v3(case, catalog)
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
        for sid, version in sorted(expected - set(cases))
    )
    if problems:
        raise DevelopmentGoldPackageError(tuple(problems))
    return DevelopmentGoldPackageV3(
        DEVELOPMENT_GOLD_REVISION_V3, MappingProxyType(dict(sorted(cases.items())))
    )
