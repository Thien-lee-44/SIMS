"""Check the size, groups and sample split of the existing case sets."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from incident_platform.scenario.catalog import (
    SeedScenario,
    ValidatedCatalog,
    select_scenario_inputs,
)
from incident_platform.scenario.model import Difficulty, IncidentFamily
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, ScenarioWithCopyRule

Selection = tuple[str, str]
FAMILIES: tuple[IncidentFamily, ...] = ("fire_smoke", "equipment_utility")
DIFFICULTIES: tuple[Difficulty, ...] = ("simple", "medium", "complex")


@dataclass(frozen=True)
class CaseSetProblem:
    code: str
    detail: str


class CaseSetError(ValueError):
    def __init__(self, problems: tuple[CaseSetProblem, ...]) -> None:
        super().__init__(", ".join(problem.code for problem in problems))
        self.problems = problems


@dataclass(frozen=True)
class CaseSetCheck:
    """The selected inputs and counts used to check a case set."""

    sample_sources: tuple[Selection, ...]
    evaluation_sources: tuple[Selection, ...]
    base_count: int
    instance_count: int
    family_counts: tuple[tuple[IncidentFamily, int], ...]
    family_difficulty_counts: tuple[tuple[IncidentFamily, Difficulty, int], ...]


def _selected(
    catalog: ValidatedCatalog,
    selections: Sequence[Selection],
) -> tuple[SeedScenario, ...]:
    if not selections:
        return ()
    return select_scenario_inputs(catalog, selections).seeds


def check_evaluation_case_sets(
    catalog: ValidatedCatalog,
    *,
    sample: Sequence[Selection],
    evaluation: Sequence[Selection],
) -> CaseSetCheck:
    """Check the selected case set before reviewing its answers.

    After the catalog checks all six evidence conditions, check the group,
    incident family, difficulty and report copy rules for each base case.
    """
    if not isinstance(catalog, ValidatedCatalog):
        raise TypeError("Check the case catalog before selecting cases.")
    sample_seeds = _selected(catalog, sample)
    evaluation_seeds = _selected(catalog, evaluation)
    selected = (*sample_seeds, *evaluation_seeds)
    problems: list[CaseSetProblem] = []

    if len(sample_seeds) != 8:
        problems.append(CaseSetProblem("SAMPLE_BASE_COUNT", "Select eight sample base cases."))
    if len(evaluation_seeds) != 16:
        problems.append(CaseSetProblem("EVALUATION_BASE_COUNT", "Select sixteen evaluation base cases."))

    identities = [seed.base.scenario_id for seed in selected]
    if len(set(identities)) != len(identities):
        problems.append(
            CaseSetProblem(
                "CROSS_SPLIT_BASE_REUSE",
                "Choose different base cases for the sample and evaluation sets.",
            )
        )

    for expected_split, seeds in (
        ("sample", sample_seeds),
        ("evaluation", evaluation_seeds),
    ):
        for seed in seeds:
            if seed.base.split != expected_split:
                problems.append(
                    CaseSetProblem(
                        "SOURCE_SPLIT_MISMATCH",
                        f"{seed.base.scenario_id}@{seed.base.scenario_input_id} "
                        f"is not {expected_split}",
                    )
                )
            if not isinstance(seed.base, ScenarioWithCopyRule):
                problems.append(
                    CaseSetProblem(
                        "COPY_NEEDS_SEPARATE_ID",
                        f"{seed.base.scenario_id}@{seed.base.scenario_input_id} "
                        "must give copied evidence a separate ID",
                    )
                )
            if len(seed.base.incident_families) != 1:
                problems.append(
                    CaseSetProblem(
                        "CORPUS_FAMILY_AMBIGUOUS",
                        f"{seed.base.scenario_id} must occupy exactly one corpus family stratum",
                    )
                )

    family_counts: Counter[IncidentFamily] = Counter()
    difficulty_counts: Counter[tuple[IncidentFamily, Difficulty]] = Counter()
    for seed in selected:
        for family in seed.base.incident_families:
            family_counts[family] += 1
            difficulty_counts[family, seed.base.difficulty] += 1
    for family in FAMILIES:
        if family_counts[family] != 12:
            problems.append(
                CaseSetProblem("FAMILY_BASE_COUNT", f"{family} requires exactly 12 bases")
            )
        for difficulty in DIFFICULTIES:
            if difficulty_counts[family, difficulty] != 4:
                problems.append(
                    CaseSetProblem(
                        "FAMILY_DIFFICULTY_COUNT",
                        f"{family}/{difficulty} requires exactly 4 bases",
                    )
                )
    if problems:
        raise CaseSetError(tuple(problems))

    return CaseSetCheck(
        sample_sources=tuple(
            (seed.base.scenario_id, seed.base.scenario_input_id) for seed in sample_seeds
        ),
        evaluation_sources=tuple(
            (seed.base.scenario_id, seed.base.scenario_input_id) for seed in evaluation_seeds
        ),
        base_count=len(selected),
        instance_count=len(selected) * len(EVIDENCE_VARIANTS),
        family_counts=tuple(sorted(family_counts.items())),
        family_difficulty_counts=tuple(
            (family, difficulty, count)
            for (family, difficulty), count in sorted(difficulty_counts.items())
        ),
    )
