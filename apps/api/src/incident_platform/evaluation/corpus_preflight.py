"""Fail-closed structural admission for the future 24-base EVAL corpus.

This module selects already validated scenario sources and checks the distribution
required by issue #132. It does not author content, inspect gold, freeze a release,
or create a runtime-visible oracle.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from incident_platform.scenario.catalog import (
    SeedScenario,
    ValidatedCatalog,
    select_catalog_release,
)
from incident_platform.scenario.model import Difficulty, IncidentFamily
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

Selection = tuple[str, str]
FAMILIES: tuple[IncidentFamily, ...] = ("fire_smoke", "equipment_utility")
DIFFICULTIES: tuple[Difficulty, ...] = ("simple", "medium", "complex")


@dataclass(frozen=True)
class CorpusProblem:
    code: str
    detail: str


class CorpusPreflightError(ValueError):
    def __init__(self, problems: tuple[CorpusProblem, ...]) -> None:
        super().__init__(", ".join(problem.code for problem in problems))
        self.problems = problems


@dataclass(frozen=True)
class CorpusPreflight:
    """A transient admission result, not an artifact or freeze receipt."""

    development_sources: tuple[Selection, ...]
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
    return select_catalog_release(catalog, selections).seeds


def preflight_evaluation_corpus(
    catalog: ValidatedCatalog,
    *,
    development: Sequence[Selection],
    evaluation: Sequence[Selection],
) -> CorpusPreflight:
    """Require the exact structural target before any gold review or freeze step.

    The source catalog has already validated that each base deterministically
    generates all six evidence conditions. This gate additionally requires the
    #132 split, family, difficulty, and duplicate-policy source-version boundaries.
    """
    if not isinstance(catalog, ValidatedCatalog):
        raise TypeError("corpus preflight requires a validated scenario catalog")
    development_seeds = _selected(catalog, development)
    evaluation_seeds = _selected(catalog, evaluation)
    selected = (*development_seeds, *evaluation_seeds)
    problems: list[CorpusProblem] = []

    if len(development_seeds) != 8:
        problems.append(CorpusProblem("DEVELOPMENT_BASE_COUNT", "expected 8 development bases"))
    if len(evaluation_seeds) != 16:
        problems.append(CorpusProblem("EVALUATION_BASE_COUNT", "expected 16 evaluation bases"))

    identities = [seed.base.scenario_id for seed in selected]
    if len(set(identities)) != len(identities):
        problems.append(
            CorpusProblem(
                "CROSS_SPLIT_BASE_REUSE",
                "one base identity cannot appear in both development and evaluation",
            )
        )

    for expected_split, seeds in (
        ("development", development_seeds),
        ("evaluation", evaluation_seeds),
    ):
        for seed in seeds:
            if seed.base.split != expected_split:
                problems.append(
                    CorpusProblem(
                        "SOURCE_SPLIT_MISMATCH",
                        f"{seed.base.scenario_id}@{seed.base.scenario_version} "
                        f"is not {expected_split}",
                    )
                )
            if seed.base.schema_version != "2.0.0":
                problems.append(
                    CorpusProblem(
                        "DUPLICATE_POLICY_SOURCE_VERSION",
                        f"{seed.base.scenario_id}@{seed.base.scenario_version} "
                        "is not scenario_base@2.0.0",
                    )
                )
            if len(seed.base.incident_families) != 1:
                problems.append(
                    CorpusProblem(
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
                CorpusProblem("FAMILY_BASE_COUNT", f"{family} requires exactly 12 bases")
            )
        for difficulty in DIFFICULTIES:
            if difficulty_counts[family, difficulty] != 4:
                problems.append(
                    CorpusProblem(
                        "FAMILY_DIFFICULTY_COUNT",
                        f"{family}/{difficulty} requires exactly 4 bases",
                    )
                )
    if problems:
        raise CorpusPreflightError(tuple(problems))

    return CorpusPreflight(
        development_sources=tuple(
            (seed.base.scenario_id, seed.base.scenario_version) for seed in development_seeds
        ),
        evaluation_sources=tuple(
            (seed.base.scenario_id, seed.base.scenario_version) for seed in evaluation_seeds
        ),
        base_count=len(selected),
        instance_count=len(selected) * len(EVIDENCE_VARIANTS),
        family_counts=tuple(sorted(family_counts.items())),
        family_difficulty_counts=tuple(
            (family, difficulty, count)
            for (family, difficulty), count in sorted(difficulty_counts.items())
        ),
    )
