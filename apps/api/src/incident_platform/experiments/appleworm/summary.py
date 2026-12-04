"""Paired statistics for the declared AppleWorm measurement study.

Each physical episode is resampled as a whole across observation conditions,
reading budgets and selection methods. Unresolved decisions remain in the
scored population. This module writes tables and does not render figures.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager
from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from .files import Record, file_hash, read_object, read_records, utc_now, write_json
from .settings import (
    BOOTSTRAP_REPETITIONS,
    BOOTSTRAP_SEED,
    BUDGETS,
    DEFAULT_DEADLINE_SECONDS,
    EPISODE_COUNT,
    FAULT_EPISODE_COUNT,
    NORMAL_EPISODE_COUNT,
    POLICIES,
    WORLDS,
    Policy,
    World,
)


class BinomialResult(Protocol):
    @property
    def pvalue(self) -> float: ...


class BinomialTest(Protocol):
    def __call__(
        self, k: int, n: int, p: float, *, alternative: Literal["two-sided"]
    ) -> BinomialResult: ...


class ThreadLimits(Protocol):
    def __call__(self, *, limits: int) -> AbstractContextManager[object]: ...


# These libraries do not ship typed interfaces. Keep the import boundary
# limited to the exact result and context-manager APIs used by this analysis.
binomtest = cast(BinomialTest, import_module("scipy.stats").binomtest)
threadpool_limits = cast(ThreadLimits, import_module("threadpoolctl").threadpool_limits)

ResultIndex = dict[tuple[str, str, int, str], Record]
Metadata = dict[str, Record]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Group = tuple[str, str, str, IntArray]
PRIMARY_BUDGET = 6
CELLS = tuple((world, budget) for world in WORLDS for budget in BUDGETS)

KEY_FIELDS = (
    "episode_id",
    "layout",
    "layout_split",
    "handler",
    "mechanism",
    "expected_source",
    "is_fault",
    "normal_variant",
)
EXTRA_META_FIELDS = (
    "fault_applied_to_initial_query_sample",
    "sensor_bias_unobservable_in_query_window",
    "sensor_bias_unobservable_in_passive_and_query_window",
    "injected_strength",
)
FLAG_FIELDS = (
    "correct",
    "wrong",
    "undecided",
    "false_normal",
    "normal_false_commit",
    "timed_out",
    "correct_090",
    "wrong_090",
    "undecided_090",
    "false_normal_active_fault",
    "fault_active_at_decision",
)
NUMERIC_FIELDS = (
    "stop_seconds",
    "point_reads",
    "missing_reads",
    "missed_room_minutes",
    "extra_room_minutes",
    "decision_cpu_ms",
    "common_cpu_ms",
    "ranking_cpu_ms",
    "decision_wall_ms",
    "decision_count",
    "likelihood_cpu_ms",
    "initial_cpu_ms",
    "tracking_cpu_ms",
)
# Each metric is (name, unit, eligibility). Safety rates use conditional
# episode counts even when a table also contains normal and fault episodes.
METRICS = (
    ("correct", "fraction", "all"),
    ("wrong", "fraction", "all"),
    ("undecided", "fraction", "all"),
    ("correct_090", "fraction", "all"),
    ("wrong_090", "fraction", "all"),
    ("undecided_090", "fraction", "all"),
    ("false_normal", "fraction_of_faults", "fault"),
    ("normal_false_commit", "fraction_of_normals", "normal"),
    ("false_normal_090", "fraction_of_faults", "fault"),
    ("normal_false_commit_090", "fraction_of_normals", "normal"),
    ("false_normal_active_fault", "fraction_of_faults", "fault"),
    ("fault_active_at_decision", "fraction_of_faults", "fault"),
    ("stop_seconds", "seconds", "all"),
    ("point_reads", "simulated_point_reads", "all"),
    ("missing_reads", "missing_reads", "all"),
    ("missed_room_minutes", "room_minutes", "all"),
    ("extra_room_minutes", "room_minutes", "all"),
    ("decision_cpu_ms", "milliseconds", "all"),
    ("common_cpu_ms", "milliseconds", "all"),
    ("ranking_cpu_ms", "milliseconds", "all"),
    ("decision_wall_ms", "milliseconds", "all"),
    ("decision_count", "decisions", "all"),
    ("likelihood_cpu_ms", "milliseconds", "all"),
    ("initial_cpu_ms", "milliseconds", "all"),
    ("tracking_cpu_ms", "milliseconds", "all"),
    ("total_cpu_ms", "milliseconds", "all"),
    ("penalized_time_seconds", "seconds", "all"),
    ("penalized_time_seconds_090", "seconds", "all"),
    ("timed_out", "fraction", "all"),
)
MEDIANS = (
    ("conditional_commit_median_seconds", "seconds", "committed"),
    ("correct_commit_median_seconds", "seconds", "correctly_committed"),
)
ALL_METRICS = METRICS + MEDIANS
METRIC_INDEX = {name: i for i, (name, _, _) in enumerate(ALL_METRICS)}


def validate_analysis_plan(plan: Record) -> None:
    """Reject settings that would describe a different analysis from this code."""
    expected: dict[str, Record] = {
        "design": {
            "episodes": EPISODE_COUNT,
            "fault_episodes": FAULT_EPISODE_COUNT,
            "normal_episodes": NORMAL_EPISODE_COUNT,
            "worlds": list(WORLDS),
            "budgets": list(BUDGETS),
            "policies": list(POLICIES),
        },
        "primary_family": {
            "world": World.BASELINE,
            "budget": PRIMARY_BUDGET,
            "population": "all_fault_episodes",
            "metric": "correct",
            "comparisons": "expected_loss minus each of four published-ranking comparators",
            "test": "two-sided exact McNemar",
            "multiplicity": "Holm step-down adjustment over these four p-values only",
            "alpha": 0.05,
        },
        "bootstrap": {
            "replicates": BOOTSTRAP_REPETITIONS,
            "seed": BOOTSTRAP_SEED,
            "strata": ["layout", "handler", "mechanism"],
            "unit": "whole episode_id",
            "pairing": "same episode resampling weights across policies and all twelve world/budget cells",
            "interval": "pointwise 2.5th and 97.5th percentile",
        },
    }
    for section, fields in expected.items():
        saved = plan.get(section)
        if not isinstance(saved, dict):
            raise TypeError(f"The analysis plan needs the declared {section} settings.")
        for name, value in fields.items():
            if saved.get(name) != value:
                raise ValueError(
                    f"The analysis plan differs from the implemented study: {section}.{name}"
                )
    interpretation = plan.get("interpretation")
    if (
        not isinstance(interpretation, list)
        or not interpretation
        or any(not isinstance(item, str) or not item for item in interpretation)
    ):
        raise ValueError("The analysis plan must state how to interpret its results.")


def number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def flag(value: object) -> bool:
    if value in (True, 1, "true", "True", "1"):
        return True
    if value in (False, 0, "false", "False", "0"):
        return False
    raise ValueError(f"Expected a boolean flag, got {value!r}")


def validate(
    rows: Sequence[Record],
    expected_episodes: int,
    truth_path: Sequence[Path],
    *,
    policies: Sequence[str] = POLICIES,
) -> tuple[ResultIndex, Metadata, set[str]]:
    if not policies or len(set(policies)) != len(policies):
        raise ValueError("Provide a nonempty list of different selection methods.")
    required = set(KEY_FIELDS + EXTRA_META_FIELDS + FLAG_FIELDS + NUMERIC_FIELDS) | {
        "world",
        "budget",
        "policy",
        "chosen_source",
        "commit_seconds",
        "chosen_source_090",
    }
    indexed: ResultIndex = {}
    metadata: Metadata = {}
    for raw in rows:
        missing = required - set(raw)
        if missing:
            raise ValueError(f"Missing required outcome fields: {sorted(missing)}")
        row = dict(raw)
        if row["fault_applied_to_initial_query_sample"] is None and not flag(row["is_fault"]):
            # Match the explicit normal-only N/A convention in the truth
            # generator; no other null boolean is silently converted.
            row["fault_applied_to_initial_query_sample"] = False
        for name in FLAG_FIELDS + ("is_fault",) + EXTRA_META_FIELDS[:-1]:
            row[name] = flag(row[name])
        row["episode_id"] = str(row["episode_id"])
        if type(row["budget"]) is not int:
            raise ValueError("Reading budget must be a whole number.")
        if (
            row["world"] not in WORLDS
            or row["policy"] not in policies
            or row["budget"] not in BUDGETS
        ):
            raise ValueError(
                "Unknown world, budget, or policy; amend the analysis plan explicitly."
            )
        if row["layout_split"] not in ("reference", "structural_holdout"):
            raise ValueError("layout_split must be reference or structural_holdout.")
        for name in NUMERIC_FIELDS:
            row[name] = float(row[name])
            if not np.isfinite(row[name]) or row[name] < 0:
                raise ValueError(f"Invalid nonnegative finite metric {name}")
        if any(
            row[name] != int(row[name])
            for name in ("point_reads", "missing_reads", "decision_count")
        ):
            raise ValueError("Reading and decision counts must be whole numbers.")
        if row["point_reads"] > row["budget"] or row["missing_reads"] > row["point_reads"]:
            raise ValueError("Reading counts exceed the attempted-read budget.")
        if row["stop_seconds"] > DEFAULT_DEADLINE_SECONDS + 1e-8:
            raise ValueError("A reported stop exceeds the common 600-second deadline.")
        if row["commit_seconds"] is not None:
            row["commit_seconds"] = float(row["commit_seconds"])
            if not 0 <= row["commit_seconds"] <= DEFAULT_DEADLINE_SECONDS + 1e-8:
                raise ValueError("Invalid commit time.")
        for suffix in ("", "_090"):
            chosen = row["chosen_source" + suffix]
            outcomes = tuple(row[name + suffix] for name in ("correct", "wrong", "undecided"))
            expected = (
                chosen is not None and chosen == row["expected_source"],
                chosen is not None and chosen != row["expected_source"],
                chosen is None,
            )
            if outcomes != expected or sum(outcomes) != 1:
                raise ValueError(f"Inconsistent decision flags for {row['episode_id']} {suffix}")
        if (row["chosen_source"] is None) != (row["commit_seconds"] is None):
            raise ValueError("commit_seconds must be present exactly when a source is committed.")
        if (
            row["chosen_source_090"] is not None
            and row["chosen_source_090"] != row["chosen_source"]
        ):
            raise ValueError("A stricter final source gate cannot change the top source class.")
        meta = {name: row[name] for name in KEY_FIELDS + EXTRA_META_FIELDS}
        previous = metadata.setdefault(row["episode_id"], meta)
        if previous != meta:
            raise ValueError("Truth/layout metadata differs across paired replays of one episode.")
        key = (row["episode_id"], row["world"], row["budget"], row["policy"])
        if key in indexed:
            raise ValueError(f"Duplicate replay key {key}")
        indexed[key] = row
    if len(metadata) != expected_episodes:
        raise ValueError(
            f"Expected {expected_episodes} complete base episodes, found {len(metadata)}; no partial scoring."
        )
    expected_rows = expected_episodes * len(CELLS) * len(policies)
    if len(indexed) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} replay rows, found {len(indexed)}; no missing-arm exclusion."
        )
    for episode in metadata:
        for world, budget in CELLS:
            for policy in policies:
                if (episode, world, budget, policy) not in indexed:
                    raise ValueError("The paired replay grid is incomplete.")
    normal_sources = {m["expected_source"] for m in metadata.values() if not m["is_fault"]}
    for row in indexed.values():
        predicted_normal = row["chosen_source"] in normal_sources
        if row["timed_out"] and row["chosen_source"] is not None:
            raise ValueError("A timed out result must stay undecided.")
        if row["fault_active_at_decision"] and not row["is_fault"]:
            raise ValueError("A normal episode cannot have an active injected fault.")
        if row["false_normal"] != (row["is_fault"] and predicted_normal):
            raise ValueError("false_normal disagrees with the declared normal source class.")
        if row["normal_false_commit"] != (
            not row["is_fault"] and row["chosen_source"] is not None and not predicted_normal
        ):
            raise ValueError("normal_false_commit disagrees with truth and source decision.")
        if row["false_normal_active_fault"] != (
            row["false_normal"] and row["fault_active_at_decision"]
        ):
            raise ValueError("Active-fault safety flag disagrees with its two component flags.")
    if truth_path:
        aliases = {
            "case_id": "episode_id",
            "design": "layout",
            "source": "expected_source",
            "normal_regime": "normal_variant",
            "fault_applied_to_query_start_sample": "fault_applied_to_initial_query_sample",
        }
        truth: Metadata = {}
        for path in truth_path:
            for raw in read_records(path):
                row = {aliases.get(k, k): v for k, v in raw.items()}
                if "parameters" in row and "strength" in row["parameters"]:
                    row["injected_strength"] = row["parameters"]["strength"]
                episode = str(row["episode_id"])
                if episode in truth:
                    raise ValueError("Duplicate episode in truth manifest inputs.")
                truth[episode] = row
        if set(truth) != set(metadata):
            raise ValueError("Truth manifest and replay episode IDs differ.")
        for episode, meta in metadata.items():
            for name in KEY_FIELDS + EXTRA_META_FIELDS:
                if name not in truth[episode]:
                    continue
                value = truth[episode][name]
                # The data generator marks fault timing not applicable on
                # normal episodes. The replay row encodes that same fact as
                # false; this is the only permitted null-boolean conversion.
                if (
                    name == "fault_applied_to_initial_query_sample"
                    and value is None
                    and not meta["is_fault"]
                ):
                    value = False
                if name in ("is_fault",) + EXTRA_META_FIELDS[:-1]:
                    value = flag(value)
                if name == "episode_id":
                    value = str(value)
                if value != meta[name]:
                    raise ValueError(f"Truth manifest mismatch for {episode}/{name}")
    counts = Counter((m["layout"], m["handler"], m["mechanism"]) for m in metadata.values())
    if expected_episodes == EPISODE_COUNT:
        if sum(m["is_fault"] for m in metadata.values()) != FAULT_EPISODE_COUNT:
            raise ValueError(
                "The predeclared design requires 180 fault and 36 normal base episodes."
            )
        if (
            len({m["layout"] for m in metadata.values()}) != 3
            or len(counts) != 54
            or set(counts.values()) != {4}
        ):
            raise ValueError(
                "The predeclared 3-layout/3-handler/6-mechanism/4-episode strata are incomplete."
            )
    return indexed, metadata, normal_sources


def pack(
    indexed: ResultIndex,
    metadata: Metadata,
    normal_sources: set[str],
    *,
    policies: Sequence[str] = POLICIES,
) -> tuple[list[str], FloatArray, FloatArray]:
    ids = sorted(metadata)
    values = np.zeros((len(ids), len(CELLS), len(policies), len(METRICS)))
    commits = np.full((len(ids), len(CELLS), len(policies), len(MEDIANS)), np.nan)
    for i, episode in enumerate(ids):
        for c, (world, budget) in enumerate(CELLS):
            for p, policy in enumerate(policies):
                row = indexed[(episode, world, budget, policy)]
                metrics = {
                    **row,
                    "false_normal_090": row["is_fault"]
                    and row["chosen_source_090"] in normal_sources,
                    "normal_false_commit_090": not row["is_fault"]
                    and row["chosen_source_090"] is not None
                    and row["chosen_source_090"] not in normal_sources,
                    "total_cpu_ms": row["decision_cpu_ms"]
                    + row["likelihood_cpu_ms"]
                    + row["initial_cpu_ms"]
                    + row["tracking_cpu_ms"],
                    "penalized_time_seconds": row["commit_seconds"]
                    if row["correct"]
                    else DEFAULT_DEADLINE_SECONDS,
                    "penalized_time_seconds_090": row["commit_seconds"]
                    if row["correct_090"]
                    else DEFAULT_DEADLINE_SECONDS,
                }
                values[i, c, p] = [float(metrics[name]) for name, _, _ in METRICS]
                if row["commit_seconds"] is not None:
                    commits[i, c, p, 0] = row["commit_seconds"]
                    if row["correct"]:
                        commits[i, c, p, 1] = row["commit_seconds"]
    return ids, values, commits


def groups_for(ids: Sequence[str], metadata: Metadata) -> list[Group]:
    groups: list[Group] = []
    populations = ("all", "fault", "normal")

    def add(population: str, dimension: str, value: object, members: Iterable[int]) -> None:
        chosen = [
            i
            for i in members
            if population == "all" or metadata[ids[i]]["is_fault"] == (population == "fault")
        ]
        if chosen:
            groups.append((population, dimension, str(value), np.asarray(chosen, dtype=int)))

    all_ids = range(len(ids))
    for population in populations:
        add(population, "overall", "all", all_ids)
    for dimension in ("layout", "layout_split", "handler"):
        for value in sorted({metadata[e][dimension] for e in ids}):
            members = [i for i, e in enumerate(ids) if metadata[e][dimension] == value]
            for population in populations:
                add(population, dimension, value, members)
    for dimension in ("expected_source", "mechanism"):
        for value in sorted({metadata[e][dimension] for e in ids}):
            members = [i for i, e in enumerate(ids) if metadata[e][dimension] == value]
            # Each declared source/mechanism group is fault-only or normal-only.
            flags = {metadata[ids[i]]["is_fault"] for i in members}
            population = "all" if len(flags) > 1 else "fault" if True in flags else "normal"
            add(population, dimension, value, members)
    variants = sorted(
        {str(metadata[e]["normal_variant"]) for e in ids if not metadata[e]["is_fault"]}
    )
    for value in variants:
        add(
            "normal",
            "normal_variant",
            value,
            [i for i, e in enumerate(ids) if str(metadata[e]["normal_variant"]) == value],
        )
    for dimension in EXTRA_META_FIELDS[:-1]:
        for value in (False, True):
            add(
                "fault",
                dimension,
                value,
                [i for i, e in enumerate(ids) if metadata[e][dimension] == value],
            )
    bands: dict[str, list[int]] = defaultdict(list)
    for i, episode in enumerate(ids):
        meta = metadata[episode]
        if not meta["is_fault"]:
            continue
        strength = float(meta["injected_strength"])
        if meta["expected_source"] == "sensor_bias":
            severity = abs(strength)
            label = (
                "sensor_absK_[0,0.75)"
                if severity < 0.75
                else "sensor_absK_[0.75,1.5)"
                if severity < 1.5
                else "sensor_absK_[1.5,infinity)"
            )
        else:
            severity = 1 - strength
            label = (
                "equipment_loss_[0,0.2)"
                if severity < 0.2
                else "equipment_loss_[0.2,0.45)"
                if severity < 0.45
                else "equipment_loss_[0.45,1]"
            )
        bands[label].append(i)
    for label, members in sorted(bands.items()):
        add("fault", "predeclared_strength_band", label, members)
    return groups


def bootstrap_weights(
    group_ids: Sequence[str], metadata: Metadata, replicates: int, seed: int
) -> tuple[FloatArray, int, int]:
    strata: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for position, episode in enumerate(group_ids):
        m = metadata[episode]
        strata[(m["layout"], m["handler"], m["mechanism"])].append(position)
    rng = np.random.default_rng(seed)
    weights = np.zeros((replicates, len(group_ids)), dtype=np.float64)
    for key in sorted(strata):
        members = strata[key]
        weights[:, members] = rng.multinomial(
            len(members), np.full(len(members), 1 / len(members)), size=replicates
        )
    if not np.all(weights.sum(axis=1) == len(group_ids)):
        raise ValueError("Bootstrap rows must keep the episode count.")
    return weights, len(strata), sum(len(x) == 1 for x in strata.values())


def conditional_medians(
    commits: FloatArray, weights: FloatArray
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Exact medians of bootstrap multisets, without expanding episode draws."""
    shape = commits.shape[1:]
    flat = commits.reshape(len(commits), -1)
    finite = np.isfinite(flat)
    times = np.unique(flat[finite])
    estimate = np.full(flat.shape[1], np.nan)
    eligible = finite.sum(axis=0)
    for column in np.flatnonzero(eligible):
        estimate[column] = np.median(flat[finite[:, column], column])
    boot = np.full((len(weights), flat.shape[1]), np.nan)
    if len(times):
        indicators = (flat[:, :, None] == times[None, None, :]).reshape(len(flat), -1)
        counts = (weights @ indicators.astype(float)).reshape(
            len(weights), flat.shape[1], len(times)
        )
        cumulative = counts.cumsum(axis=2)
        total = cumulative[:, :, -1]
        lower = np.floor((total - 1) / 2) + 1
        upper = np.floor(total / 2) + 1
        low_index = np.argmax(cumulative >= lower[:, :, None], axis=2)
        high_index = np.argmax(cumulative >= upper[:, :, None], axis=2)
        boot = (times[low_index] + times[high_index]) / 2
        boot[total == 0] = np.nan
    return estimate.reshape(shape), boot.reshape((len(weights),) + shape), eligible.reshape(shape)


def percentile_intervals(boot: FloatArray) -> tuple[FloatArray, IntArray]:
    shape = boot.shape[1:]
    flat = boot.reshape(len(boot), -1)
    valid = np.isfinite(flat).sum(axis=0)
    limits = np.full((2, flat.shape[1]), np.nan)
    columns = np.flatnonzero(valid)
    if len(columns):
        limits[:, columns] = np.nanquantile(flat[:, columns], [0.025, 0.975], axis=0)
    return limits.reshape((2,) + shape), valid.reshape(shape)


def group_estimates(
    group_values: FloatArray, group_commits: FloatArray, weights: FloatArray, fault_flags: BoolArray
) -> tuple[FloatArray, FloatArray, IntArray]:
    n = len(group_values)
    shape = group_values.shape[1:]
    total = group_values.sum(axis=0)
    boot = (weights @ group_values.reshape(n, -1)).reshape((len(weights),) + shape)
    estimates = np.full(shape, np.nan)
    eligible = np.zeros(shape, dtype=int)
    for m, (_, _, eligibility) in enumerate(METRICS):
        mask = (
            np.ones(n, bool)
            if eligibility == "all"
            else fault_flags
            if eligibility == "fault"
            else ~fault_flags
        )
        episode_count = int(mask.sum())
        eligible[:, :, m] = episode_count
        if episode_count:
            # Safety flag numerators are already zero outside their population.
            estimates[:, :, m] = total[:, :, m] / episode_count
            boot_count = weights @ mask.astype(float)
            np.divide(
                boot[:, :, :, m],
                boot_count[:, None, None],
                out=boot[:, :, :, m],
                where=boot_count[:, None, None] > 0,
            )
            boot[boot_count == 0, :, :, m] = np.nan
        else:
            boot[:, :, :, m] = np.nan
    medians, boot_medians, median_eligible = conditional_medians(group_commits, weights)
    # Timeout bookkeeping keeps total CPU but cannot identify its partial
    # components. Do not present those allocations as measured component means.
    censored = group_values[:, :, :, METRIC_INDEX["timed_out"]].sum(axis=0) > 0
    for name in ("common_cpu_ms", "ranking_cpu_ms", "likelihood_cpu_ms", "initial_cpu_ms"):
        index = METRIC_INDEX[name]
        estimates[:, :, index][censored] = np.nan
        boot[:, :, :, index][:, censored] = np.nan
    return (
        np.concatenate((estimates, medians), axis=-1),
        np.concatenate((boot, boot_medians), axis=-1),
        np.concatenate((eligible, median_eligible), axis=-1),
    )


def holm(pvalues: Sequence[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: (pvalues[i], i))
    adjusted = [0.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, previous)
    return adjusted


def wilson(successes: int, n: int) -> tuple[float | None, float | None]:
    """Absolute pointwise binomial Wilson interval; distinct from paired CI."""
    if n <= 0:
        return None, None
    z = 1.959963984540054
    share = float(successes) / n
    divisor = 1 + z * z / n
    center = (share + z * z / (2 * n)) / divisor
    radius = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / divisor
    return max(0.0, center - radius), min(1.0, center + radius)


def primary_tests(indexed: ResultIndex, metadata: Metadata) -> list[Record]:
    ids = sorted(episode for episode, meta in metadata.items() if meta["is_fault"])
    results: list[Record] = []
    for peer in POLICIES[1:]:
        ours = np.array(
            [indexed[(e, World.BASELINE, PRIMARY_BUDGET, Policy.APPLEWORM)]["correct"] for e in ids]
        )
        other = np.array(
            [indexed[(e, World.BASELINE, PRIMARY_BUDGET, peer)]["correct"] for e in ids]
        )
        b, c = int(np.sum(ours & ~other)), int(np.sum(~ours & other))
        p = float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue) if b + c else 1.0
        results.append(
            {
                "world": World.BASELINE,
                "budget": PRIMARY_BUDGET,
                "population": "fault",
                "metric": "correct",
                "reference": Policy.APPLEWORM,
                "comparator": peer,
                "n_episodes": len(ids),
                "both_correct": int(np.sum(ours & other)),
                "ours_only_correct": b,
                "peer_only_correct": c,
                "neither_correct": int(np.sum(~ours & ~other)),
                "difference": (b - c) / len(ids),
                "difference_percentage_points": 100 * (b - c) / len(ids),
                "p_exact_mcnemar_two_sided": p,
            }
        )
    for result, adjusted in zip(
        results, holm([r["p_exact_mcnemar_two_sided"] for r in results]), strict=True
    ):
        result["p_holm_four_comparisons"] = adjusted
        result["reject_equal_correctness_at_family_alpha_005"] = adjusted <= 0.05
    return results


def summarize_results(
    rows_dir: Path,
    truth_dir: Path,
    output_dir: Path,
    analysis_plan_path: Path,
) -> Record:
    """Check the complete paired result grid and write the declared statistics.

    Saved expected-answer records must use strings for any seed larger than the
    I-JSON safe integer range. Those seeds do not enter statistical scoring.
    """
    row_paths = sorted(rows_dir.glob("*.json"))
    truth_paths = sorted(truth_dir.glob("*.json"))
    if not row_paths or not truth_paths:
        raise ValueError("Provide both result rows and separate expected-answer records.")
    plan = read_object(analysis_plan_path)
    validate_analysis_plan(plan)
    output = output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new or empty output directory to keep earlier analyses.")
    output.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    rows = [row for path in row_paths for row in read_records(path)]
    try:
        indexed, metadata, normal_sources = validate(rows, EPISODE_COUNT, truth_paths)
    except (ValueError, KeyError, TypeError) as error:
        write_json(
            output / "validation_failure.json",
            {"at_utc": utc_now(), "error": str(error), "rows_read": len(rows)},
        )
        raise
    ids, values, commits = pack(indexed, metadata, normal_sources)
    groups = groups_for(ids, metadata)
    summaries: list[Record] = []
    contrasts: list[Record] = []
    interactions: list[Record] = []
    group_log: list[Record] = []
    summary_fields = [
        "world",
        "budget",
        "population",
        "subgroup_type",
        "subgroup",
        "n_episodes",
        "n_strata",
        "singleton_strata",
        "policy",
        "metric",
        "unit",
        "eligibility",
        "eligible_episodes",
        "estimate",
        "ci_low",
        "ci_high",
        "wilson_low",
        "wilson_high",
        "absolute_binomial_interval",
        "timed_out_episodes",
        "bootstrap_valid_replicates",
        "bootstrap_replicates",
        "interval_scope",
    ]
    paired_fields = [
        "world",
        "budget",
        "population",
        "subgroup_type",
        "subgroup",
        "n_episodes",
        "n_strata",
        "singleton_strata",
        "reference",
        "comparator",
        "metric",
        "unit",
        "eligibility",
        "reference_eligible_episodes",
        "comparator_eligible_episodes",
        "estimate_difference",
        "ci_low",
        "ci_high",
        "bootstrap_valid_replicates",
        "bootstrap_replicates",
        "interval_scope",
    ]
    with threadpool_limits(limits=1):
        for population, dimension, group_value, positions in groups:
            group_ids = [ids[i] for i in positions]
            identity = f"{population}|{dimension}|{group_value}"
            seed = BOOTSTRAP_SEED + int(hashlib.sha256(identity.encode()).hexdigest()[:12], 16)
            weights, strata, singletons = bootstrap_weights(
                group_ids, metadata, BOOTSTRAP_REPETITIONS, seed
            )
            fault = np.array([metadata[e]["is_fault"] for e in group_ids], dtype=bool)
            estimates, boot, eligible = group_estimates(
                values[positions], commits[positions], weights, fault
            )
            limits, valid = percentile_intervals(boot)
            paired_boot = boot[:, :, 0:1, :] - boot[:, :, 1:, :]
            paired_limits, paired_valid = percentile_intervals(paired_boot)
            differences = estimates[:, 0:1, :] - estimates[:, 1:, :]
            common = {
                "population": population,
                "subgroup_type": dimension,
                "subgroup": group_value,
                "n_episodes": len(group_ids),
                "n_strata": strata,
                "singleton_strata": singletons,
                "bootstrap_replicates": BOOTSTRAP_REPETITIONS,
                "interval_scope": "pointwise_paired_stratified_percentile",
            }
            for c, (world, budget) in enumerate(CELLS):
                for p, policy in enumerate(POLICIES):
                    for m, (metric, unit, eligibility) in enumerate(ALL_METRICS):
                        low_w, high_w = (
                            wilson(
                                round(estimates[c, p, m] * eligible[c, p, m]),
                                int(eligible[c, p, m]),
                            )
                            if unit.startswith("fraction") and np.isfinite(estimates[c, p, m])
                            else (None, None)
                        )
                        summaries.append(
                            {
                                **common,
                                "world": world,
                                "budget": budget,
                                "policy": policy,
                                "metric": metric,
                                "unit": unit,
                                "eligibility": eligibility,
                                "eligible_episodes": int(eligible[c, p, m]),
                                "estimate": number(estimates[c, p, m]),
                                "ci_low": number(limits[0, c, p, m]),
                                "ci_high": number(limits[1, c, p, m]),
                                "wilson_low": low_w,
                                "wilson_high": high_w,
                                "absolute_binomial_interval": "pointwise_Wilson_95_not_paired_or_building_clustered"
                                if low_w is not None
                                else None,
                                "timed_out_episodes": int(
                                    values[positions, c, p, METRIC_INDEX["timed_out"]].sum()
                                ),
                                "bootstrap_valid_replicates": int(valid[c, p, m]),
                            }
                        )
                for p, peer in enumerate(POLICIES[1:]):
                    for m, (metric, unit, eligibility) in enumerate(ALL_METRICS):
                        contrasts.append(
                            {
                                **common,
                                "world": world,
                                "budget": budget,
                                "reference": POLICIES[0],
                                "comparator": peer,
                                "metric": metric,
                                "unit": unit,
                                "eligibility": eligibility,
                                "reference_eligible_episodes": int(eligible[c, 0, m]),
                                "comparator_eligible_episodes": int(eligible[c, p + 1, m]),
                                "estimate_difference": number(differences[c, p, m]),
                                "ci_low": number(paired_limits[0, c, p, m]),
                                "ci_high": number(paired_limits[1, c, p, m]),
                                "bootstrap_valid_replicates": int(paired_valid[c, p, m]),
                            }
                        )
            # Prespecified secondary 2x2 noise/missingness interaction at B6.
            # Reusing this group's bootstrap weights keeps all four worlds paired.
            wc = {world: CELLS.index((world, PRIMARY_BUDGET)) for world in WORLDS}
            interaction_point = (
                estimates[wc[World.BOTH]]
                - estimates[wc[World.CORRELATION]]
                - estimates[wc[World.MISSING]]
                + estimates[wc[World.BASELINE]]
            )
            interaction_boot = (
                boot[:, wc[World.BOTH]]
                - boot[:, wc[World.CORRELATION]]
                - boot[:, wc[World.MISSING]]
                + boot[:, wc[World.BASELINE]]
            )
            interaction_ci, interaction_valid = percentile_intervals(interaction_boot)
            interaction_metrics = (
                "correct",
                "wrong",
                "undecided",
                "false_normal",
                "normal_false_commit",
                "missed_room_minutes",
                "extra_room_minutes",
                "point_reads",
                "total_cpu_ms",
            )
            for p, policy in enumerate(POLICIES):
                for metric in interaction_metrics:
                    if metric == "correct" and population != "fault":
                        continue
                    m = METRIC_INDEX[metric]
                    interactions.append(
                        {
                            **common,
                            "budget": PRIMARY_BUDGET,
                            "policy": policy,
                            "metric": metric,
                            "unit": ALL_METRICS[m][1],
                            "estimate_interaction": number(interaction_point[p, m]),
                            "ci_low": number(interaction_ci[0, p, m]),
                            "ci_high": number(interaction_ci[1, p, m]),
                            "bootstrap_valid_replicates": int(interaction_valid[p, m]),
                            "formula": "both - correlation_only - missing + baseline",
                            "role": "prespecified_descriptive_secondary_not_detector_selector_interaction",
                        }
                    )
            group_log.append({**common, "seed": seed, "episode_ids": group_ids})
            print(
                json.dumps(
                    {"completed_group": identity, "episodes": len(group_ids), "strata": strata}
                ),
                flush=True,
            )
    for filename, records, fields in (
        ("cell_summary.csv", summaries, summary_fields),
        ("paired_differences.csv", contrasts, paired_fields),
    ):
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    primary = primary_tests(indexed, metadata)
    for result in primary:
        interval = next(
            r
            for r in contrasts
            if r["world"] == World.BASELINE
            and r["budget"] == PRIMARY_BUDGET
            and r["population"] == "fault"
            and r["subgroup_type"] == "overall"
            and r["metric"] == "correct"
            and r["comparator"] == result["comparator"]
        )
        result.update(
            ci_low=interval["ci_low"],
            ci_high=interval["ci_high"],
            interval_scope="pointwise_paired_bootstrap_not_multiplicity_adjusted",
        )
    write_json(output / "primary_family.json", primary)
    with (output / "noise_missing_interaction_budget6.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(interactions[0]))
        writer.writeheader()
        writer.writerows(interactions)
    with (output / "primary_family.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(primary[0]))
        writer.writeheader()
        writer.writerows(primary)
    write_json(output / "bootstrap_groups.json", group_log)
    descriptive = Counter(m["expected_source"] for m in metadata.values())
    baseline = [
        r
        for r in summaries
        if r["world"] == World.BASELINE
        and r["budget"] == PRIMARY_BUDGET
        and r["subgroup_type"] == "overall"
    ]
    write_json(output / "baseline_budget6.json", baseline)
    figures: list[str] = []
    summary = {
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "base_episodes": len(ids),
        "fault_episodes": sum(m["is_fault"] for m in metadata.values()),
        "normal_episodes": sum(not m["is_fault"] for m in metadata.values()),
        "replay_rows": len(indexed),
        "worlds": list(WORLDS),
        "budgets": list(BUDGETS),
        "policies": list(POLICIES),
        "source_class_counts": dict(descriptive),
        "layout_counts": dict(Counter(m["layout"] for m in metadata.values())),
        "layout_split_counts": dict(Counter(m["layout_split"] for m in metadata.values())),
        "summary_rows": len(summaries),
        "paired_difference_rows": len(contrasts),
        "bootstrap_replicates": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_strata": ["layout", "handler", "mechanism"],
        "pairing_unit": "whole episode ID; weights shared across policies and all world/budget cells",
        "primary_family": primary,
        "figures": figures,
        "input_sha256": {str(path): file_hash(path) for path in row_paths},
        "manifest_truth_sha256": {str(path): file_hash(path) for path in truth_paths}
        if truth_paths
        else None,
        "analysis_script_sha256": file_hash(Path(__file__)),
        "analysis_plan_sha256": file_hash(analysis_plan_path),
        "normal_sources": sorted(normal_sources),
        "timed_out_replays_kept": sum(r["timed_out"] for r in indexed.values()),
        "notes": plan["interpretation"],
        "no_pooled_inference_across_replay_cells": True,
        "total_cpu_definition": "decision_cpu_ms + likelihood_cpu_ms + initial_cpu_ms + tracking_cpu_ms",
        "interaction_rows": len(interactions),
        "interaction_budget": PRIMARY_BUDGET,
        "absolute_rate_intervals": "Companion pointwise Wilson95 binomial intervals with metric-specific episode counts; distinct from stratified paired bootstrap intervals.",
    }
    write_json(output / "summary.json", summary)
    return summary
