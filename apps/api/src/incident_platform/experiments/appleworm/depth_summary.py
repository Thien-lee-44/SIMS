"""Paired episode statistics for the one-step and two-step comparison."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .files import Record, file_hash, read_records, utc_now, write_json
from .settings import (
    BOOTSTRAP_REPETITIONS,
    BOOTSTRAP_SEED,
    DEPTH_HORIZONS,
    DEPTH_POLICIES,
    EPISODE_COUNT,
    DepthPolicy,
    World,
)
from .summary import (
    ALL_METRICS,
    CELLS,
    PRIMARY_BUDGET,
    Metadata,
    ResultIndex,
    binomtest,
    bootstrap_weights,
    group_estimates,
    groups_for,
    number,
    pack,
    percentile_intervals,
    threadpool_limits,
    validate,
)


def _write_csv(path: Path, records: Sequence[Record]) -> None:
    if not records:
        raise ValueError("A comparison table needs at least one result.")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _check_horizons(rows: Sequence[Record]) -> None:
    for row in rows:
        horizons = DEPTH_HORIZONS.get(str(row.get("policy")))
        if horizons is None:
            raise ValueError("The depth comparison contains an unknown selection method.")
        actual = (row.get("ranking_horizon_steps"), row.get("stop_horizon_steps"))
        if any(type(value) is not int for value in actual) or actual != horizons:
            raise ValueError("The saved search depth differs from its declared method.")


def _mean(rows: Sequence[Record], key: str) -> float | None:
    return float(np.mean([row[key] for row in rows])) if rows else None


def _median(rows: Sequence[Record], key: str) -> float | None:
    return float(np.median([row[key] for row in rows])) if rows else None


def _counts(
    indexed: ResultIndex,
    ids: Sequence[str],
    world: str,
    budget: int,
    policy: str,
) -> Record:
    rows = [indexed[(episode, world, budget, policy)] for episode in ids]
    faults = sum(row["is_fault"] for row in rows)
    normals = len(rows) - faults
    timeouts = sum(row["timed_out"] for row in rows)
    decisions = sum(row["decision_count"] for row in rows)
    committed = [row for row in rows if row["commit_seconds"] is not None]
    correct = [row for row in rows if row["correct"]]
    totals = [
        row["decision_cpu_ms"]
        + row["likelihood_cpu_ms"]
        + row["initial_cpu_ms"]
        + row["tracking_cpu_ms"]
        for row in rows
    ]
    result: Record = {
        "world": world,
        "budget": budget,
        "policy": policy,
        "ranking_horizon_steps": DEPTH_HORIZONS[policy][0],
        "stop_horizon_steps": DEPTH_HORIZONS[policy][1],
        "n_episodes": len(rows),
        "fault_episodes": faults,
        "normal_episodes": normals,
        "correct": len(correct),
        "wrong": sum(row["wrong"] for row in rows),
        "undecided": sum(row["undecided"] for row in rows),
        "false_normal": sum(row["false_normal"] for row in rows),
        "normal_false_commit": sum(row["normal_false_commit"] for row in rows),
        "timed_out": timeouts,
        "correct_rate": len(correct) / len(rows),
        "false_normal_rate": sum(row["false_normal"] for row in rows) / faults if faults else None,
        "normal_false_commit_rate": sum(row["normal_false_commit"] for row in rows) / normals
        if normals
        else None,
        "mean_stop_seconds": _mean(rows, "stop_seconds"),
        "mean_point_reads": _mean(rows, "point_reads"),
        "mean_missing_reads": _mean(rows, "missing_reads"),
        "mean_missed_room_minutes": _mean(rows, "missed_room_minutes"),
        "mean_extra_room_minutes": _mean(rows, "extra_room_minutes"),
        "total_missed_room_minutes": sum(row["missed_room_minutes"] for row in rows),
        "total_extra_room_minutes": sum(row["extra_room_minutes"] for row in rows),
        "committed_episodes": len(committed),
        "conditional_commit_mean_seconds": _mean(committed, "commit_seconds"),
        "conditional_commit_median_seconds": _median(committed, "commit_seconds"),
        "correct_commit_mean_seconds": _mean(correct, "commit_seconds"),
        "correct_commit_median_seconds": _median(correct, "commit_seconds"),
        "mean_decision_cpu_ms": _mean(rows, "decision_cpu_ms"),
        "median_decision_cpu_ms": _median(rows, "decision_cpu_ms"),
        "mean_total_cpu_ms": float(np.mean(totals)),
        "median_total_cpu_ms": float(np.median(totals)),
        "mean_decision_count": _mean(rows, "decision_count"),
        "pooled_decision_cpu_per_decision_ms": sum(row["decision_cpu_ms"] for row in rows)
        / decisions
        if decisions and not timeouts
        else None,
        "pooled_ranking_cpu_per_decision_ms": sum(row["ranking_cpu_ms"] for row in rows) / decisions
        if decisions and not timeouts
        else None,
    }
    for metric in ("common_cpu_ms", "ranking_cpu_ms", "initial_cpu_ms", "likelihood_cpu_ms"):
        result[f"mean_{metric}"] = _mean(rows, metric) if not timeouts else None
    return result


def _paired_test(
    indexed: ResultIndex,
    metadata: Metadata,
    policy: str,
    paired: Sequence[Record],
) -> Record:
    ids = sorted(episode for episode, meta in metadata.items() if meta["is_fault"])
    one = np.asarray(
        [indexed[(episode, World.BASELINE, PRIMARY_BUDGET, policy)]["correct"] for episode in ids],
        dtype=bool,
    )
    two = np.asarray(
        [
            indexed[(episode, World.BASELINE, PRIMARY_BUDGET, DepthPolicy.TWO_STEPS)]["correct"]
            for episode in ids
        ],
        dtype=bool,
    )
    one_only = int(np.sum(one & ~two))
    two_only = int(np.sum(two & ~one))
    interval = next(
        row
        for row in paired
        if row["world"] == World.BASELINE
        and row["budget"] == PRIMARY_BUDGET
        and row["population"] == "fault"
        and row["subgroup_type"] == "overall"
        and row["metric"] == "correct"
        and row["policy"] == policy
    )
    return {
        "world": World.BASELINE,
        "budget": PRIMARY_BUDGET,
        "population": "fault",
        "metric": "correct",
        "policy": policy,
        "comparison_policy": DepthPolicy.TWO_STEPS,
        "n_episodes": len(ids),
        "both_correct": int(np.sum(one & two)),
        "one_step_only_correct": one_only,
        "two_steps_only_correct": two_only,
        "neither_correct": int(np.sum(~one & ~two)),
        "difference_one_minus_two": (one_only - two_only) / len(ids),
        "difference_percentage_points": 100 * (one_only - two_only) / len(ids),
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "p_exact_mcnemar_two_sided": float(
            binomtest(one_only, one_only + two_only, 0.5, alternative="two-sided").pvalue
        )
        if one_only + two_only
        else 1.0,
        "test_scope": "exploratory unadjusted comparison, not a new held-out confirmation",
        "interval_scope": "pointwise paired episode bootstrap, not building uncertainty",
    }


def summarize_depths(results: Path, data: Path, output: Path) -> Record:
    """Check the three-arm grid and compare each one-step arm with two steps."""
    row_paths = sorted((results / "rows").glob("*.json"))
    truth_paths = sorted((data / "truth").glob("*.json"))
    if not row_paths or not truth_paths:
        raise ValueError("Provide complete depth result rows and separate scoring answers.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new or empty folder for the depth summary.")
    output.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    rows = [row for path in row_paths for row in read_records(path)]
    _check_horizons(rows)
    indexed, metadata, normal_sources = validate(
        rows, EPISODE_COUNT, truth_paths, policies=DEPTH_POLICIES
    )
    ids, values, commits = pack(indexed, metadata, normal_sources, policies=DEPTH_POLICIES)
    groups = [
        group
        for group in groups_for(ids, metadata)
        if group[1] in ("overall", "layout", "layout_split", "expected_source")
    ]
    compared = [policy for policy in DEPTH_POLICIES if policy != DepthPolicy.TWO_STEPS]
    two_index = DEPTH_POLICIES.index(DepthPolicy.TWO_STEPS)
    counts: list[Record] = []
    estimates_table: list[Record] = []
    paired: list[Record] = []
    group_log: list[Record] = []
    with threadpool_limits(limits=1):
        for population, dimension, label, positions in groups:
            group_ids = [ids[i] for i in positions]
            identity = f"{population}|{dimension}|{label}"
            seed = BOOTSTRAP_SEED + int(hashlib.sha256(identity.encode()).hexdigest()[:12], 16)
            weights, strata, singletons = bootstrap_weights(
                group_ids, metadata, BOOTSTRAP_REPETITIONS, seed
            )
            faults = np.asarray([metadata[episode]["is_fault"] for episode in group_ids], bool)
            estimates, boot, eligible = group_estimates(
                values[positions], commits[positions], weights, faults
            )
            limits, valid = percentile_intervals(boot)
            common = {
                "population": population,
                "subgroup_type": dimension,
                "subgroup": label,
                "n_episodes": len(group_ids),
                "n_strata": strata,
                "singleton_strata": singletons,
                "bootstrap_replicates": BOOTSTRAP_REPETITIONS,
                "interval_scope": "pointwise_paired_stratified_percentile",
            }
            group_log.append({**common, "seed": seed, "episode_ids": group_ids})
            for cell, (world, budget) in enumerate(CELLS):
                for arm, policy in enumerate(DEPTH_POLICIES):
                    counts.append(
                        {
                            "population": population,
                            "subgroup_type": dimension,
                            "subgroup": label,
                            **_counts(indexed, group_ids, world, budget, policy),
                        }
                    )
                    for metric_index, (metric, unit, eligibility) in enumerate(ALL_METRICS):
                        estimates_table.append(
                            {
                                **common,
                                "world": world,
                                "budget": budget,
                                "policy": policy,
                                "metric": metric,
                                "unit": unit,
                                "eligibility": eligibility,
                                "eligible_episodes": int(eligible[cell, arm, metric_index]),
                                "estimate": number(estimates[cell, arm, metric_index]),
                                "ci_low": number(limits[0, cell, arm, metric_index]),
                                "ci_high": number(limits[1, cell, arm, metric_index]),
                                "bootstrap_valid_replicates": int(valid[cell, arm, metric_index]),
                            }
                        )
            for policy in compared:
                arm = DEPTH_POLICIES.index(policy)
                difference = estimates[:, arm, :] - estimates[:, two_index, :]
                paired_limits, paired_valid = percentile_intervals(
                    boot[:, :, arm, :] - boot[:, :, two_index, :]
                )
                for cell, (world, budget) in enumerate(CELLS):
                    for metric_index, (metric, unit, eligibility) in enumerate(ALL_METRICS):
                        paired.append(
                            {
                                **common,
                                "world": world,
                                "budget": budget,
                                "policy": policy,
                                "comparison_policy": DepthPolicy.TWO_STEPS,
                                "metric": metric,
                                "unit": unit,
                                "eligibility": eligibility,
                                "policy_eligible_episodes": int(eligible[cell, arm, metric_index]),
                                "comparison_eligible_episodes": int(
                                    eligible[cell, two_index, metric_index]
                                ),
                                "estimate_difference": number(difference[cell, metric_index]),
                                "ci_low": number(paired_limits[0, cell, metric_index]),
                                "ci_high": number(paired_limits[1, cell, metric_index]),
                                "bootstrap_valid_replicates": int(paired_valid[cell, metric_index]),
                            }
                        )
    _write_csv(output / "depth_counts.csv", counts)
    _write_csv(output / "depth_estimates.csv", estimates_table)
    _write_csv(output / "depth_paired.csv", paired)
    _write_csv(
        output / "depth_by_source.csv",
        [row for row in counts if row["subgroup_type"] == "expected_source"],
    )
    _write_csv(
        output / "depth_by_layout.csv",
        [row for row in counts if row["subgroup_type"] in ("layout", "layout_split")],
    )
    primary = _paired_test(indexed, metadata, DepthPolicy.ONE_STEP, paired)
    sensitivity = _paired_test(indexed, metadata, DepthPolicy.ONE_STEP_SHARED_STOP, paired)
    write_json(output / "depth_primary.json", primary)
    write_json(output / "depth_stop_rule_sensitivity.json", sensitivity)
    write_json(output / "depth_bootstrap_groups.json", group_log)
    baseline = [
        row
        for row in counts
        if row["world"] == World.BASELINE
        and row["budget"] == PRIMARY_BUDGET
        and row["subgroup_type"] == "overall"
    ]
    summary: Record = {
        "kind": "appleworm_depth_summary",
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "base_episodes": len(ids),
        "fault_episodes": sum(meta["is_fault"] for meta in metadata.values()),
        "normal_episodes": sum(not meta["is_fault"] for meta in metadata.values()),
        "replay_rows": len(indexed),
        "policies": list(DEPTH_POLICIES),
        "primary_comparison": primary,
        "stop_rule_sensitivity": sensitivity,
        "baseline_budget6_counts": baseline,
        "timed_out_replays_kept": sum(row["timed_out"] for row in indexed.values()),
        "bootstrap_replicates": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_strata": ["layout", "handler", "mechanism"],
        "pairing_unit": "whole episode, with shared weights across all arms and twelve cells",
        "no_pooled_inference_across_replay_cells": True,
        "count_rows": len(counts),
        "estimate_rows": len(estimates_table),
        "paired_rows": len(paired),
        "result_sha256": {path.name: file_hash(path) for path in row_paths},
        "truth_sha256": {path.name: file_hash(path) for path in truth_paths},
        "analysis_sha256": file_hash(Path(__file__)),
        "notes": [
            "This is an exploratory depth comparison on the existing report episodes.",
            "It does not test the application one-step detector or continuous alarm monitoring.",
            "Intervals describe episode variation within these layouts, not new buildings.",
            "All intervals and p-values are pointwise, without a multiple-comparison claim.",
            "A zero-width bootstrap interval at a constant outcome does not establish zero risk.",
            "Conditional commit times use different selected sets; also read penalized time.",
            "CPU per decision is the pooled mean; its median is not available in saved rows.",
            "CPU variation is across episodes in this run, not repeated hardware runs.",
        ],
    }
    write_json(output / "depth_summary.json", summary)
    return summary
