"""Use one posterior, stop rule and room policy for all five reading selectors."""

from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter, process_time
from typing import TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from incident_platform.experiments.appleworm.search_model import SharedErrorSearch
from incident_platform.experiments.appleworm.settings import (
    COMPARISON_TOLERANCE,
    DEFAULT_ROOM_WATCH_THRESHOLD,
    DEFAULT_SOURCE_CUTOFF,
    DEPTH_HORIZONS,
    DEPTH_POLICIES,
    ECED_WITHOUT_COST,
    EXTRA_ROOM_COST,
    MISSED_ROOM_COST,
    PAIR_BATCH_SIZE,
    Policy,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.intp]

# All calls use real arrays, with a scalar reduction for the log normalizer.
logsumexp = cast(Callable[[FloatArray], float], import_module("scipy.special").logsumexp)
xlogy = cast(Callable[[FloatArray, FloatArray], FloatArray], import_module("scipy.special").xlogy)

SOURCE_REFERENCES = {
    Policy.ECED: {
        "paper": "Chen, Hassani and Krause, AISTATS 2017",
        "url": "https://proceedings.mlr.press/v54/chen17b/chen17b.pdf",
        "location": "Equation 3.1 and Algorithm 1",
        "adaptation": "Divide the ECED score by the common read plus wait cost; use shared stopping.",
    },
    Policy.EFFECXTIVE: {
        "paper": "Golovin, Krause and Ray, NeurIPS 2010",
        "url": "https://proceedings.neurips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf",
        "location": "Algorithm 1, EffECXtive",
        "adaptation": "Marginalize physical-path and common-noise states into source classes; use shared stopping.",
    },
    Policy.INFORMATION_GAIN: {
        "paper": "Golovin, Krause and Ray, NeurIPS 2010",
        "url": "https://proceedings.neurips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf",
        "location": "Sections 2-3, information gain per cost baseline",
        "adaptation": "Source-class entropy, common action cost and shared stopping.",
    },
    Policy.MYOPIC_VALUE: {
        "paper": "Golovin, Krause and Ray, NeurIPS 2010",
        "url": "https://proceedings.neurips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf",
        "location": "Section 4, myopic value of information",
        "adaptation": "Common decision loss including abstention, divided by cost; use shared stopping.",
    },
}


class SourceDecision(TypedDict):
    chosen_source: str | None
    top_source: str
    source_share: float
    posterior: dict[str, float]


@dataclass(frozen=True)
class Plan:
    selected_index: int | None
    recommended_index: int | None
    stop_risk: float
    continuation_risk: float | None
    continuation_values: dict[int, float]
    ranking: dict[int, float]
    common_cpu_seconds: float
    ranking_cpu_seconds: float
    common_wall_seconds: float
    ranking_wall_seconds: float
    reason: str


class SharedBayesKernel:
    def __init__(
        self,
        search: SharedErrorSearch,
        source_names: Sequence[str] | None = None,
        pair_batch_size: int = PAIR_BATCH_SIZE,
        candidate_mask: Sequence[bool] | BoolArray | None = None,
    ) -> None:
        self.search = search
        self.choices = search.choices
        self.paths = search.paths
        self.settings = search.settings
        self.bins = np.asarray(search.bins, dtype=float)
        self.means = np.asarray(search.means, dtype=float)
        self.spread = np.asarray(search.spread, dtype=float)
        self.sources = tuple(source_names or sorted({path.source_class for path in self.paths}))
        self.source_count = len(self.sources)
        self.all_rows = np.asarray(search.source_rows, dtype=float)
        self.source_rows = self.all_rows[: self.source_count]
        self.counts = np.asarray(search.counts, dtype=int)
        self.seconds = np.asarray(search.seconds, dtype=int)
        self.keys = search.keys
        self.candidate_mask = (
            np.ones(len(self.choices), dtype=bool)
            if candidate_mask is None
            else np.asarray(candidate_mask, dtype=bool).copy()
        )
        if self.candidate_mask.shape != (len(self.choices),):
            raise ValueError("Give each model feature a candidate flag.")
        self.pair_batch_size = max(1, int(pair_batch_size))
        self.state_count = self.means.shape[0]
        self.factor_count, remainder = divmod(self.state_count, len(self.paths))
        if remainder or not self.factor_count:
            raise ValueError("Each physical path needs the same number of latent states.")
        if self.source_rows.shape != (self.source_count, self.state_count):
            raise ValueError("Source classes and latent model sizes differ.")
        if not np.allclose(self.source_rows.sum(axis=0), 1.0):
            raise ValueError("Give each latent state exactly one source class.")
        if not np.allclose(self.bins.sum(axis=-1), 1.0, atol=COMPARISON_TOLERANCE):
            raise ValueError("Reading probabilities must sum to one, including missing values.")
        if np.any(self.spread <= 0) or not np.isfinite(self.spread).all():
            raise ValueError("Common Gaussian error scales must be positive.")
        self.prior = np.asarray(search.start_weights, dtype=float).copy()
        self.prior /= self.prior.sum()
        if np.any(self.prior <= 0):
            raise ValueError("Give every latent state positive prior weight.")
        self.rooms = tuple(sorted(search.all_rooms))
        steps = {len(path.rooms_by_step) for path in self.paths}
        if len(steps) != 1:
            raise ValueError("All latent paths must use the same room time grid.")
        self.room_steps = steps.pop()
        self.room_rows = np.array(
            [
                np.repeat(
                    [
                        [room in path.rooms_by_step[step] for path in self.paths]
                        for room in self.rooms
                    ],
                    self.factor_count,
                    axis=1,
                )
                for step in range(self.room_steps)
            ],
            dtype=float,
        )

    def initial_log_weights(self) -> FloatArray:
        return cast(FloatArray, np.log(self.prior))

    @staticmethod
    def weights(log_weights: FloatArray) -> FloatArray:
        value = np.asarray(log_weights, dtype=float)
        return cast(FloatArray, np.exp(value - logsumexp(value)))

    def allowed(self, used: AbstractSet[tuple[int, str]], second: int, remaining: int) -> BoolArray:
        allowed = np.array([used.isdisjoint(keys) for keys in self.keys])
        allowed &= (
            (self.seconds >= second)
            & (self.seconds <= self.settings.last_second)
            & (self.counts <= remaining)
            & self.candidate_mask
        )
        return allowed

    def observe(self, log_weights: FloatArray, index: int, value: float | None) -> FloatArray:
        updated = np.asarray(log_weights, dtype=float).copy()
        if value is not None:
            if not np.isfinite(value):
                raise ValueError("Use None for a missing reading, not a nonfinite number.")
            updated -= np.square(float(value) - self.means[:, index]) / (
                2 * self.spread[index] ** 2
            )
        updated -= logsumexp(updated)
        return updated

    def source_posterior(self, log_weights: FloatArray) -> dict[str, float]:
        masses = self.source_rows @ self.weights(log_weights)
        return {source: float(mass) for source, mass in zip(self.sources, masses, strict=True)}

    def source_decision(
        self,
        log_weights: FloatArray,
        cutoff: float = DEFAULT_SOURCE_CUTOFF,
    ) -> SourceDecision:
        posterior = self.source_posterior(log_weights)
        source = max(posterior, key=posterior.__getitem__)
        share = posterior[source]
        # Equality goes to abstention; a cutoff of one always abstains.
        answer = source if cutoff < 1 and share > cutoff + COMPARISON_TOLERANCE else None
        return {
            "chosen_source": answer,
            "top_source": source,
            "source_share": share,
            "posterior": posterior,
        }

    def room_probabilities(self, log_weights: FloatArray, step: int) -> dict[str, float]:
        if not 0 <= step < self.room_steps:
            raise ValueError("Room step is outside the model time grid.")
        masses = self.room_rows[step] @ self.weights(log_weights)
        return {room: float(mass) for room, mass in zip(self.rooms, masses, strict=True)}

    def watch_rooms(
        self,
        log_weights: FloatArray,
        step: int,
        threshold: float = DEFAULT_ROOM_WATCH_THRESHOLD,
    ) -> frozenset[str]:
        # At equal costs, keep the room in the watch list.
        return frozenset(
            room
            for room, probability in self.room_probabilities(log_weights, step).items()
            if probability >= threshold - COMPARISON_TOLERANCE
        )

    def action_costs(self, second: int) -> FloatArray:
        return np.asarray(
            self.counts * self.settings.read_cost
            + (self.seconds - second) * self.settings.wait_cost_per_second,
        )

    def action_values(
        self,
        weights: FloatArray,
        allowed: BoolArray,
        second: int,
        remaining: int,
        look_ahead: bool = True,
    ) -> tuple[IntArray, FloatArray, float]:
        """Calculate reading risk, with an optional second action after each outcome."""
        weights = np.asarray(weights, dtype=float)
        indexes = np.flatnonzero(allowed)
        recorded = weights[:, None] * self.all_rows.T
        stop_risk = float(self.search.loss(recorded.sum(axis=0)))
        if not len(indexes):
            return indexes, np.empty(0), stop_risk
        first = self.bins[indexes]
        by_source = np.einsum("jnb,nc->jbc", first, recorded, optimize=True)
        stop = self.search.loss(by_source)
        if look_ahead and remaining > 1:
            follows = self.search.can_follow[np.ix_(indexes, indexes)] & (
                self.counts[indexes, None] + self.counts[None, indexes] <= remaining
            )
            first_ids, next_ids = np.nonzero(follows)
            first_mass = np.einsum("jnb,n->jb", first, weights, optimize=True)
            point_cost = self.counts * self.settings.read_cost
            outcomes = first.shape[2]
            flat = first.transpose(1, 0, 2).reshape(self.state_count, -1)
            grams = []
            for column in recorded.T:
                positive = column > 0
                weighted = flat[positive] * np.sqrt(column[positive, None])
                grams.append(weighted.T @ weighted)
            joint = (
                np.stack(grams, axis=-1)
                .reshape(
                    len(indexes),
                    outcomes,
                    len(indexes),
                    outcomes,
                    recorded.shape[1],
                )
                .transpose(0, 2, 1, 3, 4)
            )
            for start in range(0, len(first_ids), self.pair_batch_size):
                first_batch = first_ids[start : start + self.pair_batch_size]
                next_batch = next_ids[start : start + self.pair_batch_size]
                both = joint[first_batch, next_batch]
                after = self.search.loss(both).sum(axis=2)
                next_cost = (
                    point_cost[indexes[next_batch]]
                    + (self.seconds[indexes[next_batch]] - self.seconds[indexes[first_batch]])
                    * self.settings.wait_cost_per_second
                )
                after += first_mass[first_batch] * next_cost[:, None]
                np.minimum.at(stop, first_batch, after)
        forecast = stop.sum(axis=1) + self.action_costs(second)[indexes]
        return indexes, np.asarray(forecast), stop_risk

    def ranking_scores(
        self,
        weights: FloatArray,
        indexes: IntArray,
        second: int,
        policy: str,
    ) -> FloatArray:
        weights = np.asarray(weights, dtype=float)
        indexes = np.asarray(indexes, dtype=int)
        current = self.source_rows @ weights
        recorded = weights[:, None] * self.source_rows.T
        likelihoods = self.bins[indexes]
        joint = np.einsum("jnb,nc->jbc", likelihoods, recorded, optimize=True)
        probability = joint.sum(axis=-1)
        cost = self.action_costs(second)[indexes]
        if np.any(cost <= 0):
            raise ValueError("Scores divided by cost need positive action costs.")
        if policy in {ECED_WITHOUT_COST, Policy.ECED}:
            maximum = likelihoods.max(axis=2, keepdims=True)
            relative = np.divide(
                likelihoods,
                maximum,
                out=np.zeros_like(likelihoods),
                where=maximum > 0,
            )
            relative_classes = np.einsum("jnb,nc->jbc", relative, recorded, optimize=True)
            relative_total = relative_classes.sum(axis=2)
            discounted_edges = 0.5 * (
                np.square(relative_total) - np.square(relative_classes).sum(axis=2)
            )
            initial_edges = 0.5 * (weights.sum() ** 2 - np.square(current).sum())
            offset = np.square(relative).max(axis=1)
            gain = (probability * (offset * initial_edges - discounted_edges)).sum(axis=1)
            return np.asarray(gain if policy == ECED_WITHOUT_COST else gain / cost)
        if policy == Policy.EFFECXTIVE:
            expected_squared = np.divide(
                np.square(joint).sum(axis=2),
                probability,
                out=np.zeros_like(probability),
                where=probability > 0,
            ).sum(axis=1)
            return np.asarray((expected_squared - np.square(current).sum()) / cost)
        if policy == Policy.INFORMATION_GAIN:
            initial_entropy = -xlogy(current, current).sum()
            conditional_entropy_mass = xlogy(probability, probability) - xlogy(joint, joint).sum(
                axis=2
            )
            gain = initial_entropy - conditional_entropy_mass.sum(axis=1)
            return np.asarray(gain / cost)
        if policy == Policy.MYOPIC_VALUE:
            current_risk = min(
                current.sum() - current.max(),
                current.sum() * self.settings.unsure_cost,
            )
            posterior_risk_mass = np.minimum(
                probability - joint.max(axis=2),
                probability * self.settings.unsure_cost,
            )
            return np.asarray((current_risk - posterior_risk_mass.sum(axis=1)) / cost)
        raise ValueError(f"Unknown literature ranking: {policy}")

    def plan(
        self,
        log_weights: FloatArray,
        allowed: BoolArray,
        second: int,
        remaining: int,
        policy: str = Policy.APPLEWORM,
    ) -> Plan:
        wall_start, cpu_start = perf_counter(), process_time()
        weights = self.weights(log_weights)
        ranking_steps, stop_steps = DEPTH_HORIZONS.get(policy, (2, 2))
        indexes, forecast, stop_risk = self.action_values(
            weights, allowed, second, remaining, look_ahead=stop_steps == 2
        )
        common_cpu = process_time() - cpu_start
        common_wall = perf_counter() - wall_start
        if not len(indexes):
            return Plan(
                None,
                None,
                stop_risk,
                None,
                {},
                {},
                common_cpu,
                0.0,
                common_wall,
                0.0,
                "no_feasible_action",
            )
        wall_start, cpu_start = perf_counter(), process_time()
        ranking_values = forecast
        if ranking_steps != stop_steps:
            _, ranking_values, _ = self.action_values(
                weights, allowed, second, remaining, look_ahead=ranking_steps == 2
            )
        ranking = (
            -ranking_values
            if policy == Policy.APPLEWORM or policy in DEPTH_POLICIES
            else self.ranking_scores(weights, indexes, second, policy)
        )
        best = int(np.argmax(ranking))
        recommended = int(indexes[best])
        continuation = float(forecast[best])
        accepted = continuation < stop_risk - COMPARISON_TOLERANCE
        ranking_cpu = process_time() - cpu_start
        ranking_wall = perf_counter() - wall_start
        return Plan(
            recommended if accepted else None,
            recommended,
            stop_risk,
            continuation,
            {int(index): float(value) for index, value in zip(indexes, forecast, strict=True)},
            {int(index): float(value) for index, value in zip(indexes, ranking, strict=True)},
            common_cpu,
            ranking_cpu,
            common_wall,
            ranking_wall,
            "continue"
            if accepted
            else "one_step_stop"
            if stop_steps == 1
            else "shared_two_step_stop",
        )

    def metadata(self) -> dict[str, object]:
        return {
            "inference": "One Gaussian finite mixture updates source and room beliefs from selected readings.",
            "physical_paths": len(self.paths),
            "latent_states": self.state_count,
            "shared_factor_nodes": self.factor_count,
            "source_names": list(self.sources),
            "model_features": len(self.choices),
            "query_candidates": int(self.candidate_mask.sum()),
            "pair_batch_size": self.pair_batch_size,
            "research_selector": "Two-step expected decision loss with replanning after each reading; not an exact solution for the whole budget.",
            "common_stopping": "Continue only when the selected action and its best second action reduce the shared Bayes stop risk after costs.",
            "primary_cutoff": DEFAULT_SOURCE_CUTOFF,
            "room_watch_threshold": DEFAULT_ROOM_WATCH_THRESHOLD,
            "room_action_costs": {
                "missed_room": MISSED_ROOM_COST,
                "unnecessary_watch": EXTRA_ROOM_COST,
            },
            "missingness": "Missing selected readings spend budget but do not change source weights; the missing probability is independent of the source.",
            "peer_status": "Literature rankings use the declared common model and stop rule; original algorithm guarantees are not claimed.",
            "references": SOURCE_REFERENCES,
        }
