"""Choose which building reading to request and when to stop."""

from bisect import bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from math import isfinite, log2


class SearchMethod(StrEnum):
    FIXED_ORDER = "fixed_order"
    EXPECTED_ENTROPY = "expected_entropy"
    ENTROPY_PER_SECOND = "entropy_per_second"
    CLASS_PAIR_CUT = "class_pair_cut"
    EXPECTED_LOSS = "expected_loss"


@dataclass(frozen=True, slots=True)
class ReadingChoice:
    name: str
    second: int
    points: tuple[str, ...]
    cuts: tuple[float, ...]
    observed_second: int | None = None

    def value_group(self, value: float) -> int:
        if not isfinite(value):
            raise ValueError("Use a finite reading or mark it missing.")
        return sum(value > cut for cut in self.cuts)


@dataclass(frozen=True, slots=True)
class TemperaturePairCheck:
    first_read: ReadingChoice
    reference_read: ReadingChoice
    difference_limits: tuple[float, float]
    first_read_limits: tuple[float, float]

    def passes_alert_check(
        self, alert_second: int, first_value: float | None, reference_value: float | None,
    ) -> bool:
        if type(alert_second) is not int or alert_second >= self.first_read.second:
            raise ValueError("Give both alert readings the same whole second before the search.")
        if first_value is None or reference_value is None:
            return False
        difference = first_value - reference_value
        if not isfinite(difference):
            raise ValueError("Use finite alert readings and a finite difference.")
        low, high = self.difference_limits
        return difference < low or difference > high

    def next_read(
        self, taken: list[ReadingChoice], last_value: float | None,
    ) -> ReadingChoice | None:
        if not taken:
            return self.first_read
        if taken != [self.first_read] or last_value is None:
            return None
        low, high = self.first_read_limits
        return self.reference_read if last_value < low or last_value > high else None


@dataclass(frozen=True, slots=True)
class PossibleRun:
    source_class: str
    readings: tuple[float, ...]
    rooms_by_step: tuple[frozenset[str], ...]


@dataclass(frozen=True, slots=True)
class SearchSettings:
    read_limit: int
    last_second: int
    unsure_cost: float
    read_cost: float
    wait_cost_per_second: float
    missing_read_chance: float = 0.0
    missed_room_cost: float = 0.0
    extra_room_cost: float = 0.0
    estimated_point_read_seconds: float = 1.0
    first_read_name: str | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    source_class: str | None
    choices: tuple[ReadingChoice, ...]
    rooms_to_watch: frozenset[str]
    outside_model: bool


@dataclass(slots=True)
class _SavedSteps:
    steps: dict[tuple[int, int, int, int], tuple[int | None, float]]
    stops: dict[int, tuple[str | None, float]]


class MeasurementSearch:
    def __init__(
        self,
        choices: tuple[ReadingChoice, ...],
        runs: tuple[PossibleRun, ...],
        settings: SearchSettings,
    ) -> None:
        self._check_inputs(choices, runs, settings)
        self.choices = choices
        self.settings = settings
        self._unsure_cost = Fraction(str(settings.unsure_cost))
        self._first_read = next(
            (i for i, choice in enumerate(choices) if choice.name == settings.first_read_name), None
        )
        self._all_runs = (1 << len(runs)) - 1
        self._source_runs: dict[str, int] = {}
        self._room_runs: dict[str, int] = {}
        self._reading_runs: list[tuple[int, ...]] = []
        for index, run in enumerate(runs):
            run_bit = 1 << index
            self._source_runs[run.source_class] = (
                self._source_runs.get(run.source_class, 0) | run_bit
            )
            for room in frozenset().union(*run.rooms_by_step):
                self._room_runs[room] = self._room_runs.get(room, 0) | run_bit
        for index, choice in enumerate(choices):
            groups = [0] * (len(choice.cuts) + 1)
            for run_index, run in enumerate(runs):
                groups[choice.value_group(run.readings[index])] |= 1 << run_index
            self._reading_runs.append(tuple(groups))
        self._used_choices = tuple(
            (1 << index)
            | sum(
                1 << other_index
                for other_index, other in enumerate(choices)
                if other_index != index
                and (choice.observed_second if choice.observed_second is not None else choice.second)
                == (other.observed_second if other.observed_second is not None else other.second)
                and not set(choice.points).isdisjoint(other.points)
            )
            for index, choice in enumerate(choices)
        )

        self._choices_for_budget = {
            budget: sum(
                1 << index
                for index, choice in enumerate(choices)
                if len(choice.points) <= budget
            )
            for budget in {len(choice.points) for choice in choices}
        }
        self._choice_sizes = tuple(sorted(self._choices_for_budget))
        self._choices_from_second = {
            second: sum(
                1 << index for index, choice in enumerate(choices) if choice.second >= second
            )
            for second in {0, *(choice.second for choice in choices)}
        }

    @staticmethod
    def _check_inputs(
        choices: tuple[ReadingChoice, ...],
        runs: tuple[PossibleRun, ...],
        settings: SearchSettings,
    ) -> None:
        names = {choice.name for choice in choices}
        if not choices or not runs or len(names) != len(choices):
            raise ValueError("Provide readings with distinct names and at least one possible run.")
        if (
            settings.read_limit < 1
            or settings.last_second < 0
            or not 0 < settings.unsure_cost < 1
            or not 0 <= settings.missing_read_chance <= 1
            or not isfinite(settings.estimated_point_read_seconds)
            or settings.estimated_point_read_seconds <= 0
            or any(
                not isfinite(cost) or cost < 0
                for cost in (
                    settings.read_cost,
                    settings.wait_cost_per_second,
                    settings.missed_room_cost,
                    settings.extra_room_cost,
                )
            )
        ):
            raise ValueError("Set a positive read limit, a deadline and valid search costs.")
        for choice in choices:
            if (
                not 0 <= choice.second <= settings.last_second
                or (choice.observed_second is not None
                    and (type(choice.observed_second) is not int or choice.observed_second < 0))
                or not choice.points
                or len(set(choice.points)) != len(choice.points)
                or tuple(sorted(set(choice.cuts))) != choice.cuts
                or any(not isfinite(cut) for cut in choice.cuts)
            ):
                raise ValueError(f"Check the time, points and cut values for {choice.name}.")
        if settings.first_read_name is not None and not any(
            choice.name == settings.first_read_name and len(choice.points) <= settings.read_limit
            for choice in choices
        ):
            raise ValueError("Choose a first reading that fits the read limit.")
        if any(len(run.readings) != len(choices) or not run.source_class for run in runs):
            raise ValueError("Give each possible run a source class and one value per choice.")

    def _stop(self, possible: int) -> tuple[str | None, float]:
        source, count = max(
            ((name, (possible & mask).bit_count()) for name, mask in self._source_runs.items()),
            key=lambda item: item[1],
        )
        total = possible.bit_count()
        errors = total - count
        cost = self._unsure_cost
        if errors * cost.denominator < total * cost.numerator:
            return source, errors / total
        return None, self.settings.unsure_cost

    def _watch_rooms(self, possible: int) -> tuple[frozenset[str], float]:
        settings = self.settings
        if not settings.missed_room_cost and not settings.extra_room_cost:
            return frozenset(room for room, mask in self._room_runs.items() if mask & possible), 0.0
        total = possible.bit_count()
        rooms: set[str] = set()
        loss = 0.0
        for room, mask in self._room_runs.items():
            count = (mask & possible).bit_count()
            miss = settings.missed_room_cost * count
            extra = settings.extra_room_cost * (total - count)
            if count and extra <= miss:
                rooms.add(room)
                loss += extra
            else:
                loss += miss
        return frozenset(rooms), loss / total

    def _next_choices(self, used: int, second: int, reads: int) -> Iterator[int]:
        budget_index = bisect_right(self._choice_sizes, reads) - 1
        if budget_index < 0:
            return
        allowed = (
            self._choices_from_second[second]
            & self._choices_for_budget[self._choice_sizes[budget_index]]
            & ~used
        )
        while allowed:
            choice = allowed & -allowed
            yield choice.bit_length() - 1
            allowed ^= choice

    def _branches(self, possible: int, index: int) -> Iterator[tuple[int, float]]:
        for group in self._reading_runs[index]:
            next_runs = possible & group
            if next_runs:
                yield next_runs, next_runs.bit_count() / possible.bit_count()

    def _possible_results(self, possible: int, index: int) -> Iterator[tuple[int, float]]:
        # A gap with no known link to the fault leaves the same paths possible.
        success = (1 - self.settings.missing_read_chance) ** len(self.choices[index].points)
        if success:
            for next_runs, chance in self._branches(possible, index):
                yield next_runs, chance * success
        if success < 1:
            yield possible, 1 - success

    def _read_cost(self, index: int, second: int) -> float:
        choice = self.choices[index]
        return (
            len(choice.points) * self.settings.read_cost
            + (choice.second - second) * self.settings.wait_cost_per_second
        )

    def _stop_loss(self, possible: int, saved: _SavedSteps) -> float:
        if possible not in saved.stops:
            source, source_loss = self._stop(possible)
            _, room_loss = self._watch_rooms(possible)
            saved.stops[possible] = source, source_loss + room_loss
        return saved.stops[possible][1]

    def _find_best_step(
        self,
        method: SearchMethod,
        possible: int,
        used: int,
        second: int,
        reads: int,
        saved: _SavedSteps,
    ) -> tuple[int | None, float]:
        if not reads:
            return None, self._stop_loss(possible, saved)
        # Once time has passed, a used point from that time cannot affect the next choice.
        first = reads == self.settings.read_limit and self._first_read is not None
        used &= self._choices_from_second[second]
        key = (possible, used, second, reads)
        if key not in saved.steps:
            best_index: int | None = None
            best_loss = self._stop_loss(possible, saved)
            options = (
                (self._first_read,)
                if first and self._first_read is not None
                else self._choices_to_compare(method, possible, used, second, reads)
            )
            for index in options:
                cost = self._read_cost(index, second)
                if not first and cost >= best_loss:
                    continue
                choice = self.choices[index]
                results = tuple(self._possible_results(possible, index))
                if (
                    not first
                    and method == SearchMethod.EXPECTED_LOSS
                    and all(next_runs == possible for next_runs, _ in results)
                ):
                    # The search can move straight to a later reading with the same knowledge.
                    continue
                remaining = reads - len(choice.points)
                if not remaining:
                    cost += sum(
                        chance * self._stop_loss(next_runs, saved)
                        for next_runs, chance in results
                    )
                else:
                    next_used = used | self._used_choices[index]
                    cost += sum(
                        chance * self._find_best_step(
                            method, next_runs, next_used, choice.second, remaining, saved
                        )[1]
                        for next_runs, chance in results
                    )
                if first or cost < best_loss:
                    best_index, best_loss = index, cost
            saved.steps[key] = best_index, best_loss
        return saved.steps[key]

    def _class_shares(self, possible: int) -> Iterator[float]:
        total = possible.bit_count()
        for mask in self._source_runs.values():
            yield (possible & mask).bit_count() / total

    def _entropy(self, possible: int) -> float:
        return -sum(share * log2(share) for share in self._class_shares(possible) if share)

    def _class_pair_weight(self, possible: int) -> float:
        weight = 0.0
        seen = 0.0
        for share in self._class_shares(possible):
            weight += seen * share
            seen += share
        return weight

    def _reading_gain(self, method: SearchMethod, possible: int, index: int, second: int) -> float:
        results = self._possible_results(possible, index)
        if method == SearchMethod.CLASS_PAIR_CUT:
            # Both class shares and the outcome carry a factor of its chance.
            after = sum(
                chance**3 * self._class_pair_weight(next_runs) for next_runs, chance in results
            )
            gain = self._class_pair_weight(possible) - after
            cost = self._read_cost(index, second)
            return gain / cost if cost else gain

        after = sum(chance * self._entropy(next_runs) for next_runs, chance in results)
        gain = self._entropy(possible) - after
        if method == SearchMethod.ENTROPY_PER_SECOND:
            choice = self.choices[index]
            seconds = (
                choice.second
                - second
                + (len(choice.points) * self.settings.estimated_point_read_seconds)
            )
            return gain / seconds
        return gain

    def _choices_to_compare(
        self,
        method: SearchMethod,
        possible: int,
        used: int,
        second: int,
        reads: int,
    ) -> tuple[int, ...]:
        options = tuple(self._next_choices(used, second, reads))
        if not options or method == SearchMethod.EXPECTED_LOSS:
            return options
        if method == SearchMethod.FIXED_ORDER:
            return options[:1]
        best = max(options, key=lambda index: self._reading_gain(method, possible, index, second))
        return (best,)

    def expected_loss(self, method: SearchMethod) -> float:
        return self._find_best_step(
            method, self._all_runs, 0, 0, self.settings.read_limit, _SavedSteps({}, {})
        )[1]

    def prepare(
        self,
        method: SearchMethod,
    ) -> tuple[float, Callable[[Callable[[ReadingChoice], float | None]], SearchResult]]:
        # Reuse the plan for a group of runs with the same model and settings.
        saved = _SavedSteps({}, {})
        loss = self._find_best_step(method, self._all_runs, 0, 0, self.settings.read_limit, saved)[
            1
        ]

        def read_one_run(read: Callable[[ReadingChoice], float | None]) -> SearchResult:
            return self._run(method, read, saved)

        return loss, read_one_run

    def run(
        self,
        method: SearchMethod,
        read: Callable[[ReadingChoice], float | None],
        *,
        temperature_pair: TemperaturePairCheck | None = None,
        comparison_reads: tuple[tuple[ReadingChoice, ReadingChoice], ...] = (),
    ) -> SearchResult:
        if temperature_pair is not None:
            self.check_temperature_pair(temperature_pair)
        self.check_comparison_reads(comparison_reads)
        return self._run(method, read, _SavedSteps({}, {}), temperature_pair,
                         comparison_reads=comparison_reads)

    def continue_run(
        self, method: SearchMethod, read: Callable[[ReadingChoice], float | None],
        previous_readings: tuple[tuple[ReadingChoice, float | None], ...], *, extra_reads: int,
        comparison_reads: tuple[tuple[ReadingChoice, ReadingChoice], ...] = (),
    ) -> SearchResult:
        """Keep attempted reads and their times while considering a bounded extension."""
        if extra_reads < 1 or sum(len(choice.points) for choice, _ in previous_readings) != self.settings.read_limit:
            raise ValueError("Extend only a fully used reading budget.")
        self.check_comparison_reads(comparison_reads)
        return self._run(
            method, read, _SavedSteps({}, {}), initial_readings=previous_readings,
            read_limit=self.settings.read_limit + extra_reads, comparison_reads=comparison_reads,
        )

    def check_comparison_reads(
        self, pairs: tuple[tuple[ReadingChoice, ReadingChoice], ...],
    ) -> None:
        for first, other in pairs:
            if (first not in self.choices or other not in self.choices or first == other
                or first.second != other.second or first.observed_second != other.observed_second
                or not set(first.points).isdisjoint(other.points)):
                raise ValueError("Comparison readings need distinct points at the same time.")

    @staticmethod
    def _next_comparison(
        pairs: tuple[tuple[ReadingChoice, ReadingChoice], ...],
        taken: list[ReadingChoice], second: int, remaining: int,
    ) -> ReadingChoice | None:
        for first, other in pairs:
            if (first in taken and other not in taken and other.second == second
                and len(other.points) <= remaining):
                return other
        return None

    def check_temperature_pair(self, pair: TemperaturePairCheck) -> None:
        first, reference = pair.first_read, pair.reference_read
        if (
            first not in self.choices
            or reference not in self.choices
            or first.second != 0
            or reference.second != first.second
            or len(first.points) != 1
            or len(reference.points) != 1
            or first.points == reference.points
            or self.settings.read_limit < 2
            or self.settings.first_read_name is not None
        ):
            raise ValueError("Choose two distinct temperature points at the start and allow two reads.")
        for low, high in (pair.difference_limits, pair.first_read_limits):
            if not isfinite(low) or not isfinite(high) or low >= high:
                raise ValueError("Use finite temperature limits with the lower value first.")

    def _run(
        self,
        method: SearchMethod,
        read: Callable[[ReadingChoice], float | None],
        saved: _SavedSteps,
        temperature_pair: TemperaturePairCheck | None = None,
        *,
        initial_readings: tuple[tuple[ReadingChoice, float | None], ...] = (),
        comparison_reads: tuple[tuple[ReadingChoice, ReadingChoice], ...] = (),
        read_limit: int | None = None,
    ) -> SearchResult:
        possible, used, second = self._all_runs, 0, 0
        remaining = self.settings.read_limit if read_limit is None else read_limit
        taken: list[ReadingChoice] = []
        value: float | None = None
        for choice, value in initial_readings:
            if choice not in self.choices:
                raise ValueError("The previous reading is not part of this plan.")
            initial_index = self.choices.index(choice)
            if used & (1 << initial_index) or choice.second < second or len(choice.points) > remaining:
                raise ValueError("Previous attempts must retain their point budget and chronological order.")
            taken.append(choice)
            used |= self._used_choices[initial_index]
            second = choice.second
            remaining -= len(choice.points)
            if value is not None:
                possible &= self._reading_runs[initial_index][choice.value_group(value)]
                if not possible:
                    return SearchResult(None, tuple(taken), frozenset(self._room_runs), True)
        while remaining:
            preferred_read = self._next_comparison(comparison_reads, taken, second, remaining)
            if preferred_read is None and temperature_pair is not None:
                preferred_read = temperature_pair.next_read(taken, value)
            index = (
                self.choices.index(preferred_read) if preferred_read is not None
                else self._find_best_step(method, possible, used, second, remaining, saved)[0]
            )
            if index is None:
                break
            choice = self.choices[index]
            value = read(choice)
            taken.append(choice)
            used |= self._used_choices[index]
            second = choice.second
            remaining -= len(choice.points)
            if value is None:
                continue
            next_runs = possible & self._reading_runs[index][choice.value_group(value)]
            if not next_runs:
                return SearchResult(None, tuple(taken), frozenset(self._room_runs), True)
            possible = next_runs
        rooms, _ = self._watch_rooms(possible)
        return SearchResult(self._stop(possible)[0], tuple(taken), rooms, False)
