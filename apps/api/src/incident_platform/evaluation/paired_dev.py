"""ADR 0029: bounded DEV8 arithmetic, never source/comparability or scoring authority."""

import math
import random
from decimal import Decimal, localcontext
from hashlib import sha256
from itertools import product
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

POLICY: Literal["dev-base-paired-r1"] = "dev-base-paired-r1"
DRAWS: Literal[20000] = 20_000
SEED: Literal[20261025] = 20261025
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
INDEX_PLAN_SHA256 = "d3425eca36b9befbe5a80890a20fc92ac3fefb8470c90ca7d6af2c96f49d8d6d"
Number = Annotated[float, Field(strict=True, ge=-1e12, le=1e12, allow_inf_nan=False)]
Effect = Annotated[float, Field(strict=True, ge=-2e12, le=2e12, allow_inf_nan=False)]
Repetition = Annotated[StrictInt, Field(ge=1, le=20)]
Index = Annotated[StrictInt, Field(ge=0, le=7)]
Key = tuple[str, EvidenceVariant, int]
Currency = Annotated[str, Field(strict=True, pattern=r"^[A-Z]{3}$")]
Amount = Annotated[str, Field(strict=True, max_length=64, pattern=r"^(0|[1-9][0-9]*)(\.[0-9]+)?$")]
USAGE_UNITS = {
    "actual_agent_calls": "calls", "actual_llm_calls": "calls", "actual_tool_calls": "calls",
    "actual_retrieval_calls": "calls", "actual_input_tokens": "tokens",
    "actual_output_tokens": "tokens", "cumulative_attempt_duration_ms": "ms",
    "actual_billed_cost": "currency",
}


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class Metric(_Record):
    metric_id: StableId
    kind: Literal["binary_outcome", "content", "usage"]
    unit: StableId
    direction: Literal["higher_is_better", "lower_is_better"]
    currency: Currency | None = None

    @model_validator(mode="after")
    def _units(self) -> Self:
        if self.kind == "usage" and (
            self.metric_id not in USAGE_UNITS or self.unit != USAGE_UNITS[self.metric_id]
        ):
            raise ValueError("usage requires an explicit registered additive actual metric/unit")
        if (self.metric_id == "actual_billed_cost") != (self.currency is not None):
            raise ValueError("only actual billed cost declares a currency")
        if self.kind == "binary_outcome" and (
            self.unit != "ratio" or self.direction != "higher_is_better"
        ):
            raise ValueError("binary outcome is an explicitly higher-is-better ratio")
        if self.metric_id in USAGE_UNITS and self.kind != "usage":
            raise ValueError("registered usage metric must use the usage aggregation policy")
        return self


class Value(_Record):
    value: Number | Amount | None
    unavailable_reason: NonBlankText | None
    currency: Currency | None = None
    cost_basis: Literal["actual_billed"] | None = None

    @model_validator(mode="after")
    def _availability(self) -> Self:
        if (self.value is None) != (self.unavailable_reason is not None):
            raise ValueError("null measurement requires a reason; measured values have none")
        return self


class Attempt(_Record):
    run_id: StableId
    retry_of_run_id: StableId | None
    status: Literal["completed", "failed", "cancelled"]
    failure_class: StableId | None
    measurement: Value

    @model_validator(mode="after")
    def _failure(self) -> Self:
        if (self.status == "completed") != (self.failure_class is None):
            raise ValueError("only completed attempts have no failure class")
        return self


class Reservation(_Record):
    run_id: StableId
    retry_of_run_id: StableId | None


class ArmCell(_Record):
    # Chronological retry lineage; every failed original remains present.
    attempts: Annotated[tuple[Attempt, ...], Field(max_length=11)]
    in_flight: Reservation | None

    @model_validator(mode="after")
    def _lineage(self) -> Self:
        previous: Attempt | None = None
        for attempt in self.attempts:
            if attempt.retry_of_run_id != (None if previous is None else previous.run_id):
                raise ValueError("retry chain must preserve its immediate predecessor")
            if previous is not None and previous.status == "completed":
                raise ValueError("a completed attempt cannot be retried")
            previous = attempt
        if self.in_flight is not None:
            if self.in_flight.retry_of_run_id != (None if previous is None else previous.run_id):
                raise ValueError("reservation must extend the retained retry chain")
            if previous is not None and previous.status == "completed":
                raise ValueError("a completed attempt cannot have a pending retry")
        return self


class Cell(_Record):
    base_id: StableId
    condition: EvidenceVariant
    repetition: Repetition
    factor_status: Literal["declared_aligned", "unverified", "not_comparable"]
    factor_reason: NonBlankText
    left: ArmCell
    right: ArmCell

    @property
    def key(self) -> Key:
        return self.base_id, self.condition, self.repetition


class Base(_Record):
    base_id: StableId
    scenario_version: StableId


class RetryPolicy(_Record):
    policy_id: StableId
    max_retries: Annotated[StrictInt, Field(ge=0, le=10)]
    retryable_failure_classes: Annotated[tuple[StableId, ...], Field(max_length=20)]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len(set(self.retryable_failure_classes)) != len(self.retryable_failure_classes):
            raise ValueError("retryable classes must be unique")
        return self


class PairedInput(_Record):
    schema_id: Literal["dev_base_paired_input"]
    schema_version: Literal["1.0.0"]
    policy_version: Literal["dev-base-paired-r1"]
    provenance: Literal["declared_arithmetic_only_not_source_authorized"]
    suite_id: StableId
    batch_id: StableId
    left_arm: StableId
    right_arm: StableId
    metric: Metric
    retry_policy: RetryPolicy
    bases: Annotated[tuple[Base, ...], Field(min_length=8, max_length=8)]
    repetitions: Repetition
    cells: Annotated[tuple[Cell, ...], Field(max_length=960)]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        ids = [base.base_id for base in self.bases]
        if ids != sorted(set(ids)) or self.left_arm == self.right_arm:
            raise ValueError("eight sorted unique bases and two distinct arms are required")
        keys: set[Key] = set()
        runs: set[str] = set()
        for cell in self.cells:
            if cell.base_id not in ids or cell.repetition > self.repetitions or cell.key in keys:
                raise ValueError("duplicate or unplanned cell")
            keys.add(cell.key)
            for arm in (cell.left, cell.right):
                if len(arm.attempts) + (arm.in_flight is not None) > self.retry_policy.max_retries + 1:
                    raise ValueError("attempt chain exceeds frozen retry budget")
                predecessors = arm.attempts if arm.in_flight is not None else arm.attempts[:-1]
                if any(a.failure_class not in self.retry_policy.retryable_failure_classes
                       for a in predecessors):
                    raise ValueError("attempt retried outside frozen retryable failure classes")
                identities = [attempt.run_id for attempt in arm.attempts]
                if arm.in_flight is not None:
                    identities.append(arm.in_flight.run_id)
                for run_id in identities:
                    if run_id in runs:
                        raise ValueError("attempt/reservation identities must be globally unique")
                    runs.add(run_id)
                for attempt in arm.attempts:
                    value = attempt.measurement.value
                    measurement = attempt.measurement
                    if self.metric.metric_id == "actual_billed_cost" and value is not None:
                        if (measurement.currency != self.metric.currency
                                or measurement.cost_basis != "actual_billed"
                                or not isinstance(value, str) or Decimal(value) > Decimal("1e12")):
                            raise ValueError("cost requires bounded exact same-currency actual billed observations")
                    elif measurement.currency is not None or measurement.cost_basis is not None:
                        raise ValueError("only available billed cost has currency/billing metadata")
                    elif isinstance(value, str):
                        raise ValueError("only actual billed cost uses exact decimal strings")
                    if self.metric.kind == "binary_outcome":
                        if value not in (0.0, 1.0):
                            raise ValueError("executed binary outcomes must be explicit zero or one")
                        if attempt.status != "completed" and value != 0:
                            raise ValueError("failed/cancelled binary outcomes must explicitly be zero")
                    elif self.metric.kind == "content" and attempt.status != "completed":
                        if value is not None:
                            raise ValueError("failed/cancelled content is unavailable, not zero")
                    if self.metric.kind == "usage" and isinstance(value, float) and value < 0:
                        raise ValueError("usage cannot be negative")
        return self


class Pair(_Record):
    base_id: StableId
    condition: EvidenceVariant
    repetition: Repetition
    left_run_id: StableId | None
    right_run_id: StableId | None
    left_value: Value
    right_value: Value
    left_contributing_attempts: StrictInt
    right_contributing_attempts: StrictInt
    left_missing_measurements: StrictInt
    right_missing_measurements: StrictInt
    difference_right_minus_left: Effect | None
    unavailable_reasons: tuple[NonBlankText, ...]


class BaseEffect(_Record):
    base_id: StableId
    effect: Effect
    leave_one_base_out_effect: Effect


class Bootstrap(_Record):
    algorithm: Literal["stdlib-random-mt19937-int-v2-getrandbits3-r1"]
    seed: Literal[20261025]
    draws: Literal[20000]
    confidence_level: Annotated[float, Field(strict=True, ge=0.95, le=0.95)]
    quantile_method: Literal["hyndman-fan-type7"]
    indices: Annotated[
        tuple[Annotated[tuple[Index, ...], Field(min_length=8, max_length=8)], ...],
        Field(min_length=20000, max_length=20000),
    ]
    low: Effect
    high: Effect
    distribution_status: Literal["degenerate", "nondegenerate"]
    interpretation: Literal["nominal_exploratory_not_population_coverage"]


class PairedAnalysis(_Record):
    schema_id: Literal["dev_base_paired_analysis"]
    schema_version: Literal["1.0.0"]
    policy_version: Literal["dev-base-paired-r1"]
    report_scope: Literal["arithmetic_only_not_model_quality_or_eval"]
    source_authority: Literal["not_established"]
    input: PairedInput
    expected_pairs: StrictInt
    available_pairs: StrictInt
    pairs: tuple[Pair, ...]
    primary_status: Literal["complete_declared_pairs", "unavailable"]
    unavailable_reasons: tuple[NonBlankText, ...]
    base_effects: tuple[BaseEffect, ...]
    mean_effect: Effect | None
    bootstrap: Bootstrap | None
    statistical_tests: Literal["not_performed_no_p_values_or_superiority_claim"]


def _tip(arm: ArmCell) -> tuple[Attempt | None, str | None]:
    if arm.in_flight is not None:
        return None, "in_flight"
    if not arm.attempts:
        return None, "unexecuted"
    return arm.attempts[-1], None


def _measurement(arm: ArmCell, metric: Metric) -> tuple[Value, int, int]:
    tip, unavailable = _tip(arm)
    if unavailable is not None:
        return Value(value=None, unavailable_reason=unavailable), 0, 0
    assert tip is not None
    attempts = arm.attempts if metric.kind == "usage" else (tip,)
    missing = sum(a.measurement.value is None for a in attempts)
    if missing:
        return Value(value=None, unavailable_reason="missing_contributing_measurement"), len(attempts), missing
    if metric.kind != "usage":
        return tip.measurement, 1, 0
    if metric.currency is not None:
        with localcontext() as context:
            context.prec = 128  # At most eleven amounts of at most 64 characters: exact summation.
            amount = sum((Decimal(str(a.measurement.value)) for a in attempts), Decimal(0))
        if amount > Decimal("1e12"):
            raise ValueError("cumulative billed amount exceeds arithmetic bound")
        return Value(value=format(amount, "f"), unavailable_reason=None, currency=metric.currency,
                     cost_basis="actual_billed"), len(attempts), 0
    value = math.fsum(a.measurement.value for a in attempts if isinstance(a.measurement.value, float))
    return Value(value=value, unavailable_reason=None), len(attempts), 0


def _pair(key: Key, cell: Cell | None, metric: Metric) -> Pair:
    reasons: list[str] = []
    left: Attempt | None = None
    right: Attempt | None = None
    left_value = right_value = Value(value=None, unavailable_reason="missing_cell")
    left_count = right_count = left_missing = right_missing = 0
    if cell is None:
        reasons.append("missing_cell")
    else:
        if cell.factor_status != "declared_aligned":
            reasons.append(cell.factor_status)
        left, missing = _tip(cell.left)
        if missing is not None:
            reasons.append("left_" + missing)
        right, missing = _tip(cell.right)
        if missing is not None:
            reasons.append("right_" + missing)
        left_value, left_count, left_missing = _measurement(cell.left, metric)
        right_value, right_count, right_missing = _measurement(cell.right, metric)
        for side, attempt, value in (("left", left, left_value), ("right", right, right_value)):
            if attempt is not None and value.value is None:
                reasons.append(side + "_missing_measurement")
    difference = None
    if not reasons:
        assert left is not None and right is not None
        assert left_value.value is not None and right_value.value is not None
        if isinstance(right_value.value, str) and isinstance(left_value.value, str):
            with localcontext() as context:
                context.prec = 128
                difference = float(Decimal(right_value.value) - Decimal(left_value.value))
        else:
            assert isinstance(right_value.value, float) and isinstance(left_value.value, float)
            difference = right_value.value - left_value.value
    return Pair(
        base_id=key[0], condition=key[1], repetition=key[2],
        left_run_id=None if left is None else left.run_id,
        right_run_id=None if right is None else right.run_id,
        left_value=left_value, right_value=right_value,
        left_contributing_attempts=left_count, right_contributing_attempts=right_count,
        left_missing_measurements=left_missing, right_missing_measurements=right_missing,
        difference_right_minus_left=difference, unavailable_reasons=tuple(reasons),
    )


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _type7(ordered: list[float], probability: float) -> float:
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    fraction = position - low
    return ordered[low] + fraction * (ordered[min(low + 1, len(ordered) - 1)] - ordered[low])


def _bootstrap(effects: list[float]) -> Bootstrap:
    # Exactly eight clusters: three random bits are an unbiased cluster index, no modulo bias.
    rng = random.Random()
    rng.seed(SEED, version=2)
    indices = tuple(tuple(rng.getrandbits(3) for _ in range(8)) for _ in range(DRAWS))
    if sha256(bytes(index for draw in indices for index in draw)).hexdigest() != INDEX_PLAN_SHA256:
        raise ValueError("runtime RNG differs from the frozen index-plan algorithm")
    values = sorted(_mean([effects[index] for index in draw]) for draw in indices)
    return Bootstrap(
        algorithm="stdlib-random-mt19937-int-v2-getrandbits3-r1", seed=SEED, draws=DRAWS,
        confidence_level=0.95, quantile_method="hyndman-fan-type7", indices=indices,
        low=_type7(values, 0.025), high=_type7(values, 0.975),
        distribution_status="degenerate" if values[0] == values[-1] else "nondegenerate",
        interpretation="nominal_exploratory_not_population_coverage",
    )


def analyze_paired_dev(data: PairedInput) -> PairedAnalysis:
    """Compute declarations, not actual source-authorized or scientifically comparable results."""
    data = PairedInput.model_validate(data)
    cells = {cell.key: cell for cell in data.cells}
    keys = tuple(product(
        (base.base_id for base in data.bases), EVIDENCE_VARIANTS, range(1, data.repetitions + 1),
    ))
    pairs = tuple(_pair(key, cells.get(key), data.metric) for key in keys)
    reasons = tuple(sorted({reason for pair in pairs for reason in pair.unavailable_reasons}))
    effects: list[float] = []
    base_effects: tuple[BaseEffect, ...] = ()
    mean_effect: float | None = None
    bootstrap: Bootstrap | None = None
    if not reasons:
        by_key = {pair_key: pair.difference_right_minus_left for pair_key, pair in zip(keys, pairs)}
        for base in data.bases:
            conditions: list[float] = []
            for condition in EVIDENCE_VARIANTS:
                repeats: list[float] = []
                for repetition in range(1, data.repetitions + 1):
                    value = by_key[base.base_id, condition, repetition]
                    assert value is not None
                    repeats.append(value)
                conditions.append(_mean(repeats))
            effects.append(_mean(conditions))
        mean_effect = _mean(effects)
        base_effects = tuple(
            BaseEffect(base_id=base.base_id, effect=effects[index],
                       leave_one_base_out_effect=_mean(effects[:index] + effects[index + 1:]))
            for index, base in enumerate(data.bases)
        )
        bootstrap = _bootstrap(effects)
    return PairedAnalysis(
        schema_id="dev_base_paired_analysis", schema_version="1.0.0", policy_version=POLICY,
        report_scope="arithmetic_only_not_model_quality_or_eval", source_authority="not_established",
        input=data, expected_pairs=len(keys),
        available_pairs=sum(pair.difference_right_minus_left is not None for pair in pairs),
        pairs=pairs, primary_status="unavailable" if reasons else "complete_declared_pairs",
        unavailable_reasons=reasons, base_effects=base_effects, mean_effect=mean_effect,
        bootstrap=bootstrap, statistical_tests="not_performed_no_p_values_or_superiority_claim",
    )


def _document(raw: str | bytes, schema: str) -> object:
    if len(raw.encode("utf-8") if isinstance(raw, str) else raw) > MAX_ARTIFACT_BYTES:
        raise ValueError("paired DEV artifact exceeds byte limit")
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise TypeError("paired DEV artifact must be an object")
    check_envelope(document, schema, frozenset({"1.0.0"}))
    return document


def load_paired_input(raw: str | bytes) -> PairedInput:
    return PairedInput.model_validate(_document(raw, "dev_base_paired_input"))


def load_paired_analysis(raw: str | bytes) -> PairedAnalysis:
    """Check exact wire and reproduce arithmetic; neither operation establishes source authority."""
    report = PairedAnalysis.model_validate(_document(raw, "dev_base_paired_analysis"))
    if report != analyze_paired_dev(report.input):
        raise ValueError("paired DEV report differs from reproducible input arithmetic")
    return report


def serialize_paired_analysis(report: PairedAnalysis) -> str:
    checked = PairedAnalysis.model_validate(report)
    if checked != analyze_paired_dev(checked.input):
        raise ValueError("paired DEV report differs from reproducible input arithmetic")
    raw = checked.model_dump_json() + "\n"
    if len(raw.encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise ValueError("paired DEV artifact exceeds byte limit")
    return raw
