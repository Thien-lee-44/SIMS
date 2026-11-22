"""Synthetic DEV seed correctness and measured pure-query latency, not authorization."""

import argparse
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.digital_twin.model import DtSnapshot
from incident_platform.digital_twin.query import select_graph, snapshot_identity
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    LocationResult,
    SnapshotIdentity,
)

P95_LIMIT_NS: Literal[500000000] = 500_000_000  # DT acceptance, digital-twin-contract §8.
Digest = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
Positive = Annotated[StrictInt, Field(gt=0)]
Nanoseconds = Annotated[StrictInt, Field(ge=0)]
LoadValue = Annotated[StrictFloat, Field(ge=0, allow_inf_nan=False)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ExpectedSelection(_Record):
    entity_ids: tuple[StableId, ...]
    relation_ids: tuple[StableId, ...]
    resolution_status: Literal["resolved", "unresolved", "ambiguous", "stale"]
    diagnostic_codes: tuple[StableId, ...]
    location: LocationResult

    @model_validator(mode="after")
    def _unique(self) -> Self:
        reject_duplicates(self.entity_ids)
        reject_duplicates(self.relation_ids)
        return self


class SeedQueryFixture(_Record):
    fixture_id: StableId
    query: GraphQuery
    scope_complete: StrictBool
    hidden_entity_ids: tuple[StableId, ...]
    expected: ExpectedSelection


class SeedQueryFixtures(_Record):
    schema_id: Literal["dt_seed_query_fixtures"]
    schema_version: Literal["1.0.0"]
    fixture_set_id: StableId
    snapshot_sha256: Digest
    review_basis: Literal["synthetic_dev_pending_review"]
    cases: Annotated[tuple[SeedQueryFixture, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _identities(self) -> Self:
        reject_duplicates(tuple(case.fixture_id for case in self.cases))
        reject_duplicates(tuple(case.query.query_id for case in self.cases))
        return self


def load_seed_query_fixtures(raw: bytes) -> SeedQueryFixtures:
    value = strict_json_loads(raw)
    if not isinstance(value, dict):
        raise TypeError("artifact must be an object")
    check_envelope(value, "dt_seed_query_fixtures", frozenset({"1.0.0"}))
    return SeedQueryFixtures.model_validate(value)


class _SyntheticScope:
    """Benchmark-local composition only, never an operational grant adapter."""

    def __init__(self, snapshot: DtSnapshot, fixture: SeedQueryFixture) -> None:
        hidden = set(fixture.hidden_entity_ids)
        self.scope = GraphScope(
            bound_query=fixture.query,
            permitted_entity_ids=tuple(
                sorted(
                    (
                        {entity.entity_id for entity in snapshot.entities}
                        | {fixture.query.target_entity_id}
                    )
                    - hidden
                )
            ),
            permitted_relation_ids=tuple(relation.relation_id for relation in snapshot.relations),
            permitted_relation_types=fixture.query.relation_types,
            permitted_attribute_ids=fixture.query.selected_attribute_ids,
            scope_complete=fixture.scope_complete,
        )

    def scope_for(self, query: GraphQuery) -> GraphScope:
        return self.scope


def assert_expected(result: GraphSelection, expected: ExpectedSelection) -> None:
    observed = ExpectedSelection(
        entity_ids=tuple(sorted(entity.entity_id for entity in result.entities)),
        relation_ids=tuple(sorted(relation.relation_id for relation in result.relations)),
        resolution_status=result.resolution_status,
        diagnostic_codes=tuple(sorted(diagnostic.code for diagnostic in result.diagnostics)),
        location=result.location,
    )
    if observed != expected:
        raise ValueError(f"fixture mismatch: {result.query.query_id}")


def validate_fixture_sources(snapshot_raw: bytes, fixtures: SeedQueryFixtures) -> DtSnapshot:
    if sha256(snapshot_raw).hexdigest() != fixtures.snapshot_sha256:
        raise ValueError("fixture snapshot bytes differ")
    snapshot = load_dt_snapshot_json(snapshot_raw)
    identity = snapshot_identity(snapshot)
    entities = {entity.entity_id for entity in snapshot.entities}
    for fixture in fixtures.cases:
        if fixture.query.snapshot != identity:
            raise ValueError("fixture snapshot identity differs")
        if not set(fixture.hidden_entity_ids).issubset(entities):
            raise ValueError("fixture hides an unknown source entity")
        result = select_graph(
            snapshot, fixture.query, scope_provider=_SyntheticScope(snapshot, fixture)
        )
        assert_expected(result, fixture.expected)
        if result.snapshot_data_as_of != snapshot.data_as_of or result.query != fixture.query:
            raise ValueError("fixture source metadata differs")
    return snapshot


def nearest_rank_p95(samples: tuple[int, ...]) -> int:
    if not samples or any(type(value) is not int or value < 0 for value in samples):
        raise ValueError("latency samples must be nonnegative integer nanoseconds")
    return sorted(samples)[((95 * len(samples) + 99) // 100) - 1]


class QueryTiming(_Record):
    fixture_id: StableId
    kind: Literal["location", "parents", "dependencies", "relations"]
    samples_ns: Annotated[tuple[Nanoseconds, ...], Field(min_length=1)]
    p95_ns: Nanoseconds
    below_limit: StrictBool

    @model_validator(mode="after")
    def _derived(self) -> Self:
        if self.p95_ns != nearest_rank_p95(self.samples_ns):
            raise ValueError("p95 must be the nearest-rank sample")
        if self.below_limit != (self.p95_ns < P95_LIMIT_NS):
            raise ValueError("threshold result differs from measured p95")
        return self


class SeedBenchmark(_Record):
    schema_id: Literal["dt_seed_benchmark"]
    schema_version: Literal["1.0.0"]
    measurement_basis: Literal["local_perf_counter_ns"]
    scope: Literal["synthetic_dev_pure_query_not_operational"]
    snapshot_sha256: Digest
    fixtures_sha256: Digest
    snapshot: SnapshotIdentity
    snapshot_data_as_of: UtcTimestamp
    fixture_set_id: StableId
    implementation_revision: StableId
    measured_at: UtcTimestamp
    python_version: StrictStr
    pydantic_version: StrictStr
    rfc8785_version: StrictStr
    platform: StrictStr
    logical_cpu_count: Positive | None
    cpu_quota: Literal["not_measured"]
    environment_notes: Literal["host_isolation_and_background_load_not_controlled"]
    load_average_after: tuple[LoadValue, LoadValue, LoadValue] | None
    clock: Literal["perf_counter_ns"]
    clock_implementation: StrictStr
    clock_resolution_seconds: Annotated[StrictFloat, Field(gt=0)]
    query_order: Literal["fixture_order_sequential"]
    quantile: Literal["nearest_rank_ceiling_0.95_n"]
    warmup_per_query: Positive
    samples_per_query: Positive
    limit_ns: Literal[500000000]
    timings: Annotated[tuple[QueryTiming, ...], Field(min_length=1)]
    below_limit: StrictBool

    @model_validator(mode="after")
    def _complete(self) -> Self:
        reject_duplicates(tuple(timing.fixture_id for timing in self.timings))
        if any(len(timing.samples_ns) != self.samples_per_query for timing in self.timings):
            raise ValueError("sample counts differ")
        if self.below_limit != all(timing.below_limit for timing in self.timings):
            raise ValueError("aggregate threshold result differs")
        return self


def load_seed_benchmark(raw: bytes) -> SeedBenchmark:
    value = strict_json_loads(raw)
    if not isinstance(value, dict):
        raise TypeError("artifact must be an object")
    check_envelope(value, "dt_seed_benchmark", frozenset({"1.0.0"}))
    return SeedBenchmark.model_validate(value)


def _load_average() -> tuple[float, float, float] | None:
    if not hasattr(os, "getloadavg"):
        return None
    try:
        one_minute, five_minutes, fifteen_minutes = os.getloadavg()
        return float(one_minute), float(five_minutes), float(fifteen_minutes)
    except OSError:
        # Optional environment observation; absence must not fabricate zero load.
        return None


def benchmark_seed(
    snapshot_raw: bytes,
    fixtures_raw: bytes,
    *,
    warmup: int,
    samples: int,
    implementation_revision: str,
) -> SeedBenchmark:
    if type(warmup) is not int or type(samples) is not int or min(warmup, samples) < 1:
        raise ValueError("warmup and samples must be positive integers")
    fixtures = load_seed_query_fixtures(fixtures_raw)
    snapshot = validate_fixture_sources(snapshot_raw, fixtures)
    timings = []
    for fixture in fixtures.cases:
        provider = _SyntheticScope(snapshot, fixture)
        for _ in range(warmup):
            assert_expected(
                select_graph(snapshot, fixture.query, scope_provider=provider), fixture.expected
            )
        durations = []
        for _ in range(samples):
            started = time.perf_counter_ns()
            result = select_graph(snapshot, fixture.query, scope_provider=provider)
            durations.append(time.perf_counter_ns() - started)
            assert_expected(result, fixture.expected)
        p95 = nearest_rank_p95(tuple(durations))
        timings.append(
            QueryTiming(
                fixture_id=fixture.fixture_id,
                kind=fixture.query.kind,
                samples_ns=tuple(durations),
                p95_ns=p95,
                below_limit=p95 < P95_LIMIT_NS,
            )
        )
    return SeedBenchmark(
        schema_id="dt_seed_benchmark",
        schema_version="1.0.0",
        measurement_basis="local_perf_counter_ns",
        scope="synthetic_dev_pure_query_not_operational",
        snapshot_sha256=sha256(snapshot_raw).hexdigest(),
        fixtures_sha256=sha256(fixtures_raw).hexdigest(),
        snapshot=snapshot_identity(snapshot),
        snapshot_data_as_of=snapshot.data_as_of,
        fixture_set_id=fixtures.fixture_set_id,
        implementation_revision=implementation_revision,
        measured_at=datetime.now(UTC).isoformat(),
        python_version=platform.python_version(),
        pydantic_version=version("pydantic"),
        rfc8785_version=version("rfc8785"),
        platform=platform.platform(),
        logical_cpu_count=os.cpu_count(),
        cpu_quota="not_measured",
        environment_notes="host_isolation_and_background_load_not_controlled",
        load_average_after=_load_average(),
        clock="perf_counter_ns",
        clock_implementation=time.get_clock_info("perf_counter").implementation,
        clock_resolution_seconds=time.get_clock_info("perf_counter").resolution,
        query_order="fixture_order_sequential",
        quantile="nearest_rank_ceiling_0.95_n",
        warmup_per_query=warmup,
        samples_per_query=samples,
        limit_ns=P95_LIMIT_NS,
        timings=tuple(timings),
        below_limit=all(timing.below_limit for timing in timings),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--implementation-revision", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    report = benchmark_seed(
        args.snapshot.read_bytes(),
        args.fixtures.read_bytes(),
        warmup=args.warmup,
        samples=args.samples,
        implementation_revision=args.implementation_revision,
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.below_limit else 1


if __name__ == "__main__":
    sys.exit(main())
